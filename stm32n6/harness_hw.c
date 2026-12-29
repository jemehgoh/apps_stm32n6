/* STM32N6570-DK serial harness: hardware layer.
 *
 * USART1 is the ST-LINK VCP and the boot console.  The harness takes it over
 * in hs_hw_uart_init(): RIFSC makes it secure and privileged, so the HPDMA1
 * channels (secure, privileged, CID 1, like tiku_dma_arch.c's channel 0) can
 * reach it, and from then on it is addressed through its secure alias.  Until
 * then, and in every other build, it stays non-secure; hs_hw_uart_release()
 * returns it to that state and to the console.
 *
 * HPDMA1 channels: 1 receives the tensor, 2 sends replies, 3 feeds the CRC
 * unit.  Channel 0 belongs to tiku_dma_arch.c.
 *
 * Linked lists: a transfer moves at most 65532 bytes per block (BR1.BNDT is 16
 * bits, kept a multiple of 4 for the CRC's word writes), so the tensor RX and
 * CRC transfers are lists of ceil(len / 65532) blocks.  The first block is in
 * the channel registers, the others in 8-byte nodes {BR1, LLR} from a
 * tiku_pool_t; the addresses carry on from block to block.  The lists are
 * built once, at init: nothing is allocated per image or in an ISR.
 *
 * Tensor reception: channel 1 moves USART1 RDR into the NPU input buffer over
 * the receive list (CR3.DMAR); the receiver timeout (RTO) stays on as the gap
 * between bytes.  The channel ISR turns RTO and DMAR off on completion, before
 * it posts, so a timeout cannot follow a complete tensor.
 *
 * STATUS: R5.  Everything the protocol needs is in place. */
#include "tiku.h"

#if defined(TIKU_APP_STM32N6570_DK_HARNESS)

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <arch/stm32n6/tiku_cache_arch.h>
#include <arch/stm32n6/tiku_stm32n6_regs.h>
#include <arch/stm32n6/tiku_uart_arch.h>
#include <kernel/memory/tiku_mem.h>

#include "harness_hw.h"

#define HS_UART         STM32N6_USART1_BASE_S   /* once secure */
#define HS_UART_NS      STM32N6_USART1_BASE     /* the console's alias */

#define HS_CH_RX        1U
#define HS_CH_TX        2U
#define HS_CH_CRC       3U

/* Polls before a wait on the hardware gives up. */
#define HS_SPINS        1000000UL

/* TX channel bus ports (TR1.SAP/DAP): the buffer on port 0, TDR on port 1.
 * Override with -DHS_TX_PORTS=... while probing (plan, section 8). */
#ifndef HS_TX_PORTS
#define HS_TX_PORTS     STM32N6_GPDMA_TR1_DAP
#endif

/* CRC channel bus ports: the tensor on port 0, CRC_DR on port 1.  Override
 * with -DHS_CRC_PORTS=... if the transfer ends in a data transfer error. */
#ifndef HS_CRC_PORTS
#define HS_CRC_PORTS    STM32N6_GPDMA_TR1_DAP
#endif

/* Linked lists.  A block is at most 65532 bytes.  The pool has nodes for two
 * tensor lists (receive, CRC) of five blocks (327,660 bytes: a 320x320x3 model
 * needs 307,200) and, in the offload build, one 19-block list for the
 * 1,228,800-byte frame, which the receive and CRC channels share: a node holds
 * no address, and the two transfers never overlap. */
#define HS_DMA_BLOCK_MAX    65532UL
#define HS_LLI_TENSOR       4U
#if defined(HS_OFFLOAD) && HS_OFFLOAD
#define HS_LLI_FRAME        18U
#define HS_LLI_PER_LIST     HS_LLI_FRAME
#else
#define HS_LLI_FRAME        0U
#define HS_LLI_PER_LIST     HS_LLI_TENSOR
#endif
#define HS_LLI_MAX          (2U * HS_LLI_TENSOR + HS_LLI_FRAME)

#define HS_SRAM_BASE        0x34000000UL        /* AXISRAM, secure alias */
#define HS_SRAM_END         0x34400000UL

/* RX channel bus ports: RDR on port 1, the tensor buffer on port 0. */
#ifndef HS_RX_PORTS
#define HS_RX_PORTS     STM32N6_GPDMA_TR1_SAP
#endif

#define HS_DMA_ERRORS   (STM32N6_GPDMA_SR_DTEF | STM32N6_GPDMA_SR_ULEF | \
                         STM32N6_GPDMA_SR_USEF)
#define HS_DMA_IRQS     (STM32N6_GPDMA_CR_TCIE | STM32N6_GPDMA_CR_DTEIE | \
                         STM32N6_GPDMA_CR_ULEIE | STM32N6_GPDMA_CR_USEIE)
#define HS_USART_CLEAR  (STM32N6_USART_ICR_ORECF | STM32N6_USART_ICR_FECF | \
                         STM32N6_USART_ICR_NECF | STM32N6_USART_ICR_TCCF | \
                         STM32N6_USART_ICR_RTOCF)
/* The receive flags alone: TC is left for hs_uart_drain(). */
#define HS_USART_RXCLEAR (HS_USART_CLEAR & ~STM32N6_USART_ICR_TCCF)

#define HS_RING_SIZE    256U    /* power of two */

static uint32_t hs_baud;
static uint8_t  hs_uart_secure;

/* A linked-list node: the registers the previous block's LLR said to update,
 * in register order (BR1, then LLR). */
typedef struct {
    uint32_t br1;
    uint32_t llr;       /* 0 ends the list */
} hs_lli_t;

typedef struct {
    uint32_t  len;                      /* bytes in the whole transfer */
    uint32_t  first;                    /* bytes of the first block (BR1) */
    uint32_t  head_llr;                 /* channel LLR: first node, or 0 */
    uint32_t  head_base;                /* channel LBAR: its 64 KB page */
    uint8_t   n;                        /* nodes in use */
    hs_lli_t *node[HS_LLI_PER_LIST];
} hs_dma_list_t;

static tiku_pool_t   hs_lli_pool;
static hs_dma_list_t hs_list_rx;        /* tensor RX (R5) */
static hs_dma_list_t hs_list_crc;       /* tensor CRC */
static hs_dma_list_t hs_list_frame;     /* frame RX and CRC; len 0: none */
static hs_dma_list_t hs_list_tmp;       /* self-test lists */
static const hs_dma_list_t *hs_rx_list = &hs_list_rx;   /* the list RX runs */
static uint8_t       hs_dma_ready;
static uint8_t       hs_dma_chan_up;    /* channels 1 and 3 set up, IRQs on */

/* IDLE receive ring: the USART ISR writes head, the process writes tail. */
static volatile uint8_t  hs_ring[HS_RING_SIZE];
static volatile uint16_t hs_ring_head;
static volatile uint16_t hs_ring_tail;
static volatile uint32_t hs_ring_drops;     /* bytes lost to a full ring */

#if HS_FAULT_INJECT
volatile uint8_t hs_hw_inject;
#endif

/* Tensor RX state.  Phase: 0 idle or aborted, 1 DMA armed, 2 complete.  The ISR
 * counts every receiver timeout; arm notes the count, so a gap is "fresh" only
 * if one fired after the transfer was armed. */
static volatile uint8_t  hs_rx_phase;
static volatile uint32_t hs_rto_count;
static uint32_t          hs_rx_gap_mark;

/*---------------------------------------------------------------------------*/
/* Helpers                                                                   */
/*---------------------------------------------------------------------------*/

static void hs_nvic_enable(uint32_t irq) {
    TIKU_REG8(STM32N6_NVIC_IPR(irq)) = STM32N6_NVIC_PRIO(HS_IRQ_PRIO);
    TIKU_REG32(STM32N6_NVIC_ICPR(irq / 32U)) = 1UL << (irq % 32U);
    TIKU_REG32(STM32N6_NVIC_ISER(irq / 32U)) = 1UL << (irq % 32U);
}

static void hs_nvic_disable(uint32_t irq) {
    TIKU_REG32(STM32N6_NVIC_ICER(irq / 32U)) = 1UL << (irq % 32U);
    TIKU_REG32(STM32N6_NVIC_ICPR(irq / 32U)) = 1UL << (irq % 32U);
}

/* A channel issues transactions with its own attributes, which must match
 * the secure AXISRAM the image runs from: secure, privileged, trusted CID. */
static void hs_dma_channel_setup(uint32_t ch) {
    TIKU_REG32(STM32N6_GPDMA_SECCFGR)  |= 1UL << ch;
    TIKU_REG32(STM32N6_GPDMA_PRIVCFGR) |= 1UL << ch;
    TIKU_REG32(STM32N6_GPDMA_CIDCFGR(ch)) =
        STM32N6_GPDMA_CID_CFEN |
        (STM32N6_GPDMA_CID_TRUSTED << STM32N6_GPDMA_CID_SCID_POS);
    TIKU_REG32(STM32N6_GPDMA_CR(ch))  = 0UL;
    TIKU_REG32(STM32N6_GPDMA_FCR(ch)) = STM32N6_GPDMA_FCR_ALL;
    TIKU_REG32(STM32N6_GPDMA_LLR(ch)) = 0UL;
}

/* Stop a channel: suspend a running transfer, then reset it. */
static void hs_dma_channel_stop(uint32_t ch) {
    if (TIKU_REG32(STM32N6_GPDMA_CR(ch)) & STM32N6_GPDMA_CR_EN) {
        TIKU_REG32(STM32N6_GPDMA_CR(ch)) |= STM32N6_GPDMA_CR_SUSP;
        for (unsigned long spins = HS_SPINS; spins > 0UL; --spins) {
            if (TIKU_REG32(STM32N6_GPDMA_SR(ch)) & STM32N6_GPDMA_SR_SUSPF) {
                break;
            }
        }
        TIKU_REG32(STM32N6_GPDMA_CR(ch)) = STM32N6_GPDMA_CR_RESET;
    }
    TIKU_REG32(STM32N6_GPDMA_CR(ch))  = 0UL;
    TIKU_REG32(STM32N6_GPDMA_FCR(ch)) = STM32N6_GPDMA_FCR_ALL;
}

/* Wait, bounded, for the transmitter to finish what it holds. */
static void hs_uart_drain(uintptr_t base) {
    for (unsigned long spins = HS_SPINS; spins > 0UL; --spins) {
        if (TIKU_REG32(STM32N6_USART_ISR(base)) & STM32N6_USART_ISR_TC) {
            break;
        }
    }
}

/* USART1 secure and privileged in RIFSC, or both bits back as they were. */
static int hs_uart_make_secure(void) {
    const uint32_t bit = STM32N6_RIFSC_USART1_BIT;

    TIKU_REG32(STM32N6_RIFSC_RISC_SECCFGR0)  |= bit;
    TIKU_REG32(STM32N6_RIFSC_RISC_PRIVCFGR0) |= bit;
    if ((TIKU_REG32(STM32N6_RIFSC_RISC_SECCFGR0) & bit) == 0UL ||
        (TIKU_REG32(STM32N6_RIFSC_RISC_PRIVCFGR0) & bit) == 0UL) {
        TIKU_REG32(STM32N6_RIFSC_RISC_SECCFGR0)  &= ~bit;
        TIKU_REG32(STM32N6_RIFSC_RISC_PRIVCFGR0) &= ~bit;
        return -1;
    }
    return 0;
}

/*---------------------------------------------------------------------------*/
/* Linked lists and the CRC unit                                             */
/*---------------------------------------------------------------------------*/

static uint8_t hs_crc_rif_was;          /* RIFSC bits before: 1 sec, 2 priv */
static uint8_t hs_crc_rif_set;

/* The CRC unit secure and privileged in RIFSC, as the channel's secure
 * transactions need, or both bits back as they were.  Only the harness does
 * this; hs_crc_rif_restore() undoes it. */
static int hs_crc_make_secure(void) {
    const uint32_t bit = STM32N6_RIFSC_CRC_BIT;

    hs_crc_rif_was =
        (uint8_t)(((TIKU_REG32(STM32N6_RIFSC_RISC_SECCFGR2) & bit) ? 1U : 0U) |
                  ((TIKU_REG32(STM32N6_RIFSC_RISC_PRIVCFGR2) & bit) ? 2U : 0U));
    hs_crc_rif_set = 1U;
    TIKU_REG32(STM32N6_RIFSC_RISC_SECCFGR2)  |= bit;
    TIKU_REG32(STM32N6_RIFSC_RISC_PRIVCFGR2) |= bit;
    if ((TIKU_REG32(STM32N6_RIFSC_RISC_SECCFGR2) & bit) == 0UL ||
        (TIKU_REG32(STM32N6_RIFSC_RISC_PRIVCFGR2) & bit) == 0UL) {
        return -1;
    }
    return 0;
}

static void hs_crc_rif_restore(void) {
    const uint32_t bit = STM32N6_RIFSC_CRC_BIT;

    if (!hs_crc_rif_set) {
        return;
    }
    if (!(hs_crc_rif_was & 1U)) {
        TIKU_REG32(STM32N6_RIFSC_RISC_SECCFGR2) &= ~bit;
    }
    if (!(hs_crc_rif_was & 2U)) {
        TIKU_REG32(STM32N6_RIFSC_RISC_PRIVCFGR2) &= ~bit;
    }
    hs_crc_rif_set = 0U;
}

static void hs_list_free(hs_dma_list_t *l) {
    for (unsigned i = 0U; i < HS_LLI_PER_LIST; ++i) {
        if (l->node[i] != NULL) {
            (void)tiku_pool_free(&hs_lli_pool, l->node[i]);
        }
    }
    memset(l, 0, sizeof *l);
}

/* Push the nodes out to memory: the DMA reads them, not the cache.  The pool
 * is cache-line aligned with one node per line, so this touches nothing else. */
static void hs_pool_clean(void) {
    tiku_stm32n6_dcache_clean(hs_lli_pool.buf,
        (size_t)hs_lli_pool.block_size * hs_lli_pool.block_count);
}

/* Split len bytes into blocks: the first for the channel registers, the rest
 * in nodes that reload only BR1 and LLR (the addresses carry on).  len must
 * be a multiple of 4.  Returns 0 or HS_FAULT_POOL_SIZE; on failure nothing
 * stays allocated. */
static uint32_t hs_list_build(hs_dma_list_t *l, uint32_t len) {
    uint32_t blocks;
    uint32_t rest;
    unsigned i;

    memset(l, 0, sizeof *l);
    if (len == 0U || (len & 3U) != 0U) {
        return HS_FAULT_POOL_SIZE;
    }
    blocks = (len + HS_DMA_BLOCK_MAX - 1U) / HS_DMA_BLOCK_MAX;
    if (blocks - 1U > HS_LLI_PER_LIST) {
        return HS_FAULT_POOL_SIZE;
    }
    l->len = len;
    l->first = (len < HS_DMA_BLOCK_MAX) ? len : HS_DMA_BLOCK_MAX;
    rest = len - l->first;
    for (i = 0U; i + 1U < blocks; ++i) {
        hs_lli_t *nd = (hs_lli_t *)tiku_pool_alloc(&hs_lli_pool);
        uint32_t link;

        if (nd == NULL) {
            hs_list_free(l);
            return HS_FAULT_POOL_SIZE;
        }
        l->node[i] = nd;
        nd->br1 = (rest < HS_DMA_BLOCK_MAX) ? rest : HS_DMA_BLOCK_MAX;
        nd->llr = 0U;                   /* the last node ends the list */
        rest -= nd->br1;
        link = STM32N6_GPDMA_LLR_UB1 | STM32N6_GPDMA_LLR_ULL |
               ((uint32_t)(uintptr_t)nd & STM32N6_GPDMA_LLR_LA_MSK);
        if (i == 0U) {
            l->head_llr = link;
        } else {
            l->node[i - 1U]->llr = link;
        }
    }
    l->n = (uint8_t)(blocks - 1U);
    if (l->n != 0U) {
        l->head_base = (uint32_t)(uintptr_t)l->node[0] &
                       STM32N6_GPDMA_LBAR_LBA_MSK;
    }
    hs_pool_clean();
    return 0U;
}

/* Undo hs_hw_dma_init; safe to repeat. */
static void hs_dma_teardown(void) {
    hs_dma_ready = 0U;
    if (hs_dma_chan_up) {
        hs_nvic_disable(STM32N6_IRQ_GPDMA1_CH(HS_CH_RX));
        hs_nvic_disable(STM32N6_IRQ_GPDMA1_CH(HS_CH_CRC));
        hs_dma_channel_stop(HS_CH_RX);
        hs_dma_channel_stop(HS_CH_CRC);
        hs_dma_chan_up = 0U;
        hs_rx_phase = 0U;
    }
    hs_list_free(&hs_list_tmp);
    hs_list_free(&hs_list_rx);
    hs_list_free(&hs_list_crc);
    hs_list_free(&hs_list_frame);
    if (hs_lli_pool.active) {
        (void)tiku_pool_destroy(&hs_lli_pool);
    }
    hs_crc_rif_restore();
}

uint32_t hs_hw_dma_init(uint32_t tensor_len, uint32_t frame_len) {
    tiku_mem_request_t req = TIKU_MEM_REQUEST_DEFAULT;
    uintptr_t base;
    uintptr_t end;
    uint32_t fault = 0U;

    hs_dma_teardown();
    /* The pool rounds its stride up to the alignment: one 8-byte node per
     * 32-byte cache line. */
    req.alignment = STM32N6_CACHE_LINE;
    if (tiku_mem_pool_create(&hs_lli_pool, sizeof(hs_lli_t), HS_LLI_MAX,
                             &req) != TIKU_MEM_OK) {
        return HS_FAULT_POOL_CREATE;
    }
    base = (uintptr_t)hs_lli_pool.buf;
    end = base + (size_t)hs_lli_pool.block_size * hs_lli_pool.block_count;

    /* The DMA fetches nodes over the AXI port as secure reads: they must be
     * in AXISRAM, and an automatic placement promises neither. */
    if (hs_lli_pool.tier != TIKU_MEM_SRAM || base < HS_SRAM_BASE ||
        end > HS_SRAM_END || (base & (STM32N6_CACHE_LINE - 1UL)) != 0U ||
        hs_lli_pool.block_size != STM32N6_CACHE_LINE) {
        fault = HS_FAULT_POOL_PLACE;
    } else if ((base & STM32N6_GPDMA_LBAR_LBA_MSK) !=
               ((end - 1U) & STM32N6_GPDMA_LBAR_LBA_MSK)) {
        fault = HS_FAULT_POOL_PAGE;     /* LBAR holds one 64 KB page */
    } else if (hs_crc_make_secure() != 0) {
        fault = HS_FAULT_CRC_SECURE;
    }
    if (fault == 0U) {
        TIKU_REG32(STM32N6_RCC_AHB4ENR) |= STM32N6_RCC_AHB4ENR_CRC;
        (void)TIKU_REG32(STM32N6_RCC_AHB4ENR);
        hs_dma_channel_setup(HS_CH_RX);
        hs_dma_channel_setup(HS_CH_CRC);
        hs_nvic_enable(STM32N6_IRQ_GPDMA1_CH(HS_CH_RX));
        hs_nvic_enable(STM32N6_IRQ_GPDMA1_CH(HS_CH_CRC));
        hs_dma_chan_up = 1U;
        fault = hs_list_build(&hs_list_rx, tensor_len);
    }
    if (fault == 0U) {
        fault = hs_list_build(&hs_list_crc, tensor_len);
    }
    if (fault == 0U && frame_len != 0U) {
        fault = hs_list_build(&hs_list_frame, frame_len);
    }
    if (fault != 0U) {
        hs_dma_teardown();
        return fault;
    }
    hs_dma_ready = 1U;
    return 0U;
}

/*---------------------------------------------------------------------------*/
/* UART                                                                      */
/*---------------------------------------------------------------------------*/

/* 8N1, FIFO on, no flow control.  tiku_uart_init() already set the pins, the
 * HSI kernel clock and the APB2 clock; only the registers change here.  The
 * receiver stays off (and so silent) until hs_hw_rx_ring_start(); line errors
 * interrupt from here on. */
uint32_t hs_hw_uart_init(uint32_t baud) {
    uint32_t div;
    uint32_t clk;
    uint32_t brr;

    hs_baud = baud;

    /* Let the boot text leave before the line changes speed. */
    hs_uart_drain(HS_UART_NS);
    if (hs_uart_make_secure() != 0) {
        return HS_FAULT_USART_SECURE;
    }
    hs_uart_secure = 1U;

    /* The HSI rate reaching the USART, as tiku_uart_arch.c computes it. */
    div = (TIKU_REG32(STM32N6_RCC_HSICFGR) & STM32N6_RCC_HSICFGR_DIV_MSK) >>
          STM32N6_RCC_HSICFGR_DIV_POS;
    clk = (uint32_t)(STM32N6_HSI_HZ >> div);
    brr = (clk + baud / 2U) / baud;     /* 64 MHz / 921600: 69, +0.6 % */
    if (brr < 16U) {
        brr = 16U;
    }

    TIKU_REG32(STM32N6_USART_CR1(HS_UART))   = 0UL;    /* UE off first */
    TIKU_REG32(STM32N6_USART_CR2(HS_UART))   = STM32N6_USART_CR2_RTOEN;
    TIKU_REG32(STM32N6_USART_CR3(HS_UART))   = STM32N6_USART_CR3_EIE |
                                               STM32N6_USART_CR3_DDRE |
                                               STM32N6_USART_CR3_DMAT;
    TIKU_REG32(STM32N6_USART_PRESC(HS_UART)) = 0UL;
    TIKU_REG32(STM32N6_USART_BRR(HS_UART))   = brr;
    TIKU_REG32(STM32N6_USART_RTOR(HS_UART))  = baud / 10U;  /* 100 ms until
                                                             hs_hw_uart_set_rto */
    TIKU_REG32(STM32N6_USART_ICR(HS_UART))   = HS_USART_CLEAR;
    TIKU_REG32(STM32N6_USART_CR1(HS_UART))   = STM32N6_USART_CR1_FIFOEN |
                                               STM32N6_USART_CR1_TE |
                                               STM32N6_USART_CR1_UE;
    hs_ring_head = 0U;
    hs_ring_tail = 0U;

    /* TX channel. */
    TIKU_REG32(STM32N6_RCC_AHB5ENR) |= STM32N6_RCC_AHB5ENR_HPDMA1;
    (void)TIKU_REG32(STM32N6_RCC_AHB5ENR);
    hs_dma_channel_setup(HS_CH_TX);
    hs_nvic_enable(STM32N6_IRQ_GPDMA1_CH(HS_CH_TX));
    hs_nvic_enable(STM32N6_IRQ_USART1);
    return 0U;
}

/* Channels and interrupts off, USART1 non-secure again and back in the
 * console's configuration. */
void hs_hw_uart_release(void) {
    hs_dma_teardown();
    hs_nvic_disable(STM32N6_IRQ_USART1);
    hs_nvic_disable(STM32N6_IRQ_GPDMA1_CH(HS_CH_TX));
    hs_dma_channel_stop(HS_CH_TX);
    if (!hs_uart_secure) {
        return;
    }
    hs_uart_drain(HS_UART);
    TIKU_REG32(STM32N6_USART_CR1(HS_UART)) = 0UL;
    TIKU_REG32(STM32N6_USART_CR3(HS_UART)) = 0UL;
    TIKU_REG32(STM32N6_RIFSC_RISC_SECCFGR0)  &= ~STM32N6_RIFSC_USART1_BIT;
    TIKU_REG32(STM32N6_RIFSC_RISC_PRIVCFGR0) &= ~STM32N6_RIFSC_USART1_BIT;
    hs_uart_secure = 0U;
    tiku_uart_init();
}

/* Receiver timeout, in milliseconds: RTOR = ms * baud / 1000 bit times. */
void hs_hw_uart_set_rto(uint32_t ms) {
    uint64_t bits = (uint64_t)ms * hs_baud / 1000U;

    if (bits < 1U) {
        bits = 1U;
    }
    if (bits > STM32N6_USART_RTOR_RTO_MSK) {
        bits = STM32N6_USART_RTOR_RTO_MSK;      /* about 18 s at 921600 */
    }
    TIKU_REG32(STM32N6_USART_RTOR(HS_UART)) = (uint32_t)bits;
}

/*---------------------------------------------------------------------------*/
/* Receive                                                                   */
/*---------------------------------------------------------------------------*/

/* IDLE reception: receiver on, RXFNE interrupt into the ring, RTO interrupt
 * on.  Interrupts are masked while the FIFO and the flags are cleared, so the
 * ISR never sees a half-reset receiver. */
void hs_hw_rx_ring_start(void) {
    const uint32_t irqs = STM32N6_USART_CR1_RXFNEIE | STM32N6_USART_CR1_RTOIE;

    tiku_atomic_enter();
    TIKU_REG32(STM32N6_USART_CR1(HS_UART)) &= ~irqs;
    tiku_atomic_exit();
    for (unsigned long spins = HS_SPINS; spins > 0UL; --spins) {
        if ((TIKU_REG32(STM32N6_USART_ISR(HS_UART)) &
             STM32N6_USART_ISR_RXFNE) == 0UL) {
            break;
        }
        (void)TIKU_REG32(STM32N6_USART_RDR(HS_UART));
    }
    TIKU_REG32(STM32N6_USART_ICR(HS_UART)) = HS_USART_RXCLEAR;
    tiku_atomic_enter();
    TIKU_REG32(STM32N6_USART_CR1(HS_UART)) |=
        STM32N6_USART_CR1_RE | irqs;
    tiku_atomic_exit();
}

/* Stop IDLE reception (RXFNE interrupt off).  RE and RTO stay on. */
void hs_hw_rx_ring_stop(void) {
    tiku_atomic_enter();
    TIKU_REG32(STM32N6_USART_CR1(HS_UART)) &= ~STM32N6_USART_CR1_RXFNEIE;
    tiku_atomic_exit();
}

/* Take the oldest byte from the ring, or return 0 when it is empty. */
int hs_hw_rx_getc(uint8_t *b) {
    const uint16_t tail = hs_ring_tail;

    if (tail == hs_ring_head) {
        return 0;
    }
    *b = hs_ring[tail];
    hs_ring_tail = (uint16_t)((tail + 1U) & (HS_RING_SIZE - 1U));
    return 1;
}

/* Drop every byte waiting in the ring. */
void hs_hw_rx_flush(void) {
    hs_ring_tail = hs_ring_head;
}

uint32_t hs_hw_rx_drops(void) {
    return hs_ring_drops;
}

uint32_t hs_hw_rto_count(void) {
    return hs_rto_count;
}

/* The list for a transfer of len bytes, or NULL. */
static const hs_dma_list_t *hs_list_for(const hs_dma_list_t *tensor,
                                        uint32_t len) {
    if (len == 0U) {
        return NULL;
    }
    return len == tensor->len ? tensor
                              : (len == hs_list_frame.len ? &hs_list_frame
                                                          : NULL);
}

/* Arm the RX DMA: USART1 RDR -> dst over the list for len, then CR3.DMAR = 1.
 * RTO stays on as the gap-between-bytes timeout.  A frame goes to PSRAM in
 * 32-bit writes, packed from the received bytes: dst must then be word
 * aligned.  Returns 0, or -1 if the DMA setup failed, len is neither the
 * tensor nor the frame length or the channel is busy. */
int hs_hw_rx_tensor_arm(void *dst, uint32_t len) {
    const uint32_t ch = HS_CH_RX;
    const hs_dma_list_t *l = hs_list_for(&hs_list_rx, len);

    if (!hs_dma_ready || !hs_uart_secure || l == NULL) {
        return -1;
    }
    if (TIKU_REG32(STM32N6_GPDMA_CR(ch)) & STM32N6_GPDMA_CR_EN) {
        return -1;
    }
    /* The host waits for READY before it sends: whatever the receiver holds
     * now is junk, and would shift the whole tensor. */
    for (unsigned long spins = HS_SPINS; spins > 0UL; --spins) {
        if ((TIKU_REG32(STM32N6_USART_ISR(HS_UART)) &
             STM32N6_USART_ISR_RXFNE) == 0UL) {
            break;
        }
        (void)TIKU_REG32(STM32N6_USART_RDR(HS_UART));
    }
    TIKU_REG32(STM32N6_USART_ICR(HS_UART)) = HS_USART_RXCLEAR;

    TIKU_REG32(STM32N6_GPDMA_FCR(ch)) = STM32N6_GPDMA_FCR_ALL;
    TIKU_REG32(STM32N6_GPDMA_TR1(ch)) =
        (STM32N6_GPDMA_DW_BYTE << STM32N6_GPDMA_TR1_SDW_POS) |
        (l == &hs_list_frame
             ? (STM32N6_GPDMA_DW_WORD << STM32N6_GPDMA_TR1_DDW_POS) |
                   STM32N6_GPDMA_TR1_PAM_PACK
             : (STM32N6_GPDMA_DW_BYTE << STM32N6_GPDMA_TR1_DDW_POS)) |
        STM32N6_GPDMA_TR1_DINC |
        STM32N6_GPDMA_TR1_SSEC | STM32N6_GPDMA_TR1_DSEC |
        HS_RX_PORTS;
    TIKU_REG32(STM32N6_GPDMA_TR2(ch)) =
        STM32N6_HPDMA1_REQ_USART1_RX | STM32N6_GPDMA_TR2_TCEM_LAST_LLI;
    TIKU_REG32(STM32N6_GPDMA_BR1(ch)) = l->first;
    TIKU_REG32(STM32N6_GPDMA_SAR(ch)) = (uint32_t)STM32N6_USART_RDR(HS_UART);
    TIKU_REG32(STM32N6_GPDMA_DAR(ch)) = (uint32_t)(uintptr_t)dst;
    TIKU_REG32(STM32N6_GPDMA_LBAR(ch)) = l->head_base;
    TIKU_REG32(STM32N6_GPDMA_LLR(ch)) = l->head_llr;
#if HS_FAULT_INJECT
    if (hs_hw_inject == HS_INJ_RX_USEF) {
        hs_hw_inject = HS_INJ_NONE;
        /* Word-wide writes to an odd address: a user-setting error. */
        TIKU_REG32(STM32N6_GPDMA_TR1(ch)) |=
            STM32N6_GPDMA_DW_WORD << STM32N6_GPDMA_TR1_DDW_POS;
        TIKU_REG32(STM32N6_GPDMA_DAR(ch)) = (uint32_t)(uintptr_t)dst + 1U;
    } else if (hs_hw_inject == HS_INJ_RX_LINK) {
        hs_hw_inject = HS_INJ_NONE;
        TIKU_REG32(STM32N6_GPDMA_LBAR(ch)) = 0UL;   /* nodes read from page 0 */
    }
#endif
    hs_rx_list = l;
    hs_rx_gap_mark = hs_rto_count;
    hs_rx_phase = 1U;
    TIKU_REG32(STM32N6_GPDMA_CR(ch)) = (3UL << STM32N6_GPDMA_CR_PRIO_POS) |
                                       HS_DMA_IRQS | STM32N6_GPDMA_CR_EN;
    tiku_atomic_enter();
    TIKU_REG32(STM32N6_USART_CR3(HS_UART)) |= STM32N6_USART_CR3_DMAR;
    tiku_atomic_exit();
    return 0;
}

/* Bytes the RX DMA has still to write: what is left of the current block plus
 * every block after it.  LLR holds the next node to load, so the nodes from
 * that one on are not started.  LLR is read twice: a block boundary between
 * the reads would pair a stale BNDT with a fresh LLR.  0 once complete. */
uint32_t hs_hw_rx_tensor_remaining(void) {
    const uint32_t ch = HS_CH_RX;
    uint32_t llr;
    uint32_t rem;

    if (hs_rx_phase != 1U) {
        return 0U;
    }
    do {
        llr = TIKU_REG32(STM32N6_GPDMA_LLR(ch));
        rem = TIKU_REG32(STM32N6_GPDMA_BR1(ch)) & STM32N6_GPDMA_BR1_BNDT_MSK;
        if (llr & STM32N6_GPDMA_LLR_ULL) {
            unsigned j = 0U;

            while (j < hs_rx_list->n &&
                   ((uint32_t)(uintptr_t)hs_rx_list->node[j] &
                    STM32N6_GPDMA_LLR_LA_MSK) !=
                       (llr & STM32N6_GPDMA_LLR_LA_MSK)) {
                ++j;
            }
            for (; j < hs_rx_list->n; ++j) {
                rem += hs_rx_list->node[j]->br1;
            }
        }
    } while (TIKU_REG32(STM32N6_GPDMA_LLR(ch)) != llr);
    return rem;
}

/* The tensor is in memory: the DMA ran to the end of its last block. */
int hs_hw_rx_tensor_complete(void) {
    return hs_rx_phase == 2U;
}

/* Has the receiver timed out since the transfer was armed?  A gap event
 * queued before then belongs to an earlier packet. */
int hs_hw_rx_gap_fresh(void) {
    return hs_rto_count != hs_rx_gap_mark;
}

/* Abort the RX DMA (suspend, then reset the channel); CR3.DMAR = 0. */
void hs_hw_rx_tensor_abort(void) {
    if (!hs_uart_secure) {
        return;
    }
    tiku_atomic_enter();
    TIKU_REG32(STM32N6_USART_CR3(HS_UART)) &= ~STM32N6_USART_CR3_DMAR;
    tiku_atomic_exit();
    hs_dma_channel_stop(HS_CH_RX);
    hs_rx_phase = 0U;
}

/* RUN: receiver off (RE = 0, RXFNEIE = 0, RTOIE = 0, DMAR = 0), so no UART
 * interrupt reaches the timed regions. */
void hs_hw_rx_disable(void) {
    if (!hs_uart_secure) {
        return;
    }
    tiku_atomic_enter();
    TIKU_REG32(STM32N6_USART_CR1(HS_UART)) &=
        ~(STM32N6_USART_CR1_RE | STM32N6_USART_CR1_RXFNEIE |
          STM32N6_USART_CR1_RTOIE);
    TIKU_REG32(STM32N6_USART_CR3(HS_UART)) &= ~STM32N6_USART_CR3_DMAR;
    tiku_atomic_exit();
    TIKU_REG32(STM32N6_USART_ICR(HS_UART)) = STM32N6_USART_ICR_RTOCF;
}

/*---------------------------------------------------------------------------*/
/* Transmit                                                                  */
/*---------------------------------------------------------------------------*/

/* buf -> USART1 TDR, len bytes in one block.  The caller has cleaned the
 * D-cache over buf. */
int hs_hw_tx_start(const void *buf, uint32_t len) {
    const uint32_t ch = HS_CH_TX;

    if (len == 0U || len > STM32N6_GPDMA_BR1_BNDT_MSK) {
        return -1;
    }
    if (TIKU_REG32(STM32N6_GPDMA_CR(ch)) & STM32N6_GPDMA_CR_EN) {
        return -1;
    }
    TIKU_REG32(STM32N6_GPDMA_FCR(ch)) = STM32N6_GPDMA_FCR_ALL;
    TIKU_REG32(STM32N6_GPDMA_TR1(ch)) =
        (STM32N6_GPDMA_DW_BYTE << STM32N6_GPDMA_TR1_SDW_POS) |
        (STM32N6_GPDMA_DW_BYTE << STM32N6_GPDMA_TR1_DDW_POS) |
        STM32N6_GPDMA_TR1_SINC |
        STM32N6_GPDMA_TR1_SSEC | STM32N6_GPDMA_TR1_DSEC |
        HS_TX_PORTS;
    TIKU_REG32(STM32N6_GPDMA_TR2(ch)) =
        STM32N6_HPDMA1_REQ_USART1_TX | STM32N6_GPDMA_TR2_DREQ;
    TIKU_REG32(STM32N6_GPDMA_BR1(ch)) = len;
    TIKU_REG32(STM32N6_GPDMA_SAR(ch)) = (uint32_t)(uintptr_t)buf;
    TIKU_REG32(STM32N6_GPDMA_DAR(ch)) = (uint32_t)STM32N6_USART_TDR(HS_UART);
    TIKU_REG32(STM32N6_GPDMA_LLR(ch)) = 0UL;
#if HS_FAULT_INJECT
    if (hs_hw_inject == HS_INJ_TX_USEF) {
        hs_hw_inject = HS_INJ_NONE;
        /* Half-word reads from an odd address: a user-setting error. */
        TIKU_REG32(STM32N6_GPDMA_TR1(ch)) =
            (TIKU_REG32(STM32N6_GPDMA_TR1(ch)) &
             ~(3UL << STM32N6_GPDMA_TR1_SDW_POS)) |
            (STM32N6_GPDMA_DW_HALF << STM32N6_GPDMA_TR1_SDW_POS);
        TIKU_REG32(STM32N6_GPDMA_SAR(ch)) = (uint32_t)(uintptr_t)buf + 1U;
    }
#endif
    TIKU_REG32(STM32N6_GPDMA_CR(ch))  = HS_DMA_IRQS | STM32N6_GPDMA_CR_EN;
    return 0;
}

/*---------------------------------------------------------------------------*/
/* CRC                                                                       */
/*---------------------------------------------------------------------------*/

/* Reset the CRC unit (CRC-32 polynomial, INIT 0xFFFFFFFF, REV_IN word,
 * REV_OUT bit: with 32-bit writes of little-endian data, word reversal makes
 * the first byte of memory the first byte of the CRC) and start the
 * memory -> CRC_DR DMA over the list. */
static int hs_crc_start(const void *src, const hs_dma_list_t *l) {
    const uint32_t ch = HS_CH_CRC;

    if (!hs_dma_ready) {
        return -1;
    }
    if (TIKU_REG32(STM32N6_GPDMA_CR(ch)) & STM32N6_GPDMA_CR_EN) {
        return -1;
    }
    TIKU_REG32(STM32N6_CRC_INIT) = 0xFFFFFFFFUL;
    TIKU_REG32(STM32N6_CRC_CR) =
        STM32N6_CRC_CR_REV_IN_WORD | STM32N6_CRC_CR_REV_OUT_BIT;
    TIKU_REG32(STM32N6_CRC_CR) =
        STM32N6_CRC_CR_REV_IN_WORD | STM32N6_CRC_CR_REV_OUT_BIT |
        STM32N6_CRC_CR_RESET;
    (void)TIKU_REG32(STM32N6_CRC_CR);       /* the reset lands before the DMA */

    TIKU_REG32(STM32N6_GPDMA_FCR(ch)) = STM32N6_GPDMA_FCR_ALL;
    TIKU_REG32(STM32N6_GPDMA_TR1(ch)) =
        (STM32N6_GPDMA_DW_WORD << STM32N6_GPDMA_TR1_SDW_POS) |
        (STM32N6_GPDMA_DW_WORD << STM32N6_GPDMA_TR1_DDW_POS) |
        STM32N6_GPDMA_TR1_SINC |
        STM32N6_GPDMA_TR1_SSEC | STM32N6_GPDMA_TR1_DSEC |
        HS_CRC_PORTS;
    TIKU_REG32(STM32N6_GPDMA_TR2(ch)) =
        STM32N6_GPDMA_TR2_SWREQ | STM32N6_GPDMA_TR2_TCEM_LAST_LLI;
    TIKU_REG32(STM32N6_GPDMA_BR1(ch)) = l->first;
    TIKU_REG32(STM32N6_GPDMA_SAR(ch)) = (uint32_t)(uintptr_t)src;
    TIKU_REG32(STM32N6_GPDMA_DAR(ch)) = (uint32_t)STM32N6_CRC_DR;
    TIKU_REG32(STM32N6_GPDMA_LBAR(ch)) = l->head_base;
    TIKU_REG32(STM32N6_GPDMA_LLR(ch)) = l->head_llr;
#if HS_FAULT_INJECT
    if (hs_hw_inject == HS_INJ_CRC_USEF) {
        hs_hw_inject = HS_INJ_NONE;
        TIKU_REG32(STM32N6_GPDMA_SAR(ch)) = (uint32_t)(uintptr_t)src + 1U;
    }
#endif
    TIKU_REG32(STM32N6_GPDMA_CR(ch))  = HS_DMA_IRQS | STM32N6_GPDMA_CR_EN;
    return 0;
}

/* The tensor or frame CRC over the list built at init. */
int hs_hw_crc_dma_start(const void *src, uint32_t len) {
    const hs_dma_list_t *l = hs_list_for(&hs_list_crc, len);

    return l == NULL ? -1 : hs_crc_start(src, l);
}

/* CRC_DR after the CRC DMA, before the final XOR. */
uint32_t hs_hw_crc_read(void) {
    return TIKU_REG32(STM32N6_CRC_DR);
}

int hs_hw_crc_test_start(const void *src, uint32_t len) {
    hs_hw_crc_test_end();
    if (!hs_dma_ready || hs_list_build(&hs_list_tmp, len) != 0U) {
        return -1;
    }
    return hs_crc_start(src, &hs_list_tmp);
}

void hs_hw_crc_test_end(void) {
    hs_list_free(&hs_list_tmp);
}

/*---------------------------------------------------------------------------*/
/* Interrupts                                                                */
/*---------------------------------------------------------------------------*/

/* TX DMA transfer complete or error.  Posts on DMA TC, not USART TC: the
 * next TX DMA only queues behind the bytes still in the FIFO. */
void tiku_stm32n6_gpdma_ch2_isr(void) {
    const uint32_t sr = TIKU_REG32(STM32N6_GPDMA_SR(HS_CH_TX));

    TIKU_REG32(STM32N6_GPDMA_FCR(HS_CH_TX)) = STM32N6_GPDMA_FCR_ALL;
    TIKU_REG32(STM32N6_GPDMA_CR(HS_CH_TX))  = 0UL;
    if (sr & HS_DMA_ERRORS) {
        hs_isr_fault(HS_FAULT_DMA_TX);
    } else if (sr & STM32N6_GPDMA_SR_TCF) {
        hs_isr_post(HS_EV_TX_DONE, HS_PEND_TX_DONE);
    }
}

/* USART1 interrupt: line errors, received bytes, receiver timeout.
 *
 * Bytes are handled before the timeout so a gap event never overtakes the
 * bytes that came just before it: RTOF is read in the same snapshot as the
 * flags, so every byte received before it is in the FIFO when the loop runs.
 * In FIFO mode FE and NE belong to the byte at the front of the FIFO; that
 * byte still goes into the ring, and the packet CRCs reject it. */
void tiku_stm32n6_usart1_isr(void) {
    const uint32_t isr = TIKU_REG32(STM32N6_USART_ISR(HS_UART));
    const uint32_t cr1 = TIKU_REG32(STM32N6_USART_CR1(HS_UART));
    const uint32_t err = isr & (STM32N6_USART_ISR_ORE | STM32N6_USART_ISR_FE |
                                STM32N6_USART_ISR_NE);

    if (err != 0UL) {
        uint32_t code;

        if (err & STM32N6_USART_ISR_ORE) {
            code = HS_FAULT_USART_ORE;
        } else if (err & STM32N6_USART_ISR_FE) {
            code = HS_FAULT_USART_FE;
        } else {
            code = HS_FAULT_USART_NE;
        }
        TIKU_REG32(STM32N6_USART_ICR(HS_UART)) =
            STM32N6_USART_ICR_FECF | STM32N6_USART_ICR_NECF |
            STM32N6_USART_ICR_ORECF;
        hs_isr_fault(code);
    }

    if (cr1 & STM32N6_USART_CR1_RXFNEIE) {
        uint16_t head = hs_ring_head;
        int got = 0;

        while (TIKU_REG32(STM32N6_USART_ISR(HS_UART)) &
               STM32N6_USART_ISR_RXFNE) {
            const uint8_t b =
                (uint8_t)TIKU_REG32(STM32N6_USART_RDR(HS_UART));
            const uint16_t next = (uint16_t)((head + 1U) & (HS_RING_SIZE - 1U));

            got = 1;
            if (next == hs_ring_tail) {
                ++hs_ring_drops;        /* full: lose the newest byte */
            } else {
                hs_ring[head] = b;
                head = next;
            }
        }
        hs_ring_head = head;
        if (got) {
            hs_isr_rx_ready();
        }
    }

    if ((cr1 & STM32N6_USART_CR1_RTOIE) && (isr & STM32N6_USART_ISR_RTOF)) {
        TIKU_REG32(STM32N6_USART_ICR(HS_UART)) = STM32N6_USART_ICR_RTOCF;
        ++hs_rto_count;
        hs_isr_post(HS_EV_RX_GAP, HS_PEND_RX_GAP);
    }
}

/* RX DMA transfer complete (end of the last list node) or error.  On
 * completion RTO and DMAR go off before the event is posted, so a receiver
 * timeout cannot follow a complete tensor. */
void tiku_stm32n6_gpdma_ch1_isr(void) {
    const uint32_t sr = TIKU_REG32(STM32N6_GPDMA_SR(HS_CH_RX));

    TIKU_REG32(STM32N6_GPDMA_FCR(HS_CH_RX)) = STM32N6_GPDMA_FCR_ALL;
    if (sr & HS_DMA_ERRORS) {
        TIKU_REG32(STM32N6_GPDMA_CR(HS_CH_RX)) = 0UL;
        TIKU_REG32(STM32N6_USART_CR3(HS_UART)) &= ~STM32N6_USART_CR3_DMAR;
        hs_rx_phase = 0U;
        hs_isr_fault(HS_FAULT_DMA_RX);
    } else if (sr & STM32N6_GPDMA_SR_TCF) {
        TIKU_REG32(STM32N6_GPDMA_CR(HS_CH_RX)) = 0UL;
        TIKU_REG32(STM32N6_USART_CR3(HS_UART)) &= ~STM32N6_USART_CR3_DMAR;
        TIKU_REG32(STM32N6_USART_CR1(HS_UART)) &= ~STM32N6_USART_CR1_RTOIE;
        TIKU_REG32(STM32N6_USART_ICR(HS_UART)) = STM32N6_USART_ICR_RTOCF;
        hs_rx_phase = 2U;
        hs_isr_post(HS_EV_TENSOR_DONE, HS_PEND_TENSOR_DONE);
    }
}

/* CRC DMA transfer complete (end of the last list node) or error. */
void tiku_stm32n6_gpdma_ch3_isr(void) {
    const uint32_t sr = TIKU_REG32(STM32N6_GPDMA_SR(HS_CH_CRC));

    TIKU_REG32(STM32N6_GPDMA_FCR(HS_CH_CRC)) = STM32N6_GPDMA_FCR_ALL;
    TIKU_REG32(STM32N6_GPDMA_CR(HS_CH_CRC))  = 0UL;
    if (sr & HS_DMA_ERRORS) {
        hs_isr_fault(HS_FAULT_DMA_CRC);
    } else if (sr & STM32N6_GPDMA_SR_TCF) {
        hs_isr_post(HS_EV_CRC_DONE, HS_PEND_CRC_DONE);
    }
}

#endif /* TIKU_APP_STM32N6570_DK_HARNESS */
