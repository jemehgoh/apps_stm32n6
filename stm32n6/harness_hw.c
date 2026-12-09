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
 * STATUS: R3.  UART set-up, the TX channel and IDLE reception (RX ring, receiver
 * timeout, USART1 ISR) work; the CRC DMA (R4) and the tensor RX DMA (R5) are
 * still stubs marked TODO. */
#include "tiku.h"

#if defined(TIKU_APP_STM32N6570_DK_HARNESS)

#include <stddef.h>
#include <stdint.h>

#include <arch/stm32n6/tiku_stm32n6_regs.h>
#include <arch/stm32n6/tiku_uart_arch.h>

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

/* IDLE receive ring: the USART ISR writes head, the process writes tail. */
static volatile uint8_t  hs_ring[HS_RING_SIZE];
static volatile uint16_t hs_ring_head;
static volatile uint16_t hs_ring_tail;
static volatile uint32_t hs_ring_drops;     /* bytes lost to a full ring */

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

    TIKU_REG32(STM32N6_USART_CR1(HS_UART)) &= ~irqs;
    for (unsigned long spins = HS_SPINS; spins > 0UL; --spins) {
        if ((TIKU_REG32(STM32N6_USART_ISR(HS_UART)) &
             STM32N6_USART_ISR_RXFNE) == 0UL) {
            break;
        }
        (void)TIKU_REG32(STM32N6_USART_RDR(HS_UART));
    }
    TIKU_REG32(STM32N6_USART_ICR(HS_UART)) = HS_USART_RXCLEAR;
    TIKU_REG32(STM32N6_USART_CR1(HS_UART)) |=
        STM32N6_USART_CR1_RE | irqs;
}

/* Stop IDLE reception (RXFNE interrupt off).  RE and RTO stay on. */
void hs_hw_rx_ring_stop(void) {
    TIKU_REG32(STM32N6_USART_CR1(HS_UART)) &= ~STM32N6_USART_CR1_RXFNEIE;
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

/* Arm the RX DMA: USART1 RDR -> dst, len bytes, then CR3.DMAR = 1.  RTO stays
 * on as the gap-between-bytes timeout.  Returns 0 or a negative code. */
int hs_hw_rx_tensor_arm(void *dst, uint32_t len) {
    (void)dst;
    (void)len;
    /* TODO (R5).  Until then refuse: the harness answers IMAGE_HDR with
     * ERROR(INTERNAL) and stays in IDLE, instead of waiting for a DMA that
     * was never started. */
    return -1;
}

/* Bytes the RX DMA has still to write (0 once it is complete). */
uint32_t hs_hw_rx_tensor_remaining(void) {
    return 0U;      /* TODO: remaining BNDT of the current node + later nodes */
}

/* Abort the RX DMA (suspend, then reset the channel); CR3.DMAR = 0. */
void hs_hw_rx_tensor_abort(void) {
    /* TODO */
}

/* RUN: receiver off (RE = 0, RXFNEIE = 0, RTOIE = 0), so no UART interrupt
 * reaches the timed regions.  TODO (R5): also CR3.DMAR = 0. */
void hs_hw_rx_disable(void) {
    TIKU_REG32(STM32N6_USART_CR1(HS_UART)) &=
        ~(STM32N6_USART_CR1_RE | STM32N6_USART_CR1_RXFNEIE |
          STM32N6_USART_CR1_RTOIE);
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
    TIKU_REG32(STM32N6_GPDMA_CR(ch))  = HS_DMA_IRQS | STM32N6_GPDMA_CR_EN;
    return 0;
}

/*---------------------------------------------------------------------------*/
/* CRC (TODO: R4)                                                            */
/*---------------------------------------------------------------------------*/

/* Reset the CRC unit (CRC-32, REV_IN word, REV_OUT, INIT 0xFFFFFFFF) and
 * start the memory -> CRC_DR DMA over len bytes of src. */
int hs_hw_crc_dma_start(const void *src, uint32_t len) {
    (void)src;
    (void)len;
    return 0;       /* TODO */
}

/* CRC_DR after the CRC DMA, before the final XOR. */
uint32_t hs_hw_crc_read(void) {
    return 0U;      /* TODO */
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
        hs_isr_post(HS_EV_RX_GAP, HS_PEND_RX_GAP);
    }
}

/* RX DMA transfer complete (last node) or error.  TODO (R5): rename to
 * tiku_stm32n6_gpdma_ch1_isr.  On completion: RTOIE = 0 and DMAR = 0 before
 * posting, so a receiver timeout cannot follow a complete tensor. */
void hs_dma_rx_isr(void) {
    /* TODO: DTEF/ULEF/USEF -> hs_isr_fault(HS_FAULT_DMA_RX);
     *       TCF -> hs_isr_post(HS_EV_TENSOR_DONE, HS_PEND_TENSOR_DONE) */
}

/* CRC DMA transfer complete or error.  TODO (R4): rename to
 * tiku_stm32n6_gpdma_ch3_isr. */
void hs_dma_crc_isr(void) {
    /* TODO: DTEF/ULEF/USEF -> hs_isr_fault(HS_FAULT_DMA_CRC);
     *       TCF -> hs_isr_post(HS_EV_CRC_DONE, HS_PEND_CRC_DONE) */
}

#endif /* TIKU_APP_STM32N6570_DK_HARNESS */
