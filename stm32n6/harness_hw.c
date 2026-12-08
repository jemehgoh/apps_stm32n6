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
 * STATUS: R2.  UART set-up and the TX channel work; reception (R3), the CRC
 * DMA (R4) and the tensor RX DMA (R5) are still stubs marked TODO. */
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

static uint32_t hs_baud;
static uint8_t  hs_uart_secure;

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
 * HSI kernel clock and the APB2 clock; only the registers change here.  Line
 * error interrupts (CR3.EIE) and the USART1 NVIC line wait for the USART ISR
 * (R3): with only a stub handler, a framing error would retrigger forever. */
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
    TIKU_REG32(STM32N6_USART_CR3(HS_UART))   = STM32N6_USART_CR3_DDRE |
                                               STM32N6_USART_CR3_DMAT;
    TIKU_REG32(STM32N6_USART_PRESC(HS_UART)) = 0UL;
    TIKU_REG32(STM32N6_USART_BRR(HS_UART))   = brr;
    TIKU_REG32(STM32N6_USART_RTOR(HS_UART))  = 0UL;    /* hs_hw_uart_set_rto */
    TIKU_REG32(STM32N6_USART_ICR(HS_UART))   = HS_USART_CLEAR;
    TIKU_REG32(STM32N6_USART_CR1(HS_UART))   = STM32N6_USART_CR1_FIFOEN |
                                               STM32N6_USART_CR1_TE |
                                               STM32N6_USART_CR1_RE |
                                               STM32N6_USART_CR1_UE;

    /* TX channel. */
    TIKU_REG32(STM32N6_RCC_AHB5ENR) |= STM32N6_RCC_AHB5ENR_HPDMA1;
    (void)TIKU_REG32(STM32N6_RCC_AHB5ENR);
    hs_dma_channel_setup(HS_CH_TX);
    hs_nvic_enable(STM32N6_IRQ_GPDMA1_CH(HS_CH_TX));
    return 0U;
}

/* Channels and interrupts off, USART1 non-secure again and back in the
 * console's configuration. */
void hs_hw_uart_release(void) {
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
    (void)ms;       /* TODO (R3): RTOR = (uint32_t)((uint64_t)ms * hs_baud / 1000) */
}

/*---------------------------------------------------------------------------*/
/* Receive (TODO: R3, R5)                                                    */
/*---------------------------------------------------------------------------*/

/* IDLE reception: RE on, RXFNE interrupt into hs_ring, RTO interrupt on. */
void hs_hw_rx_ring_start(void) {
    /* TODO: drain RDR, clear ORE/FE/NE/RTOF, RE = 1, RXFNEIE = 1, RTOIE = 1 */
}

/* Stop IDLE reception (RXFNE interrupt off).  RE and RTO stay on. */
void hs_hw_rx_ring_stop(void) {
    /* TODO: RXFNEIE = 0 */
}

/* Arm the RX DMA: USART1 RDR -> dst, len bytes, then CR3.DMAR = 1.  RTO stays
 * on as the gap-between-bytes timeout.  Returns 0 or a negative code. */
int hs_hw_rx_tensor_arm(void *dst, uint32_t len) {
    (void)dst;
    (void)len;
    return 0;       /* TODO */
}

/* Bytes the RX DMA has still to write (0 once it is complete). */
uint32_t hs_hw_rx_tensor_remaining(void) {
    return 0U;      /* TODO: remaining BNDT of the current node + later nodes */
}

/* Abort the RX DMA (suspend, then reset the channel); CR3.DMAR = 0. */
void hs_hw_rx_tensor_abort(void) {
    /* TODO */
}

/* RUN: receiver off (RE = 0, RTOIE = 0, DMAR = 0), so no UART interrupt
 * reaches the timed regions. */
void hs_hw_rx_disable(void) {
    /* TODO */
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

/* USART1 interrupt.  TODO (R3): rename to tiku_stm32n6_usart1_isr. */
void hs_usart1_isr(void) {
    /* TODO, in this order:
     *  - FE / NE / ORE: clear, hs_isr_fault(HS_FAULT_USART_*)
     *  - RTOF: clear, hs_isr_post(HS_EV_RX_GAP, HS_PEND_RX_GAP)
     *  - RXFNE (IDLE only): while RXFNE, push RDR into hs_ring (count a drop
     *    when full), then tiku_process_poll(&harness_process) */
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
