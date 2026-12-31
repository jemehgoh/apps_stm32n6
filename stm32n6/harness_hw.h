/* STM32N6570-DK serial harness: hardware layer (USART1, HPDMA1, CRC).
 *
 * harness_hw.c drives the peripherals; stm32n6570_dk_harness.c holds the
 * protocol and the process.  The ISRs here report to the process through
 * hs_isr_post() and hs_isr_fault(), which the protocol file defines.
 *
 * USART1 is non-secure at boot, the console's state.  hs_hw_uart_init() makes
 * it secure and privileged in RIFSC so the HPDMA1 channels, which issue secure
 * transactions, can reach it, and hs_hw_uart_release() hands it back. */
#ifndef HARNESS_HW_H_
#define HARNESS_HW_H_

#include <stdint.h>

#include "tiku.h"

/*---------------------------------------------------------------------------*/
/* Fault codes, sent as ERROR(INTERNAL).detail                               */
/*---------------------------------------------------------------------------*/

#define HS_FAULT_USART_ORE      0x0001UL
#define HS_FAULT_USART_FE       0x0002UL
#define HS_FAULT_USART_NE       0x0003UL
#define HS_FAULT_USART_SECURE   0x0004UL    /* RIFSC refused the secure setup */
#define HS_FAULT_DMA_RX         0x0010UL
#define HS_FAULT_DMA_CRC        0x0011UL
#define HS_FAULT_DMA_TX         0x0012UL
#define HS_FAULT_CRC_START      0x0020UL
#define HS_FAULT_TX_BUSY        0x0021UL
#define HS_FAULT_NPU_TIMEOUT    0x0030UL
#define HS_FAULT_NPU_DEAD       0x0031UL
#define HS_FAULT_POOL_CREATE    0x0040UL    /* tiku_mem_pool_create failed */
#define HS_FAULT_POOL_PLACE     0x0041UL    /* pool not in AXISRAM / unaligned */
#define HS_FAULT_POOL_PAGE      0x0042UL    /* pool straddles a 64 KB page */
#define HS_FAULT_POOL_SIZE      0x0043UL    /* tensor needs too many blocks */
#define HS_FAULT_CRC_SECURE     0x0044UL    /* RIFSC refused the CRC setup */

/*---------------------------------------------------------------------------*/
/* Events                                                                    */
/*---------------------------------------------------------------------------*/

/* Private to harness_process.  TIKU_EVENT_USER + 1 is skipped: the DCMIPP
 * driver broadcasts it. */
#define HS_EV_RX_GAP            ((tiku_event_t)(TIKU_EVENT_USER + 0x10U))
#define HS_EV_TENSOR_DONE       ((tiku_event_t)(TIKU_EVENT_USER + 0x11U))
#define HS_EV_CRC_DONE          ((tiku_event_t)(TIKU_EVENT_USER + 0x12U))
#define HS_EV_TX_DONE           ((tiku_event_t)(TIKU_EVENT_USER + 0x13U))
#define HS_EV_FAULT             ((tiku_event_t)(TIKU_EVENT_USER + 0x14U))

/* hs_irq_pending bits: completions whose post failed, replayed on POLL. */
#define HS_PEND_RX_GAP          (1UL << 0)
#define HS_PEND_TENSOR_DONE     (1UL << 1)
#define HS_PEND_CRC_DONE        (1UL << 2)
#define HS_PEND_TX_DONE         (1UL << 3)
#define HS_PEND_FAULT           (1UL << 4)   /* code in hs_fault_code */

/* NVIC priority of every harness interrupt.  One level for all of them, the
 * level every kernel IRQ uses too, so no harness ISR preempts another. */
#define HS_IRQ_PRIO             0U

/*---------------------------------------------------------------------------*/
/* Fault injection (debug build, -DHS_FAULT_INJECT=1)                        */
/*---------------------------------------------------------------------------*/

/* IMAGE_HDR.reserved selects one injected fault for that image; a normal
 * image sends 0.  The hardware layer applies kinds 1 to 4 once, to the next
 * transfer of the channel concerned.  The errors are real DMA user-setting
 * and link errors, so the whole path is exercised: channel flags, ISR, event,
 * handler.  Production builds ignore the field. */
#ifndef HS_FAULT_INJECT
#define HS_FAULT_INJECT         0
#endif
#if HS_FAULT_INJECT
enum {
    HS_INJ_NONE     = 0,
    HS_INJ_RX_USEF  = 1,    /* RX channel: misaligned destination */
    HS_INJ_RX_LINK  = 2,    /* RX channel: list node fetched from a bad page */
    HS_INJ_CRC_USEF = 3,    /* CRC channel: misaligned source */
    HS_INJ_TX_USEF  = 4,    /* TX channel: misaligned source (the READY) */
    HS_INJ_NPU_WDT  = 5     /* NPU watchdog far shorter than an inference */
};
/* CONFIG.flags bit: after the ACK, stall 50 ms with interrupts masked, so
 * bytes sent meanwhile overrun the receiver FIFO (ORE). */
#define HS_INJ_CFG_STALL        0x8000U
extern volatile uint8_t hs_hw_inject;
#endif

/*---------------------------------------------------------------------------*/
/* Called from the ISRs; defined in stm32n6570_dk_harness.c                  */
/*---------------------------------------------------------------------------*/

/* Post ev to the harness, or record pend_bit for hs_on_rx_data to replay. */
void hs_isr_post(tiku_event_t ev, uint32_t pend_bit);

/* Record a fault and post HS_EV_FAULT; if the post fails, set HS_PEND_FAULT
 * (the last code wins). */
void hs_isr_fault(uint32_t code);

/* Bytes are waiting in the receive ring: poll the process. */
void hs_isr_rx_ready(void);

/*---------------------------------------------------------------------------*/
/* Hardware layer                                                            */
/*---------------------------------------------------------------------------*/

/* USART1 secure, baud 8N1 with the FIFO, TX DMA channel ready.  Returns 0, or
 * an HS_FAULT_* code if USART1 could not be made secure (nothing is sent). */
uint32_t hs_hw_uart_init(uint32_t baud);

/* Undo hs_hw_uart_init: channels and interrupts off, USART1 non-secure. */
void hs_hw_uart_release(void);

/* Receiver timeout, in milliseconds. */
void hs_hw_uart_set_rto(uint32_t ms);

/* IDLE reception into the ring: start (drops stale bytes and errors), stop. */
void hs_hw_rx_ring_start(void);
void hs_hw_rx_ring_stop(void);

/* The ring, filled by the USART ISR: take the oldest byte (returns 1, or 0
 * when empty), drop everything waiting, count bytes lost to a full ring. */
int hs_hw_rx_getc(uint8_t *b);
void hs_hw_rx_flush(void);
uint32_t hs_hw_rx_drops(void);
uint32_t hs_hw_rto_count(void);         /* receiver timeouts seen by the ISR */

/* RX DMA of the tensor, or of the frame (offload build; dst word aligned),
 * told apart by len: arm, bytes still to come, abort; receiver off. */
int hs_hw_rx_tensor_arm(void *dst, uint32_t len);
uint32_t hs_hw_rx_tensor_remaining(void);
void hs_hw_rx_tensor_abort(void);
void hs_hw_rx_disable(void);

/* Has the RX DMA finished the tensor?  Has the receiver timed out since the
 * transfer was armed?  Both guard against events left over from an earlier
 * transfer. */
int hs_hw_rx_tensor_complete(void);
int hs_hw_rx_gap_fresh(void);

/* HPDMA1 linked lists and the CRC unit (R4).  Creates the node pool on
 * tiku_mem_pool_create, builds the receive and CRC lists for tensor_len bytes
 * and, if frame_len is not 0 (offload build), the frame's list, makes the CRC unit secure (undone by hs_hw_uart_release) and sets up
 * channel 3.  Returns 0, or an HS_FAULT_POOL_* / HS_FAULT_CRC_SECURE code with
 * everything undone.  Call after hs_hw_uart_init. */
uint32_t hs_hw_dma_init(uint32_t tensor_len, uint32_t frame_len);

/* TX DMA of one packet.  Returns 0, or -1 if len is out of range or a
 * transfer is still running. */
int hs_hw_tx_start(const void *buf, uint32_t len);

/* CRC of the tensor or frame by DMA over the prebuilt list: start (len must be
 * the tensor_len or frame_len given to hs_hw_dma_init), then read CRC_DR once HS_EV_CRC_DONE
 * arrives.  Returns 0, or -1 if the channel is busy, the length is wrong or
 * hs_hw_dma_init failed. */
int hs_hw_crc_dma_start(const void *src, uint32_t len);
uint32_t hs_hw_crc_read(void);

/* Self-test support: the same transfer over any length that is a multiple of
 * 4, with a temporary list from the pool.  hs_hw_crc_test_end() frees it; call
 * it before the next start and when done. */
int hs_hw_crc_test_start(const void *src, uint32_t len);
void hs_hw_crc_test_end(void);

#endif /* HARNESS_HW_H_ */
