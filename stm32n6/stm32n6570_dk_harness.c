/* STM32N6570-DK serial harness: the edge pipeline fed by a host over the
 * ST-LINK virtual COM port, as specified in harness_protocol.md (protocol
 * version 1).  The host sends one int8 RGB888 tensor at a time; the board runs
 * the NPU, the COCO decoder and NMS (and, later, the features and the
 * discriminator) and returns detections and DWT cycle counts.
 *
 * Structure: one process, harness_process.  It waits for an event and hands it
 * to one callback per event:
 *
 *   TIKU_EVENT_INIT       hs_on_init         boot: UART, profiling, model, HELLO
 *   TIKU_EVENT_POLL       hs_on_rx_data      USART RX ISR put bytes in the ring
 *   HS_EV_RX_GAP          hs_on_rx_gap       USART receiver timeout (RTO)
 *   HS_EV_TENSOR_DONE     hs_on_tensor_done  RX DMA wrote the whole tensor
 *   HS_EV_CRC_DONE        hs_on_crc_done     CRC DMA fed the whole tensor
 *   TIKU_EVENT_NPU_DONE   hs_on_npu_done     LL-ATON finished the inference
 *   HS_EV_TX_DONE         hs_on_tx_done      TX DMA sent the reply
 *   HS_EV_FAULT           hs_on_fault        USART or DMA error flags
 *   TIKU_EVENT_TIMER      hs_on_timer        NPU watchdog expired
 *   TIKU_EVENT_EXIT       hs_on_exit         shutdown
 *
 * Callbacks run to completion and never block.  ISRs only acknowledge the
 * hardware and post an event; nothing is parsed in an ISR.  If a post fails
 * (queue full) the ISR records the event in hs_irq_pending and polls the
 * process; hs_on_rx_data replays those first, so no completion is lost.
 *
 * The CPU never reads or writes the NPU input buffer (protocol section 7.4):
 * the RX DMA writes it, a second DMA feeds it to the CRC peripheral, and the
 * NPU reads it.  Its D-cache lines are cleaned and invalidated once, at boot.
 *
 * STATUS: skeleton.  The protocol layer (framing, validation, the state
 * machine, the replies) is complete.  The hardware layer, the hs_hw_* functions
 * and the hs_*_isr handlers, are stubs marked TODO: USART1 needs RTO/DMA
 * register definitions and an NVIC vector, and the RX, TX and CRC DMA channels
 * need their request numbers, linked lists and vectors.  The tiku_prof API
 * does not exist yet either; hs_prof_* stands in for it.
 *
 * Build: make BOARD=stm32n6570_dk TIKU_STM32N6_DK_HARNESS_ENABLE=1
 *        TIKU_SHELL_ENABLE=0
 * USART1 is also the TikuOS console: nothing may print on it once the harness
 * runs, and the shell must not read it. */
#include "tiku.h"

#if defined(TIKU_APP_STM32N6570_DK_HARNESS)

#include <stddef.h>
#include <string.h>

#include <interfaces/npu/tiku_npu.h>

#include <arch/stm32n6/tiku_cache_arch.h>
#include <arch/stm32n6/tiku_cpu_freq_boot_arch.h>
#include <arch/stm32n6/tiku_npu_arch.h>
#include <arch/stm32n6/tiku_stm32n6_regs.h>

#include "edge_postprocess.h"
#include "harness_proto.h"

#if !(TIKU_HAS_NPU + 0)
#error "The harness needs TIKU_NPU_ENABLE=1"
#endif

/*---------------------------------------------------------------------------*/
/* Build-time parameters                                                     */
/*---------------------------------------------------------------------------*/

#ifndef HS_BAUD
#define HS_BAUD                 921600UL
#endif

/* Detections per RESULT.  The decoder keeps at most EDGE_PP_MAX_OUT; build
 * with -DEDGE_PP_MAX_OUT=101 (one above the cap, to detect truncation) for a
 * COCO mAP run with max_det = 100. */
#ifndef HS_MAX_DET
#define HS_MAX_DET              (EDGE_PP_MAX_OUT - 1)
#endif
_Static_assert(HS_MAX_DET >= 1 && HS_MAX_DET + 1 <= EDGE_PP_MAX_OUT,
               "HS_MAX_DET + 1 must fit in the decoder's output");

/* Discriminator feature vector.  0 until the feature and discriminator code
 * exists (hs_features, hs_discriminator). */
#ifndef HS_N_FEATURES
#define HS_N_FEATURES           0U
#endif
#ifndef HS_HAVE_DISC
#define HS_HAVE_DISC            0
#endif

/* Deployed (live) configuration, the CONFIG defaults at boot (section 5.3). */
#ifndef HS_DEPLOY_SCORE_FLOOR
#define HS_DEPLOY_SCORE_FLOOR   0.50f
#endif
#define HS_DEFAULT_RX_TIMEOUT_MS 100U

/* Firmware identity for HELLO: HS_GIT_SHA is the 40-hex-digit commit, passed
 * by apps.mk; HS_MODEL_CRC the CRC-32 of the deployed model blob. */
#ifndef HS_GIT_SHA
#define HS_GIT_SHA              ""
#endif
#ifndef HS_MODEL_CRC
#define HS_MODEL_CRC            0UL     /* TODO: compute from the model blob */
#endif

#define HS_MODEL_PATH           "/data/npu/network_rel.bin"
#define HS_NPU_TIMEOUT_TICKS    TIKU_CLOCK_SECOND

#define HS_RX_RING_SIZE         256U    /* power of two */
#define HS_HDR_SIZE             ((uint32_t)sizeof(pkt_hdr_t))
#define HS_RESULT_MAX           ((uint32_t)sizeof(result_hdr_t) + \
                                 (uint32_t)sizeof(det_t) * HS_MAX_DET + \
                                 4U * HS_N_FEATURES)
#define HS_SMALL_MAX            ((uint32_t)sizeof(log_hdr_t) + MAX_LOG_TEXT)
#define HS_TX_MAX               (HS_HDR_SIZE + \
                                 (HS_RESULT_MAX > HS_SMALL_MAX ? \
                                  HS_RESULT_MAX : HS_SMALL_MAX))

/* Fault codes, sent as ERROR(INTERNAL).detail. */
#define HS_FAULT_USART_ORE      0x0001UL
#define HS_FAULT_USART_FE       0x0002UL
#define HS_FAULT_USART_NE       0x0003UL
#define HS_FAULT_DMA_RX         0x0010UL
#define HS_FAULT_DMA_CRC        0x0011UL
#define HS_FAULT_DMA_TX         0x0012UL
#define HS_FAULT_CRC_START      0x0020UL
#define HS_FAULT_TX_BUSY        0x0021UL
#define HS_FAULT_NPU_TIMEOUT    0x0030UL
#define HS_FAULT_NPU_DEAD       0x0031UL

/*---------------------------------------------------------------------------*/
/* Events                                                                    */
/*---------------------------------------------------------------------------*/

/* Private to this process.  TIKU_EVENT_USER + 1 is skipped: the DCMIPP driver
 * broadcasts it. */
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

TIKU_PROCESS(harness_process, "N6 harness");

/*---------------------------------------------------------------------------*/
/* State                                                                     */
/*---------------------------------------------------------------------------*/

typedef enum {
    PS_SYNC0 = 0,       /* waiting for 0x54 */
    PS_SYNC1,           /* waiting for 0x4B */
    PS_HDR,             /* collecting the other 18 header bytes */
    PS_PAYLOAD,         /* collecting payload_len bytes */
    PS_SKIP,            /* discarding the payload of a rejected header */
} hs_parse_state_t;

static struct {
    uint8_t   state;            /* ST_IDLE, ST_RX_TENSOR, ST_RUN */
    uint16_t  seq;              /* seq of the request in progress */
    config_t  cfg;
    img_hdr_t img;              /* the tensor being received or run */
    hello_t   hello;            /* built at boot, sent as is */
    uint8_t   model_ok;         /* model input matches the protocol */
    uint8_t   npu_dead;         /* NPU watchdog fired: refuse images */

    /* parser */
    hs_parse_state_t ps;
    uint8_t   hdr_raw[sizeof(pkt_hdr_t)];
    uint32_t  hdr_n;
    pkt_hdr_t hdr;
    uint8_t   pl[MAX_CTRL_PAYLOAD];
    uint32_t  pl_n;

    /* TX: one packet in flight, one small packet pending */
    uint8_t   tx_busy;
    uint32_t  pend_len;

    /* diagnostics, readable with a debugger */
    uint32_t  rx_ring_drops;
    uint32_t  tx_drops;
    uint32_t  post_fails;
} hs;

static volatile uint8_t  hs_ring[HS_RX_RING_SIZE];
static volatile uint16_t hs_ring_head;          /* written by the USART ISR */
static uint16_t          hs_ring_tail;          /* read by the process */
static volatile uint32_t hs_irq_pending;
static volatile uint32_t hs_fault_code;         /* last fault, from an ISR */

/* The TX DMA reads these; clean the D-cache before every start. */
static uint8_t hs_tx_buf[HS_TX_MAX] __attribute__((aligned(32)));
static uint8_t hs_tx_pend[HS_HDR_SIZE + HS_SMALL_MAX] __attribute__((aligned(4)));

/* NPU */
static tiku_npu_model_t    hs_model;
static tiku_npu_model_io_t hs_io;
static void               *hs_in_buf;           /* model-owned input */
static uint32_t            hs_in_bytes;
static void               *hs_out_buf;
static uint32_t            hs_out_bytes;
static edge_pp_input_t     hs_pp_in;
static const void         *hs_run_in[TIKU_NPU_MODEL_MAX_IO];
static void               *hs_run_out[TIKU_NPU_MODEL_MAX_IO];
static struct tiku_timer   hs_npu_timer;

/* Pipeline results for the image in RUN */
static edge_det_t hs_dets[HS_MAX_DET + 1];
#if HS_N_FEATURES > 0
static float hs_feat[HS_N_FEATURES];
#endif

/*---------------------------------------------------------------------------*/
/* CRC-32/ISO-HDLC in software, for headers and control payloads             */
/*---------------------------------------------------------------------------*/

/* The CRC peripheral belongs to the tensor CRC DMA; packets of at most a few
 * kilobytes are checked here instead, so the two never share it. */
static uint32_t hs_crc32_update(uint32_t crc, const void *buf, size_t len) {
    static const uint32_t nib[16] = {
        0x00000000UL, 0x1DB71064UL, 0x3B6E20C8UL, 0x26D930ACUL,
        0x76DC4190UL, 0x6B6B51F4UL, 0x4DB26158UL, 0x5005713CUL,
        0xEDB88320UL, 0xF00F9344UL, 0xD6D6A3E8UL, 0xCB61B38CUL,
        0x9B64C2B0UL, 0x86D3D2D4UL, 0xA00AE278UL, 0xBDBDF21CUL,
    };
    const uint8_t *p = (const uint8_t *)buf;

    while (len-- > 0U) {
        crc ^= *p++;
        crc = (crc >> 4) ^ nib[crc & 0x0FU];
        crc = (crc >> 4) ^ nib[crc & 0x0FU];
    }
    return crc;
}

static uint32_t hs_crc32(const void *buf, size_t len) {
    return hs_crc32_update(0xFFFFFFFFUL, buf, len) ^ 0xFFFFFFFFUL;
}

/*---------------------------------------------------------------------------*/
/* Profiling shim (stands in for the tiku_prof API of protocol section 8.3)  */
/*---------------------------------------------------------------------------*/

/* TODO: replace with tiku_prof_* once it exists, with REGION_NPU begun and
 * ended inside the LL-ATON driver around its cache maintenance.  Until then
 * REGION_NPU here runs from tiku_npu_run() to the NPU_DONE dispatch, which
 * adds the event latency, and tim_npu / irq_npu are not measured (tim_hz = 0
 * tells the host to skip the cross-check). */
enum { HS_REGION_NPU = 0, HS_REGION_NMS, HS_REGION_FEAT, HS_REGION_DISC,
       HS_REGION_CROP };

static uint8_t  hs_prof_on;
static uint32_t hs_prof_t0[PROF_N_REGIONS];
static uint32_t hs_prof_cyc[PROF_N_REGIONS];
static uint16_t hs_prof_valid;
static uint32_t hs_prof_ovh;

static inline uint32_t hs_cycles(void) {
    return TIKU_REG32(STM32N6_DWT_CYCCNT);
}

static inline void hs_prof_begin(unsigned r) {
    if (hs_prof_on) {
        hs_prof_t0[r] = hs_cycles();
    }
}

static inline void hs_prof_end(unsigned r) {
    if (hs_prof_on) {
        hs_prof_cyc[r] = hs_cycles() - hs_prof_t0[r];
        hs_prof_valid |= (uint16_t)(1U << r);
    }
}

static void hs_prof_init(void) {
    uint32_t best = 0xFFFFFFFFUL;
    unsigned i;

    TIKU_REG32(STM32N6_SCB_DEMCR) |= STM32N6_SCB_DEMCR_TRCENA;
    TIKU_REG32(STM32N6_DWT_CTRL) |= STM32N6_DWT_CTRL_CYCCNTENA;

    /* Overhead of an empty begin/end pair: the smallest of a few tries. */
    hs_prof_on = 1U;
    for (i = 0U; i < 16U; ++i) {
        hs_prof_begin(HS_REGION_CROP);
        hs_prof_end(HS_REGION_CROP);
        if (hs_prof_cyc[HS_REGION_CROP] < best) {
            best = hs_prof_cyc[HS_REGION_CROP];
        }
    }
    hs_prof_ovh = best;
    memset(hs_prof_cyc, 0, sizeof hs_prof_cyc);
    hs_prof_valid = 0U;
}

/* Fill timing_t and clear the counters, once per image. */
static void hs_prof_snapshot(timing_t *out) {
    memset(out, 0, sizeof *out);
    out->cpu_hz = (uint32_t)tiku_cpu_stm32n6_clock_get_hz();
    out->npu_hz = 0U;           /* TODO: read the NPU clock from RCC */
    memcpy(out->cyc, hs_prof_cyc, sizeof out->cyc);
    out->tim_npu = 0U;
    out->tim_hz = 0U;
    out->irq_npu = 0U;
    out->valid = hs_prof_valid;
    memset(hs_prof_cyc, 0, sizeof hs_prof_cyc);
    hs_prof_valid = 0U;
}

/*---------------------------------------------------------------------------*/
/* Hardware layer (TODO: all stubs)                                          */
/*---------------------------------------------------------------------------*/

/* USART1 is the ST-LINK VCP (also the boot console, at TIKU_BOARD_UART_BAUD).
 * Registers this needs and the regs header lacks: RTOR (0x14), CR1.RTOIE and
 * RXFNEIE, CR2.RTOEN, CR3.DMAR/DMAT/EIE, ISR.RTOF/FE/NE, ICR.RTOCF/FECF/NECF,
 * and STM32N6_IRQ_USART1 with a weak tiku_stm32n6_usart1_isr in
 * tiku_crt_early.c.
 *
 * DMA: three channels (RX, TX, CRC) besides ch0, which tiku_dma_arch owns.
 * HPDMA1 needs SECCFGR/CIDCFGR set up as tiku_dma_arch.c does (secure, CID 1).
 * A block moves at most 65535 bytes (BR1.BNDT is 16 bits), so the RX and CRC
 * transfers are linked lists of ceil(len / 65532) nodes, with the
 * transfer-complete interrupt on the last node only. */

/* 921600 8N1, no flow control, FIFO on; error interrupts on. */
static void hs_hw_uart_init(uint32_t baud) {
    (void)baud;     /* TODO */
}

/* Receiver timeout, in milliseconds: RTOR = ms * baud / 1000 bit times. */
static void hs_hw_uart_set_rto(uint32_t ms) {
    (void)ms;       /* TODO: RTOR = (uint32_t)((uint64_t)ms * HS_BAUD / 1000) */
}

/* IDLE reception: RE on, RXFNE interrupt into hs_ring, RTO interrupt on. */
static void hs_hw_rx_ring_start(void) {
    /* TODO: drain RDR, clear ORE/FE/NE/RTOF, RE = 1, RXFNEIE = 1, RTOIE = 1 */
}

/* Stop IDLE reception (RXFNE interrupt off).  RE and RTO stay on. */
static void hs_hw_rx_ring_stop(void) {
    /* TODO: RXFNEIE = 0 */
}

/* Arm the RX DMA: USART1 RDR -> dst, len bytes, then CR3.DMAR = 1.  RTO stays
 * on as the gap-between-bytes timeout.  Returns 0 or a negative code. */
static int hs_hw_rx_tensor_arm(void *dst, uint32_t len) {
    (void)dst;
    (void)len;
    return 0;       /* TODO */
}

/* Bytes the RX DMA has still to write (0 once it is complete). */
static uint32_t hs_hw_rx_tensor_remaining(void) {
    return 0U;      /* TODO: remaining BNDT of the current node + later nodes */
}

/* Abort the RX DMA (suspend, then reset the channel); CR3.DMAR = 0. */
static void hs_hw_rx_tensor_abort(void) {
    /* TODO */
}

/* RUN: receiver off (RE = 0, RTOIE = 0, DMAR = 0), so no UART interrupt
 * reaches the timed regions. */
static void hs_hw_rx_disable(void) {
    /* TODO */
}

/* Start the TX DMA: buf -> USART1 TDR, len bytes (len < 64 KB, one block). */
static int hs_hw_tx_start(const void *buf, uint32_t len) {
    (void)buf;
    (void)len;
    return 0;       /* TODO */
}

/* Reset the CRC peripheral (CRC-32, REV_IN byte, REV_OUT, INIT 0xFFFFFFFF)
 * and start the memory -> CRC_DR DMA over len bytes of src. */
static int hs_hw_crc_dma_start(const void *src, uint32_t len) {
    (void)src;
    (void)len;
    return 0;       /* TODO */
}

/* CRC_DR after the CRC DMA, before the final XOR. */
static uint32_t hs_hw_crc_read(void) {
    return 0U;      /* TODO */
}

/* ISR helpers: post an event, or record it for hs_on_rx_data to replay. */
__attribute__((unused))
static void hs_isr_post(tiku_event_t ev, uint32_t pend_bit) {
    if (!tiku_process_post(&harness_process, ev, NULL)) {
        hs_irq_pending |= pend_bit;
        tiku_process_poll(&harness_process);
    }
}

__attribute__((unused))
static void hs_isr_fault(uint32_t code) {
    hs_fault_code = code;
    (void)tiku_process_post(&harness_process, HS_EV_FAULT,
                            (tiku_event_data_t)(uintptr_t)code);
}

/* USART1 interrupt.  TODO: wire into the vector table. */
void hs_usart1_isr(void) {
    /* TODO, in this order:
     *  - FE / NE / ORE: clear, hs_isr_fault(HS_FAULT_USART_*)
     *  - RTOF: clear, hs_isr_post(HS_EV_RX_GAP, HS_PEND_RX_GAP)
     *  - RXFNE (IDLE only): while RXFNE, push RDR into hs_ring (count a drop
     *    when full), then tiku_process_poll(&harness_process) */
}

/* RX DMA transfer complete (last node) or error.  TODO: wire into the vector
 * table.  On completion: RTOIE = 0 and DMAR = 0 before posting, so a receiver
 * timeout cannot follow a complete tensor. */
void hs_dma_rx_isr(void) {
    /* TODO: DTEF/ULEF/USEF -> hs_isr_fault(HS_FAULT_DMA_RX);
     *       TCF -> hs_isr_post(HS_EV_TENSOR_DONE, HS_PEND_TENSOR_DONE) */
}

/* CRC DMA transfer complete or error. */
void hs_dma_crc_isr(void) {
    /* TODO: DTEF/ULEF/USEF -> hs_isr_fault(HS_FAULT_DMA_CRC);
     *       TCF -> hs_isr_post(HS_EV_CRC_DONE, HS_PEND_CRC_DONE) */
}

/* TX DMA transfer complete or error.  Post on USART TC rather than DMA TC if
 * the reply must have left the shift register (it need not: the next TX DMA
 * only queues behind it). */
void hs_dma_tx_isr(void) {
    /* TODO: DTEF -> hs_isr_fault(HS_FAULT_DMA_TX);
     *       TCF -> hs_isr_post(HS_EV_TX_DONE, HS_PEND_TX_DONE) */
}

/*---------------------------------------------------------------------------*/
/* Transmit                                                                  */
/*---------------------------------------------------------------------------*/

/* Write the 20-byte header in front of the payload already at buf + 20. */
static uint32_t hs_frame(uint8_t *buf, uint8_t type, uint16_t seq,
                         uint16_t flags, uint32_t payload_len) {
    pkt_hdr_t h;

    h.magic = PROTO_MAGIC;
    h.version = PROTO_VERSION;
    h.type = type;
    h.seq = seq;
    h.flags = flags;
    h.payload_len = payload_len;
    h.payload_crc = payload_len ? hs_crc32(buf + HS_HDR_SIZE, payload_len) : 0U;
    h.header_crc = hs_crc32(&h, offsetof(pkt_hdr_t, header_crc));
    memcpy(buf, &h, sizeof h);
    return HS_HDR_SIZE + payload_len;
}

static void hs_tx_kick(uint32_t len) {
    tiku_stm32n6_dcache_clean(hs_tx_buf, len);
    hs.tx_busy = 1U;
    if (hs_hw_tx_start(hs_tx_buf, len) != 0) {
        hs.tx_busy = 0U;
        ++hs.tx_drops;
    }
}

/* Send a control reply (HELLO, ACK, READY, ERROR, LOG).  If a packet is in
 * flight, the reply waits in the one pending slot; a second one is dropped. */
static void hs_send(uint8_t type, uint16_t seq, uint16_t flags,
                    const void *payload, uint32_t len) {
    uint8_t *buf;

    if (len > HS_SMALL_MAX) {
        ++hs.tx_drops;
        return;
    }
    if (!hs.tx_busy) {
        buf = hs_tx_buf;
    } else if (hs.pend_len == 0U) {
        buf = hs_tx_pend;
    } else {
        ++hs.tx_drops;
        return;
    }
    if (len > 0U) {
        memcpy(buf + HS_HDR_SIZE, payload, len);
    }
    len = hs_frame(buf, type, seq, flags, len);
    if (buf == hs_tx_buf) {
        hs_tx_kick(len);
    } else {
        hs.pend_len = len;
    }
}

static void hs_send_error(uint16_t seq, uint16_t code, uint32_t detail) {
    error_t e;

    e.code = code;
    e.state = hs.state;
    e.reserved = 0U;
    e.detail = detail;
    hs_send(MSG_ERROR, seq, 0U, &e, sizeof e);
}

static void hs_send_ack(uint16_t seq, uint8_t acked_type) {
    ack_t a;

    a.acked_type = acked_type;
    a.reserved = 0U;
    a.status = 0U;
    hs_send(MSG_ACK, seq, 0U, &a, sizeof a);
}

/* LOG: never in RUN, so logging never falls inside a timed region. */
static void hs_log(uint8_t level, const char *text) {
    struct {
        log_hdr_t h;
        char      text[MAX_LOG_TEXT];
    } m;
    size_t n = strlen(text);

    if (hs.state == ST_RUN) {
        return;
    }
    if (n > MAX_LOG_TEXT) {
        n = MAX_LOG_TEXT;
    }
    memset(&m.h, 0, sizeof m.h);
    m.h.level = level;
    memcpy(m.text, text, n);
    hs_send(MSG_LOG, hs.seq, 0U, &m, (uint32_t)(sizeof m.h + n));
}

/*---------------------------------------------------------------------------*/
/* State changes                                                             */
/*---------------------------------------------------------------------------*/

static void hs_parser_reset(void) {
    hs.ps = PS_SYNC0;
    hs.hdr_n = 0U;
    hs.pl_n = 0U;
}

/* Back to IDLE: parser reset, ring reception on. */
static void hs_enter_idle(void) {
    hs.state = ST_IDLE;
    hs_parser_reset();
    hs_ring_tail = hs_ring_head;        /* drop anything left in the ring */
    hs_hw_rx_ring_start();
}

/* IDLE -> RX_TENSOR: arm the DMA first, then send READY. */
static void hs_start_tensor_rx(uint16_t seq) {
    ready_t r;

    hs_hw_rx_ring_stop();
    hs_ring_tail = hs_ring_head;
    if (hs_hw_rx_tensor_arm(hs_in_buf, hs.img.tensor_len) != 0) {
        hs_send_error(seq, ERR_INTERNAL, HS_FAULT_DMA_RX);
        hs_enter_idle();
        return;
    }
    hs.state = ST_RX_TENSOR;
    r.image_id = hs.img.image_id;
    r.tensor_len = hs.img.tensor_len;
    hs_send(MSG_READY, seq, 0U, &r, sizeof r);
}

/*---------------------------------------------------------------------------*/
/* Request handlers (IDLE)                                                   */
/*---------------------------------------------------------------------------*/

static void hs_handle_config(uint16_t seq) {
    config_t c;

    memcpy(&c, hs.pl, sizeof c);
    /* Written so that NaN fails every test. */
    if (!(c.score_floor_eval >= 0.0f && c.score_floor_eval <= 1.0f) ||
        !(c.score_floor_deploy >= 0.0f && c.score_floor_deploy <= 1.0f) ||
        !(c.score_floor_eval <= c.score_floor_deploy) ||
        !(c.nms_iou > 0.0f && c.nms_iou <= 1.0f) ||
        c.max_det > HS_MAX_DET) {
        hs_send_error(seq, ERR_BAD_CONFIG, 0U);
        return;
    }
    if (c.rx_timeout_ms == 0U) {
        c.rx_timeout_ms = HS_DEFAULT_RX_TIMEOUT_MS;
    }
    hs.cfg = c;
    hs_hw_uart_set_rto(c.rx_timeout_ms);
    hs_send_ack(seq, MSG_CONFIG);
}

static void hs_handle_image_hdr(uint16_t seq) {
    img_hdr_t ih;
    uint32_t w = hs.hello.in_width;
    uint32_t h = hs.hello.in_height;

    memcpy(&ih, hs.pl, sizeof ih);
    if (!hs.model_ok || ih.format != FMT_INT8_RGB888) {
        hs_send_error(seq, ERR_BAD_FORMAT, 0U);
        return;
    }
    if (ih.channels != 3U || ih.width != w || ih.height != h ||
        ih.tensor_len != w * h * 3U || ih.tensor_len != hs_in_bytes) {
        hs_send_error(seq, ERR_BAD_SHAPE, 0U);
        return;
    }
    if (hs.npu_dead) {
        hs_send_error(seq, ERR_NPU_FAIL, HS_FAULT_NPU_DEAD);
        return;
    }
    hs.img = ih;
    hs.seq = seq;
    hs_start_tensor_rx(seq);
}

/* Fixed payload size of each host request, or -1 for an unknown type. */
static int32_t hs_request_len(uint8_t type) {
    switch (type) {
    case MSG_HELLO_REQ: return 0;
    case MSG_CONFIG:    return (int32_t)sizeof(config_t);
    case MSG_IMAGE_HDR: return (int32_t)sizeof(img_hdr_t);
    default:            return -1;
    }
}

/* Header complete: the checks of section 7.2, step 3 and 4.  Returns 1 if the
 * payload should be received, 0 if the packet was rejected. */
static int hs_check_header(void) {
    pkt_hdr_t *h = &hs.hdr;
    int32_t want;

    memcpy(h, hs.hdr_raw, sizeof *h);
    if (hs_crc32(hs.hdr_raw, offsetof(pkt_hdr_t, header_crc)) != h->header_crc) {
        hs_send_error(SEQ_UNSOLICITED, ERR_HDR_CRC, 0U);
        hs_parser_reset();
        return 0;
    }
    /* The header is trusted from here: skip the payload of a rejected one. */
    if (h->version != PROTO_VERSION) {
        hs_send_error(h->seq, ERR_BAD_VERSION, h->version);
    } else if ((want = hs_request_len(h->type)) < 0) {
        hs_send_error(h->seq, ERR_BAD_TYPE, h->type);
    } else if (hs.state != ST_IDLE) {
        hs_send_error(h->seq, ERR_BAD_STATE, h->type);
    } else if (h->payload_len != (uint32_t)want ||
               h->payload_len > MAX_CTRL_PAYLOAD) {
        hs_send_error(h->seq, ERR_BAD_LEN, h->payload_len);
    } else {
        return 1;
    }
    if (h->payload_len > 0U && h->payload_len <= MAX_CTRL_PAYLOAD) {
        hs.ps = PS_SKIP;
        hs.pl_n = 0U;
    } else {
        hs_parser_reset();
    }
    return 0;
}

/* Header and payload received: check the payload CRC and dispatch. */
static void hs_dispatch_request(void) {
    const pkt_hdr_t *h = &hs.hdr;
    uint32_t crc = h->payload_len ? hs_crc32(hs.pl, h->payload_len) : 0U;

    hs_parser_reset();
    if (crc != h->payload_crc) {
        hs_send_error(h->seq, ERR_PAYLOAD_CRC, crc);
        return;
    }
    hs.seq = h->seq;
    switch (h->type) {
    case MSG_HELLO_REQ:
        hs_send(MSG_HELLO, h->seq, 0U, &hs.hello, sizeof(hs.hello));
        break;
    case MSG_CONFIG:
        hs_handle_config(h->seq);
        break;
    case MSG_IMAGE_HDR:
        hs_handle_image_hdr(h->seq);
        break;
    default:
        break;
    }
}

/* One received byte, IDLE only. */
static void hs_parse_byte(uint8_t b) {
    switch (hs.ps) {
    case PS_SYNC0:
        if (b == PROTO_MAGIC_B0) {
            hs.hdr_raw[0] = b;
            hs.ps = PS_SYNC1;
        }
        break;
    case PS_SYNC1:
        if (b == PROTO_MAGIC_B1) {
            hs.hdr_raw[1] = b;
            hs.hdr_n = 2U;
            hs.ps = PS_HDR;
        } else if (b != PROTO_MAGIC_B0) {
            hs.ps = PS_SYNC0;       /* 0x54 0x54 keeps waiting for 0x4B */
        }
        break;
    case PS_HDR:
        hs.hdr_raw[hs.hdr_n++] = b;
        if (hs.hdr_n == sizeof hs.hdr_raw && hs_check_header()) {
            if (hs.hdr.payload_len == 0U) {
                hs_dispatch_request();
            } else {
                hs.ps = PS_PAYLOAD;
                hs.pl_n = 0U;
            }
        }
        break;
    case PS_PAYLOAD:
        hs.pl[hs.pl_n++] = b;
        if (hs.pl_n == hs.hdr.payload_len) {
            hs_dispatch_request();
        }
        break;
    case PS_SKIP:
        if (++hs.pl_n == hs.hdr.payload_len) {
            hs_parser_reset();
        }
        break;
    }
}

/*---------------------------------------------------------------------------*/
/* Pipeline stages after the NPU                                             */
/*---------------------------------------------------------------------------*/

/* Features from the detections at or above the deploy floor.  TODO. */
static uint16_t hs_features(const edge_det_t *d, int n, float floor) {
    (void)d;
    (void)n;
    (void)floor;
    return 0U;
}

/* Discriminator over hs_feat.  TODO. */
static int hs_discriminator(float *score) {
    *score = 0.0f;
    return 0;
}

/* Build RESULT in hs_tx_buf; returns the packet length. */
static uint32_t hs_build_result(int n, uint16_t status, uint16_t n_feat,
                                uint16_t rflags, float disc) {
    uint8_t *p = hs_tx_buf + HS_HDR_SIZE;
    result_hdr_t rh;
    int i;

    memset(&rh, 0, sizeof rh);
    rh.image_id = hs.img.image_id;
    rh.status = status;
    rh.n_det = (uint16_t)n;
    rh.n_features = n_feat;
    rh.flags = rflags;
    rh.disc_score = disc;
    hs_prof_snapshot(&rh.timing);
    memcpy(p, &rh, sizeof rh);
    p += sizeof rh;

    for (i = 0; i < n; ++i) {
        det_t d;

        d.x1 = hs_dets[i].x1;
        d.y1 = hs_dets[i].y1;
        d.x2 = hs_dets[i].x2;
        d.y2 = hs_dets[i].y2;
        d.score = hs_dets[i].score;
        d.cls = hs_dets[i].cls;
        d.reserved = 0U;
        memcpy(p, &d, sizeof d);
        p += sizeof d;
    }
#if HS_N_FEATURES > 0
    memcpy(p, hs_feat, 4U * n_feat);
    p += 4U * n_feat;
#endif
    return hs_frame(hs_tx_buf, MSG_RESULT, hs.seq, 0U,
                    (uint32_t)(p - (hs_tx_buf + HS_HDR_SIZE)));
}

/*---------------------------------------------------------------------------*/
/* Boot                                                                      */
/*---------------------------------------------------------------------------*/

static uint8_t hs_hex_nibble(char c) {
    if (c >= '0' && c <= '9') return (uint8_t)(c - '0');
    if (c >= 'a' && c <= 'f') return (uint8_t)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (uint8_t)(c - 'A' + 10);
    return 0U;
}

/* Bind and load the model; check it takes one int8 NHWC HxWx3 tensor and
 * gives the one int8 [1,756,85] output the decoder reads. */
static int hs_model_setup(void) {
    const tiku_npu_tensor_t *t;
    int rc = tiku_npu_init();

    if (rc != TIKU_NPU_INIT_OK && rc != TIKU_NPU_INIT_ALREADY) {
        return -1;
    }
    if (tiku_npu_model_bind(&hs_model, HS_MODEL_PATH) != TIKU_NPU_OK ||
        tiku_npu_model_load(&hs_model) != TIKU_NPU_OK ||
        tiku_npu_model_io(&hs_model, &hs_io) != TIKU_NPU_OK) {
        return -2;
    }
    t = &hs_io.inputs[0];
    if (hs_io.input_count != 1U || t->type != TIKU_NPU_TENSOR_INT8 ||
        t->rank != 4U || t->shape[0] != 1U || t->shape[3] != 3U ||
        t->shape[1] > 0xFFFFU || t->shape[2] > 0xFFFFU) {
        return -3;
    }
    hs.hello.in_height = (uint16_t)t->shape[1];
    hs.hello.in_width = (uint16_t)t->shape[2];
    hs.hello.in_scale = t->scale;
    hs.hello.in_zero_point = t->zero_point;
    hs_in_bytes = t->shape[1] * t->shape[2] * 3U;

    t = &hs_io.outputs[0];
    if (hs_io.output_count != 1U || t->type != TIKU_NPU_TENSOR_INT8 ||
        t->rank != 3U || t->shape[1] != EDGE_PP_ROWS ||
        t->shape[2] != EDGE_PP_ROW || !(t->scale > 0.0f)) {
        return -4;
    }
    hs_out_bytes = t->shape[1] * t->shape[2];

    hs_in_buf = tiku_npu_model_io_buffer(&hs_model, 0, 0U);
    hs_out_buf = tiku_npu_model_io_buffer(&hs_model, 1, 0U);
    if (hs_in_buf == NULL || hs_out_buf == NULL) {
        return -5;
    }
    hs_pp_in.data = (const int8_t *)hs_out_buf;
    hs_pp_in.scale = t->scale;
    hs_pp_in.zero_point = t->zero_point;
    return 0;
}

static void hs_hello_init(void) {
    const char *sha = HS_GIT_SHA;
    unsigned i;

    /* in_* were filled by hs_model_setup. */
    if (strlen(sha) >= 40U) {
        for (i = 0U; i < 20U; ++i) {
            hs.hello.fw_git_sha[i] = (uint8_t)((hs_hex_nibble(sha[2U * i]) << 4) |
                                               hs_hex_nibble(sha[2U * i + 1U]));
        }
    }
    hs.hello.model_crc = (uint32_t)HS_MODEL_CRC;
    hs.hello.build_flags = BUILD_FLAG_PROFILING | BUILD_FLAG_HARNESS |
                           (HS_HAVE_DISC ? BUILD_FLAG_DISC : 0U);
    hs.hello.cpu_hz = (uint32_t)tiku_cpu_stm32n6_clock_get_hz();
    hs.hello.npu_hz = 0U;       /* TODO: read the NPU clock from RCC */
    hs.hello.in_channels = 3U;
    /* A model that failed the checks reports format 0: the host refuses it. */
    hs.hello.in_format = hs.model_ok ? FMT_INT8_RGB888 : 0U;
    hs.hello.max_det = HS_MAX_DET;
    hs.hello.prof_overhead = hs_prof_ovh;
    hs.hello.sz_pkt_hdr = sizeof(pkt_hdr_t);
    hs.hello.sz_img_hdr = sizeof(img_hdr_t);
    hs.hello.sz_result_hdr = sizeof(result_hdr_t);
    hs.hello.sz_det = sizeof(det_t);
    hs.hello.n_features = HS_N_FEATURES;
    hs.hello.n_regions = PROF_N_REGIONS;
}

/*---------------------------------------------------------------------------*/
/* Callbacks                                                                 */
/*---------------------------------------------------------------------------*/

/* TIKU_EVENT_INIT: bring up the UART, profiling and the model; send the boot
 * HELLO. */
static void hs_on_init(void) {
    int rc;

    memset(&hs, 0, sizeof hs);
    hs.cfg.score_floor_eval = HS_DEPLOY_SCORE_FLOOR;
    hs.cfg.score_floor_deploy = HS_DEPLOY_SCORE_FLOOR;
    hs.cfg.nms_iou = EDGE_PP_IOU_THR;
    hs.cfg.max_det = HS_MAX_DET;
    hs.cfg.flags = CFG_FLAG_PROFILE;
    hs.cfg.rx_timeout_ms = HS_DEFAULT_RX_TIMEOUT_MS;

    hs_prof_init();
    rc = hs_model_setup();
    hs.model_ok = (rc == 0);
    if (hs.model_ok) {
        /* No dirty lines over the input buffer, ever (protocol 7.4). */
        tiku_stm32n6_dcache_clean_invalidate(hs_in_buf, hs_in_bytes);
    }
    hs_hello_init();

    hs_hw_uart_init(HS_BAUD);
    hs_hw_uart_set_rto(hs.cfg.rx_timeout_ms);
    hs_enter_idle();
    hs_send(MSG_HELLO, SEQ_UNSOLICITED, HDR_FLAG_BOOT,
            &hs.hello, sizeof hs.hello);
    if (!hs.model_ok) {
        hs_log(3U, "model setup failed");
    }
}

static void hs_on_rx_gap(void);
static void hs_on_tensor_done(void);
static void hs_on_crc_done(void);
static void hs_on_tx_done(void);

/* TIKU_EVENT_POLL: replay completions whose post failed, then feed the ring
 * to the parser (IDLE only). */
static void hs_on_rx_data(void) {
    uint32_t pend;

    tiku_atomic_enter();
    pend = hs_irq_pending;
    hs_irq_pending = 0U;
    tiku_atomic_exit();
    if (pend & HS_PEND_TX_DONE)     hs_on_tx_done();
    if (pend & HS_PEND_TENSOR_DONE) hs_on_tensor_done();
    if (pend & HS_PEND_CRC_DONE)    hs_on_crc_done();
    if (pend & HS_PEND_RX_GAP)      hs_on_rx_gap();

    while (hs.state == ST_IDLE && hs_ring_tail != hs_ring_head) {
        uint8_t b = hs_ring[hs_ring_tail];

        hs_ring_tail = (uint16_t)((hs_ring_tail + 1U) & (HS_RX_RING_SIZE - 1U));
        hs_parse_byte(b);
    }
}

/* HS_EV_RX_GAP: the line went quiet for rx_timeout_ms after a byte. */
static void hs_on_rx_gap(void) {
    uint32_t remaining;

    switch (hs.state) {
    case ST_IDLE:
        /* A header or payload stopped part-way: resynchronise, no error. */
        hs_parser_reset();
        break;
    case ST_RX_TENSOR:
        remaining = hs_hw_rx_tensor_remaining();
        if (remaining == 0U) {
            break;          /* complete: HS_EV_TENSOR_DONE is on its way */
        }
        hs_hw_rx_tensor_abort();
        hs_send_error(hs.seq, ERR_RX_TIMEOUT, hs.img.tensor_len - remaining);
        hs_enter_idle();
        break;
    default:
        break;              /* RUN: receiver is off; a late flag */
    }
}

/* HS_EV_TENSOR_DONE: the tensor is in SRAM.  Receiver off, CRC DMA on. */
static void hs_on_tensor_done(void) {
    if (hs.state != ST_RX_TENSOR) {
        return;             /* stale: the transfer was aborted */
    }
    hs_hw_rx_disable();
    if (hs_hw_crc_dma_start(hs_in_buf, hs.img.tensor_len) != 0) {
        hs_send_error(hs.seq, ERR_INTERNAL, HS_FAULT_CRC_START);
        hs_enter_idle();
    }
}

/* HS_EV_CRC_DONE: compare the CRC; start the NPU on a match. */
static void hs_on_crc_done(void) {
    const uint32_t crc = hs_hw_crc_read() ^ 0xFFFFFFFFUL;
    int rc;

    if (hs.state != ST_RX_TENSOR) {
        return;
    }
    if (crc != hs.img.tensor_crc) {
        hs_send_error(hs.seq, ERR_TENSOR_CRC, crc);
        hs_enter_idle();
        return;
    }

    hs.state = ST_RUN;
    hs_prof_on = (hs.cfg.flags & CFG_FLAG_PROFILE) ? 1U : 0U;
    hs_prof_begin(HS_REGION_NPU);
    rc = tiku_npu_run(&hs_model, hs_run_in, hs_run_out);
    if (rc != TIKU_NPU_OK) {
        hs_send_error(hs.seq, ERR_NPU_FAIL, (uint32_t)rc);
        hs_enter_idle();
        return;
    }
    tiku_timer_set_event(&hs_npu_timer, HS_NPU_TIMEOUT_TICKS);
}

/* TIKU_EVENT_NPU_DONE: decode, NMS, features, discriminator; send RESULT. */
static void hs_on_npu_done(tiku_event_t ev, tiku_event_data_t data) {
    int model_err;
    int n;
    uint16_t status = 0U;
    uint16_t n_feat = 0U;
    uint16_t rflags = 0U;
    float disc = 0.0f;
    uint32_t len;

    if (hs.state != ST_RUN || tiku_event_npu_model(ev, data) != &hs_model) {
        return;
    }
    tiku_timer_stop(&hs_npu_timer);
    /* TODO: the output invalidate belongs in the driver, inside REGION_NPU. */
    tiku_stm32n6_dcache_invalidate(hs_out_buf, hs_out_bytes);
    hs_prof_end(HS_REGION_NPU);

    model_err = tiku_npu_model_last_error(&hs_model);
    if (model_err != TIKU_NPU_OK) {
        hs_send_error(hs.seq, ERR_NPU_FAIL, (uint32_t)model_err);
        hs_enter_idle();
        return;
    }

    /* Decode and NMS down to the eval floor; one extra slot detects
     * truncation. */
    hs_prof_begin(HS_REGION_NMS);
    n = edge_pp_run(&hs_pp_in, hs.cfg.score_floor_eval, hs.cfg.nms_iou,
                    hs_dets, (int)hs.cfg.max_det + 1);
    hs_prof_end(HS_REGION_NMS);
    if (n > (int)hs.cfg.max_det) {
        n = (int)hs.cfg.max_det;
        status |= RES_STATUS_TRUNC;
    }

    if (hs.cfg.flags & (CFG_FLAG_FEATURES | CFG_FLAG_DISC)) {
        hs_prof_begin(HS_REGION_FEAT);
        n_feat = hs_features(hs_dets, n, hs.cfg.score_floor_deploy);
        hs_prof_end(HS_REGION_FEAT);
    }
    if ((hs.cfg.flags & CFG_FLAG_DISC) && HS_HAVE_DISC) {
        hs_prof_begin(HS_REGION_DISC);
        if (hs_discriminator(&disc) == 0) {
            rflags |= RES_FLAG_DISC_VALID;
        }
        hs_prof_end(HS_REGION_DISC);
    }
    if (!(hs.cfg.flags & CFG_FLAG_FEATURES)) {
        n_feat = 0U;
    }
    hs_prof_on = 0U;

    if (hs.tx_busy) {
        hs_send_error(hs.seq, ERR_INTERNAL, HS_FAULT_TX_BUSY);
        hs_enter_idle();
        return;
    }
    /* Receiver on before the RESULT leaves, so no request can be missed. */
    hs_enter_idle();
    len = hs_build_result(n, status, n_feat, rflags, disc);
    hs_tx_kick(len);
}

/* HS_EV_TX_DONE: free the TX buffer; send the pending reply, if any. */
static void hs_on_tx_done(void) {
    hs.tx_busy = 0U;
    if (hs.pend_len > 0U) {
        uint32_t len = hs.pend_len;

        memcpy(hs_tx_buf, hs_tx_pend, len);
        hs.pend_len = 0U;
        hs_tx_kick(len);
    }
}

/* HS_EV_FAULT: USART line errors or a DMA transfer error. */
static void hs_on_fault(uint32_t code) {
    switch (hs.state) {
    case ST_IDLE:
        if (code == HS_FAULT_DMA_TX) {
            hs.tx_busy = 0U;
            ++hs.tx_drops;
        }
        hs_parser_reset();      /* the magic-number search recovers */
        break;
    case ST_RX_TENSOR:
        hs_hw_rx_tensor_abort();
        hs_send_error(hs.seq, ERR_INTERNAL, code);
        hs_enter_idle();
        break;
    default:
        /* RUN: only a TX error can happen (receiver off, CRC DMA done). */
        if (code == HS_FAULT_DMA_TX) {
            hs.tx_busy = 0U;
            ++hs.tx_drops;
        }
        break;
    }
}

/* TIKU_EVENT_TIMER: the NPU did not finish.  It cannot be recovered in place:
 * report, refuse later images, and let the host reset the board (9.4). */
static void hs_on_timer(tiku_event_data_t data) {
    if (data != (tiku_event_data_t)&hs_npu_timer || hs.state != ST_RUN) {
        return;
    }
    hs.npu_dead = 1U;
    hs_prof_on = 0U;
    hs_send_error(hs.seq, ERR_INTERNAL, HS_FAULT_NPU_TIMEOUT);
    hs_enter_idle();
}

/* TIKU_EVENT_EXIT */
static void hs_on_exit(void) {
    tiku_timer_stop(&hs_npu_timer);
    hs_hw_rx_tensor_abort();
    hs_hw_rx_disable();
    if (hs.model_ok) {
        (void)tiku_npu_model_unload(&hs_model);
    }
}

/*---------------------------------------------------------------------------*/
/* Process                                                                   */
/*---------------------------------------------------------------------------*/

TIKU_PROCESS_THREAD(harness_process, ev, data) {
    TIKU_PROCESS_BEGIN();

    hs_on_init();
    for (;;) {
        TIKU_PROCESS_WAIT_EVENT();
        if (ev == TIKU_EVENT_POLL) {
            hs_on_rx_data();
        } else if (ev == HS_EV_RX_GAP) {
            hs_on_rx_gap();
        } else if (ev == HS_EV_TENSOR_DONE) {
            hs_on_tensor_done();
        } else if (ev == HS_EV_CRC_DONE) {
            hs_on_crc_done();
        } else if (ev == TIKU_EVENT_NPU_DONE) {
            hs_on_npu_done(ev, data);
        } else if (ev == HS_EV_TX_DONE) {
            hs_on_tx_done();
        } else if (ev == HS_EV_FAULT) {
            hs_on_fault((uint32_t)(uintptr_t)data);
        } else if (ev == TIKU_EVENT_TIMER) {
            hs_on_timer(data);
        } else if (ev == TIKU_EVENT_EXIT) {
            hs_on_exit();
            break;
        }
    }

    TIKU_PROCESS_END();
}

TIKU_AUTOSTART_PROCESSES(&harness_process);

#endif /* TIKU_APP_STM32N6570_DK_HARNESS */
