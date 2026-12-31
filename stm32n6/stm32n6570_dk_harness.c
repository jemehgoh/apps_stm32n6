/* STM32N6570-DK serial harness: the edge pipeline fed by a host over the
 * ST-LINK virtual COM port, as specified in harness_protocol.md (protocol
 * version 2).  The host sends one int8 planar RGB tensor at a time, in the
 * model's own input layout; the board runs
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
 * For an IMAGE_HDR tensor the CPU never reads or writes the NPU input buffer
 * (protocol section 7.4): the RX DMA writes it, a second DMA feeds it to the
 * CRC peripheral, and the NPU reads it.  Its D-cache lines are cleaned and
 * invalidated at boot, and again after the CPU writes it from a FRAME_HDR
 * frame (offload build), so they are never dirty when a DMA or the NPU uses
 * the buffer.
 *
 * STATUS: the protocol layer (framing, validation, the state machine, the
 * replies) is complete.  The hardware layer is in harness_hw.c: UART set-up
 * and the TX DMA work; reception, the tensor RX DMA and the CRC DMA are stubs
 * marked TODO there.
 *
 * Timing comes from the kernel profiler (kernel/timers/tiku_prof.h, built
 * with TIKU_PROF_ENABLE=1, which the harness build sets).  The NPU driver
 * times REGION_NPU itself; the harness times the other regions and maps one
 * snapshot per image onto timing_t (harness_timing.h).  irq_npu counts every
 * exception in REGION_NPU except the kernel tick and the NPU's own interrupt,
 * so the harness must start no threads: a thread switch would count.
 *
 * Build: make BOARD=stm32n6570_dk TIKU_STM32N6_DK_HARNESS_ENABLE=1
 *        TIKU_SHELL_ENABLE=0
 * Add TIKU_STM32N6_DK_HARNESS_OFFLOAD=1 for the offload variant
 * (harness_offload.c, harness_offload_plan.md): it accepts FRAME_HDR, RESULT
 * carries the laptop's detections and an offload_t, and HELLO has
 * BUILD_FLAG_OFFLOAD.
 * USART1 is also the TikuOS console: nothing may print on it once the harness
 * runs, and the shell must not read it. */
#include "tiku.h"

#if defined(TIKU_APP_STM32N6570_DK_HARNESS)

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include <interfaces/led/tiku_led.h>
#include <interfaces/npu/tiku_npu.h>
#include <kernel/timers/tiku_cycles.h>
#include <kernel/timers/tiku_prof.h>

#include <arch/stm32n6/tiku_cache_arch.h>
#include <arch/stm32n6/tiku_cpu_common.h>
#include <arch/stm32n6/tiku_cpu_freq_boot_arch.h>
#include <arch/stm32n6/tiku_fault_arch.h>
#include <arch/stm32n6/tiku_mem_arch.h>
#include <arch/stm32n6/tiku_npu_arch.h>
#include <arch/stm32n6/tiku_stm32n6_regs.h>
#include <arch/stm32n6/tiku_trng_arch.h>

#include "edge_disc.h"
#include "edge_postprocess.h"
#include "harness_hw.h"
#include "harness_proto.h"
#include "harness_timing.h"

/* Offload variant (harness_offload_plan.md): -DHS_OFFLOAD=1, set by apps.mk
 * for TIKU_STM32N6_DK_HARNESS_OFFLOAD=1. */
#ifndef HS_OFFLOAD
#define HS_OFFLOAD              0
#endif
#if HS_OFFLOAD
#include "harness_offload.h"
#endif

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

/* Discriminator feature vector: 0 until the feature code exists
 * (hs_features).  HS_HAVE_DISC: the random discriminator (hs_discriminator,
 * harness_offload_plan.md section 3), set by the offload build. */
#ifndef HS_N_FEATURES
#define HS_N_FEATURES           0U
#endif
#ifndef HS_HAVE_DISC
#define HS_HAVE_DISC            0
#endif

/* Show the previous fault on the DK's LEDs for a few seconds after boot
 * (hs_boot_diag).  Only on a boot that follows a fault or a watchdog reset. */
#ifndef HS_FAULT_LED
#define HS_FAULT_LED            1
#endif

/* Debug builds: -DHS_DEBUG_STATS=1 adds a counters LOG after every HELLO
 * reply; -DHS_FAULT_INJECT=1 (harness_hw.h) lets IMAGE_HDR.reserved inject
 * one fault.  Production builds have neither. */
#ifndef HS_DEBUG_STATS
#define HS_DEBUG_STATS          0
#endif

/* Debug build (-DHS_CRC_SELFTEST=1): after the boot HELLO, run the tensor CRC
 * DMA over patterns in the input buffer and send a LOG with the result. */
#ifndef HS_CRC_SELFTEST
#define HS_CRC_SELFTEST         0
#endif

/* Deployed (live) configuration, the CONFIG defaults at boot (section 5.3). */
#ifndef HS_DEPLOY_SCORE_FLOOR
#define HS_DEPLOY_SCORE_FLOOR   0.50f
#endif
/* Detections kept by the timed (deployed) post-processing stage: the live edge
 * app's cap, EDGE_MAX_DETS = the default EDGE_PP_MAX_OUT of 16.  A literal, not
 * EDGE_PP_MAX_OUT: a max_det 100 build raises that to 101, and the timed stage
 * must still cost what the deployed system costs. */
#ifndef HS_DEPLOY_MAX_OUT
#define HS_DEPLOY_MAX_OUT       16
#endif
_Static_assert(HS_DEPLOY_MAX_OUT >= 1, "the deployed stage keeps at least one box");
#define HS_DEFAULT_RX_TIMEOUT_MS 100U

/* Discriminator CONFIG defaults at boot (protocol v4, section 5.3). */
#define HS_DEFAULT_DISC_MIN     0.0f
#define HS_DEFAULT_DISC_MAX     1.0f
#define HS_DEFAULT_DISC_THR     0.5f
#define HS_DEFAULT_DISC_SEED    1UL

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

#define HS_HDR_SIZE             ((uint32_t)sizeof(pkt_hdr_t))
#if HS_OFFLOAD
#define HS_OFFLOAD_BYTES        ((uint32_t)sizeof(det_t) * OFF_MAX_EDGE_DET + \
                                 (uint32_t)sizeof(offload_t))
#else
#define HS_OFFLOAD_BYTES        0U
#endif
#define HS_RESULT_MAX           ((uint32_t)sizeof(result_hdr_t) + \
                                 (uint32_t)sizeof(det_t) * HS_MAX_DET + \
                                 4U * HS_N_FEATURES + HS_OFFLOAD_BYTES)
#define HS_SMALL_MAX            ((uint32_t)sizeof(log_hdr_t) + MAX_LOG_TEXT)
#define HS_TX_MAX               (HS_HDR_SIZE + \
                                 (HS_RESULT_MAX > HS_SMALL_MAX ? \
                                  HS_RESULT_MAX : HS_SMALL_MAX))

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
    img_hdr_t img;              /* the tensor being received or run; for a
                                   frame: its id, length and CRC only */
    uint8_t   is_frame;         /* img came by FRAME_HDR */
    hello_t   hello;            /* built at boot, sent as is */
    uint8_t   model_ok;         /* model input matches the protocol */
    uint8_t   dma_ok;           /* pool, lists and CRC channel are ready */
    uint8_t   inject;           /* HS_INJ_* of the image in progress */
    uint32_t  dma_fault;        /* HS_FAULT_POOL_* when they are not */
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

    /* diagnostics, readable with a debugger (ring drops: hs_hw_rx_drops()) */
    uint32_t  tx_drops;
    uint32_t  post_fails;
} hs;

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
static edge_pp_input_t     hs_pp_in;
static const void         *hs_run_in[TIKU_NPU_MODEL_MAX_IO];
static void               *hs_run_out[TIKU_NPU_MODEL_MAX_IO];
static struct tiku_timer   hs_npu_timer;

/* Pipeline results for the image in RUN: the deployed (timed) stage's
 * detections, and the eval stage's, which RESULT returns. */
static edge_det_t hs_deploy[HS_DEPLOY_MAX_OUT];
static edge_det_t hs_dets[HS_MAX_DET + 1];
#if HS_N_FEATURES > 0
static float hs_feat[HS_N_FEATURES];
#endif
#if HS_OFFLOAD
static offload_t hs_off;                        /* the image's offload record */
#endif
#if HS_HAVE_DISC
/* The discriminator: the CONFIG's disc_* fields, reseeded at boot and on
 * every accepted CONFIG (hs_disc_load). */
static edge_disc_t hs_disc;

static void hs_disc_load(const config_t *c) {
    hs_disc.min = c->disc_min;
    hs_disc.max = c->disc_max;
    hs_disc.thr = c->disc_thr;
    hs_disc.seed = c->disc_seed;
    edge_disc_reseed(&hs_disc);
}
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
/* Profiling (kernel tiku_prof; regions and mapping in harness_timing.h)     */
/*---------------------------------------------------------------------------*/

/* Start an image's measurements: drop anything a failed or aborted image
 * left, then record only if CONFIG asked for profiling (section 8.2). */
static void hs_prof_start(void) {
    tiku_prof_snapshot_t discard;

    tiku_prof_snapshot(&discard);
    tiku_prof_enable((hs.cfg.flags & CFG_FLAG_PROFILE) ? 1 : 0);
}

/* The Neural-ART clock (IC6), read from RCC now, not assumed: the clock tree
 * can change between boots (TIKU_STM32N6_NPU_CLK_800) and by `freq`. */
static uint32_t hs_npu_hz(void) {
    tiku_stm32n6_clock_t clk;

    tiku_cpu_stm32n6_clock_probe(&clk);
    return (uint32_t)clk.npu_hz;
}

/* Fill timing_t and clear the counters, once per image. */
static void hs_prof_snapshot(timing_t *out) {
    tiku_prof_snapshot_t s;

    tiku_prof_snapshot(&s);
    hs_timing_fill(out, &s, hs_npu_hz());
}

/*---------------------------------------------------------------------------*/
/* ISR helpers (declared in harness_hw.h)                                    */
/*---------------------------------------------------------------------------*/

/* Post an event, or record it for hs_on_rx_data to replay. */
void hs_isr_post(tiku_event_t ev, uint32_t pend_bit) {
    if (!tiku_process_post(&harness_process, ev, NULL)) {
        ++hs.post_fails;
        hs_irq_pending |= pend_bit;
        tiku_process_poll(&harness_process);
    }
}

void hs_isr_fault(uint32_t code) {
    hs_fault_code = code;
    if (!tiku_process_post(&harness_process, HS_EV_FAULT,
                           (tiku_event_data_t)(uintptr_t)code)) {
        ++hs.post_fails;
        hs_irq_pending |= HS_PEND_FAULT;        /* replayed with hs_fault_code */
        tiku_process_poll(&harness_process);
    }
}

void hs_isr_rx_ready(void) {
    tiku_process_poll(&harness_process);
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
/* One LOG waiting for a free TX slot. */
static struct {
    uint8_t  used;
    uint8_t  level;
    uint16_t len;
    char     text[MAX_LOG_TEXT];
} hs_log_stash;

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
    if (hs.tx_busy && hs.pend_len != 0U) {
        /* Both TX slots are taken: keep one LOG and send it when a slot
         * frees (hs_on_tx_done), instead of dropping it. */
        if (!hs_log_stash.used) {
            hs_log_stash.used = 1U;
            hs_log_stash.level = level;
            hs_log_stash.len = (uint16_t)n;
            memcpy(hs_log_stash.text, text, n);
        }
        return;
    }
    memset(&m.h, 0, sizeof m.h);
    m.h.level = level;
    memcpy(m.text, text, n);
    hs_send(MSG_LOG, hs.seq, 0U, &m, (uint32_t)(sizeof m.h + n));
}

/* Send the stashed LOG once the pending slot is free again. */
static void hs_log_flush_stash(void) {
    char text[MAX_LOG_TEXT + 1U];

    if (!hs_log_stash.used || (hs.tx_busy && hs.pend_len != 0U)) {
        return;
    }
    memcpy(text, hs_log_stash.text, hs_log_stash.len);
    text[hs_log_stash.len] = '\0';
    hs_log_stash.used = 0U;
    hs_log(hs_log_stash.level, text);
}

/*---------------------------------------------------------------------------*/
/* Debug counters (-DHS_DEBUG_STATS=1)                                       */
/*---------------------------------------------------------------------------*/

/* A fault in IDLE sends no reply, and one in RX_TENSOR is answered while the
 * host may still be at a wrong baud rate, so the host cannot always see it.
 * With HS_DEBUG_STATS, every HELLO_REQ is answered by the HELLO and then a LOG
 * with these counters; there is no SWD read of a running image to fall back
 * on. */
#if HS_DEBUG_STATS
static struct {
    uint32_t ore, fe, ne, dma_rx, dma_crc, dma_tx, other;
    uint32_t deploy_diff;       /* RESULTs sent with RES_STATUS_DEPLOY_DIFFERS */
    uint32_t last_code;
    uint8_t  last_state;
} hs_stats;

static void hs_stats_fault(uint32_t code) {
    switch (code) {
    case HS_FAULT_USART_ORE: ++hs_stats.ore;     break;
    case HS_FAULT_USART_FE:  ++hs_stats.fe;      break;
    case HS_FAULT_USART_NE:  ++hs_stats.ne;      break;
    case HS_FAULT_DMA_RX:    ++hs_stats.dma_rx;  break;
    case HS_FAULT_DMA_CRC:   ++hs_stats.dma_crc; break;
    case HS_FAULT_DMA_TX:    ++hs_stats.dma_tx;  break;
    default:                 ++hs_stats.other;   break;
    }
    hs_stats.last_code = code;
    hs_stats.last_state = hs.state;
}

static void hs_stats_send(void) {
    char msg[MAX_LOG_TEXT];

    (void)snprintf(msg, sizeof msg,
        "stats: ore %lu fe %lu ne %lu dma_rx %lu dma_crc %lu dma_tx %lu "
        "other %lu last 0x%lx state %u ring_drops %lu tx_drops %lu "
        "post_fails %lu rto %lu deploy_diff %lu",
        (unsigned long)hs_stats.ore, (unsigned long)hs_stats.fe,
        (unsigned long)hs_stats.ne, (unsigned long)hs_stats.dma_rx,
        (unsigned long)hs_stats.dma_crc, (unsigned long)hs_stats.dma_tx,
        (unsigned long)hs_stats.other, (unsigned long)hs_stats.last_code,
        (unsigned)hs_stats.last_state, (unsigned long)hs_hw_rx_drops(),
        (unsigned long)hs.tx_drops, (unsigned long)hs.post_fails,
        (unsigned long)hs_hw_rto_count(),
        (unsigned long)hs_stats.deploy_diff);
    hs_log(1U, msg);
}
#endif /* HS_DEBUG_STATS */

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
    hs_hw_rx_flush();                   /* drop anything left in the ring */
    hs_hw_rx_ring_start();
}

/* Where the transfer in progress goes: the NPU input, or the offload frame. */
static void *hs_rx_buf(void) {
#if HS_OFFLOAD
    if (hs.is_frame) {
        return hs_off_frame_buf();
    }
#endif
    return hs_in_buf;
}

/* IDLE -> RX_TENSOR: arm the DMA first, then send READY. */
static void hs_start_tensor_rx(uint16_t seq) {
    ready_t r;

    hs_hw_rx_ring_stop();
    hs_hw_rx_flush();
#if HS_FAULT_INJECT
    if (hs.inject == HS_INJ_RX_USEF || hs.inject == HS_INJ_RX_LINK) {
        hs_hw_inject = hs.inject;
    }
#endif
    if (hs_hw_rx_tensor_arm(hs_rx_buf(), hs.img.tensor_len) != 0) {
        hs_send_error(seq, ERR_INTERNAL, HS_FAULT_DMA_RX);
        hs_enter_idle();
        return;
    }
    hs.state = ST_RX_TENSOR;
    r.image_id = hs.img.image_id;
    r.tensor_len = hs.img.tensor_len;
#if HS_FAULT_INJECT
    if (hs.inject == HS_INJ_TX_USEF) {
        hs_hw_inject = HS_INJ_TX_USEF;
    }
#endif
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
    /* v4 fields.  The discriminator range only matters when it runs; the
     * compression modes other than none are reserved. */
    if (((c.flags & CFG_FLAG_DISC) &&
         (!(c.disc_min < c.disc_max) ||
          !(c.disc_thr >= c.disc_min && c.disc_thr <= c.disc_max))) ||
        c.off_mode != OFF_MODE_NONE ||
        c.reserved[0] != 0U || c.reserved[1] != 0U || c.reserved[2] != 0U) {
        hs_send_error(seq, ERR_BAD_CONFIG, 1U);
        return;
    }
    if (c.rx_timeout_ms == 0U) {
        c.rx_timeout_ms = HS_DEFAULT_RX_TIMEOUT_MS;
    }
    hs.cfg = c;
#if HS_HAVE_DISC
    hs_disc_load(&hs.cfg);
#endif
    hs_hw_uart_set_rto(c.rx_timeout_ms);
    hs_send_ack(seq, MSG_CONFIG);
#if HS_FAULT_INJECT
    if (c.flags & HS_INJ_CFG_STALL) {
        /* The ACK is on its way by DMA; hold the CPU off long enough for the
         * host's next bytes to overrun the receiver FIFO. */
        tiku_atomic_enter();
        tiku_cpu_stm32n6_delay_ms(50U);
        tiku_atomic_exit();
    }
#endif
}

static void hs_handle_image_hdr(uint16_t seq) {
    img_hdr_t ih;
    uint32_t w = hs.hello.in_width;
    uint32_t h = hs.hello.in_height;

    memcpy(&ih, hs.pl, sizeof ih);
    if (!hs.model_ok || ih.format != FMT_INT8_RGB_PLANAR) {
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
    if (!hs.dma_ok) {
        hs_send_error(seq, ERR_INTERNAL, hs.dma_fault);
        return;
    }
    hs.img = ih;
    hs.is_frame = 0U;
    hs.seq = seq;
#if HS_FAULT_INJECT
    hs_hw_inject = HS_INJ_NONE;
    hs.inject = (uint8_t)ih.reserved;
#endif
#if HS_OFFLOAD
    hs_off_begin();
#endif
    hs_start_tensor_rx(seq);
}

#if HS_OFFLOAD
/* FRAME_HDR: the 640x640 RGB888 image goes to the offload buffer;
 * hs_on_crc_done() makes the NPU input from it. */
static void hs_handle_frame_hdr(uint16_t seq) {
    frame_hdr_t fh;

    memcpy(&fh, hs.pl, sizeof fh);
    if (!hs.model_ok) {
        hs_send_error(seq, ERR_BAD_FORMAT, 0U);
        return;
    }
    if (fh.frame_len != FRAME_LEN ||
        hs_off_set_rects(&fh, hs.hello.in_width) != 0) {
        hs_send_error(seq, ERR_BAD_SHAPE, 0U);
        return;
    }
    if (hs.npu_dead) {
        hs_send_error(seq, ERR_NPU_FAIL, HS_FAULT_NPU_DEAD);
        return;
    }
    if (!hs.dma_ok) {
        hs_send_error(seq, ERR_INTERNAL, hs.dma_fault);
        return;
    }
    memset(&hs.img, 0, sizeof hs.img);
    hs.img.image_id = fh.image_id;
    hs.img.tensor_len = fh.frame_len;
    hs.img.tensor_crc = fh.frame_crc;
    hs.is_frame = 1U;
    hs.seq = seq;
#if HS_FAULT_INJECT
    hs_hw_inject = HS_INJ_NONE;
    hs.inject = HS_INJ_NONE;
#endif
    hs_off_begin();
    hs_start_tensor_rx(seq);
}
#endif

/* Fixed payload size of each host request, or -1 for an unknown type. */
static int32_t hs_request_len(uint8_t type) {
    switch (type) {
    case MSG_HELLO_REQ: return 0;
    case MSG_CONFIG:    return (int32_t)sizeof(config_t);
    case MSG_IMAGE_HDR: return (int32_t)sizeof(img_hdr_t);
#if HS_OFFLOAD
    case MSG_FRAME_HDR: return (int32_t)sizeof(frame_hdr_t);
#endif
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
#if HS_DEBUG_STATS
        hs_stats_send();
#endif
        break;
    case MSG_CONFIG:
        hs_handle_config(h->seq);
        break;
    case MSG_IMAGE_HDR:
        hs_handle_image_hdr(h->seq);
        break;
#if HS_OFFLOAD
    case MSG_FRAME_HDR:
        hs_handle_frame_hdr(h->seq);
        break;
#endif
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

/* The random discriminator (harness_offload_plan.md section 3, edge_disc.h):
 * r uniform in [disc_min, disc_max), z = (r >= disc_thr).  u from xorshift32
 * seeded with disc_seed, or from the TRNG when the seed is 0.  Returns 0, or
 * -1 if the TRNG fails (no draw). */
static int hs_discriminator(float *r, uint8_t *z) {
#if HS_HAVE_DISC
    return edge_disc_draw(&hs_disc, r, z);
#else
    (void)r;
    (void)z;
    return -1;
#endif
}

/* Append n detections to a RESULT payload; returns its new end. */
static uint8_t *hs_put_dets(uint8_t *p, const edge_det_t *e, uint32_t n) {
    uint32_t i;

    for (i = 0U; i < n; ++i) {
        det_t d;

        d.x1 = e[i].x1;
        d.y1 = e[i].y1;
        d.x2 = e[i].x2;
        d.y2 = e[i].y2;
        d.score = e[i].score;
        d.cls = e[i].cls;
        d.reserved = 0U;
        memcpy(p, &d, sizeof d);
        p += sizeof d;
    }
    return p;
}

/* Build RESULT in hs_tx_buf; returns the packet length. */
static uint32_t hs_build_result(int n, uint16_t status, uint16_t n_feat,
                                uint16_t rflags, float disc) {
    uint8_t *p = hs_tx_buf + HS_HDR_SIZE;
    result_hdr_t rh;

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

    p = hs_put_dets(p, hs_dets, (uint32_t)n);
#if HS_N_FEATURES > 0
    memcpy(p, hs_feat, 4U * n_feat);
    p += 4U * n_feat;
#endif
#if HS_OFFLOAD
    if (rflags & RES_FLAG_OFFLOAD) {
        p = hs_put_dets(p, hs_off_edge_dets(), hs_off.n_edge);
        memcpy(p, &hs_off, sizeof hs_off);
        p += sizeof hs_off;
    }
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

/* Why model setup failed, sent as a LOG after the boot HELLO. */
static char hs_model_diag[MAX_LOG_TEXT];

static void hs_tensor_diag(const char *what, const tiku_npu_tensor_t *t,
                           uint32_t count) {
    (void)snprintf(hs_model_diag, sizeof hs_model_diag,
                   "model setup: %s rejected: count %lu type %u rank %u "
                   "shape %lu,%lu,%lu,%lu scale %ld/1e6",
                   what, (unsigned long)count, (unsigned)t->type,
                   (unsigned)t->rank, (unsigned long)t->shape[0],
                   (unsigned long)t->shape[1], (unsigned long)t->shape[2],
                   (unsigned long)t->shape[3],
                   (long)(t->scale * 1e6f));
}

static void hs_step_diag(const char *step, int rc) {
    (void)snprintf(hs_model_diag, sizeof hs_model_diag,
                   "model setup: %s returned %d", step, rc);
}

/* Bind and load the model; check it takes one int8 planar [1,3,H,W] tensor
 * (protocol section 6.1: the RX DMA writes it straight into the input buffer)
 * and gives the one int8 [1,rows,85] output the decoder reads (rows from the
 * input side, EDGE_PP_ROWS_FOR). */
static int hs_model_setup(void) {
    const tiku_npu_tensor_t *t;
    int rc = tiku_npu_init();

    if (rc != TIKU_NPU_INIT_OK && rc != TIKU_NPU_INIT_ALREADY) {
        hs_step_diag("tiku_npu_init", rc);
        return -1;
    }
    rc = tiku_npu_model_bind(&hs_model, HS_MODEL_PATH);
    if (rc != TIKU_NPU_OK) {
        hs_step_diag("tiku_npu_model_bind(" HS_MODEL_PATH ")", rc);
        return -2;
    }
    rc = tiku_npu_model_load(&hs_model);
    if (rc != TIKU_NPU_OK) {
        hs_step_diag("tiku_npu_model_load", rc);
        return -2;
    }
    rc = tiku_npu_model_io(&hs_model, &hs_io);
    if (rc != TIKU_NPU_OK) {
        hs_step_diag("tiku_npu_model_io", rc);
        return -2;
    }
    t = &hs_io.inputs[0];
    if (hs_io.input_count != 1U || t->type != TIKU_NPU_TENSOR_INT8 ||
        t->rank != 4U || t->shape[0] != 1U || t->shape[1] != 3U ||
        t->shape[2] != t->shape[3] || t->shape[3] > 0xFFFFU ||
        !EDGE_PP_SIZE_OK((int)t->shape[3])) {
        hs_tensor_diag("input", t, hs_io.input_count);
        return -3;
    }
    hs.hello.in_height = (uint16_t)t->shape[2];
    hs.hello.in_width = (uint16_t)t->shape[3];
    hs.hello.in_scale = t->scale;
    hs.hello.in_zero_point = t->zero_point;
    hs_in_bytes = 3U * t->shape[2] * t->shape[3];

    t = &hs_io.outputs[0];
    if (hs_io.output_count != 1U || t->type != TIKU_NPU_TENSOR_INT8 ||
        t->rank != 3U ||
        t->shape[1] != (uint32_t)EDGE_PP_ROWS_FOR((int)hs.hello.in_width) ||
        t->shape[2] != EDGE_PP_ROW || !(t->scale > 0.0f)) {
        hs_tensor_diag("output", t, hs_io.output_count);
        return -4;
    }
#ifndef HS_ALLOW_SMALL_CAND
    /* One candidate slot per output row, or the deployed list can differ from
     * the start of the eval list (see hs_deploy_matches).  tikuharness build
     * sets EDGE_PP_MAX_CAND from the model; HS_ALLOW_SMALL_CAND opts out, for
     * studies of a candidate cap. */
    if ((uint32_t)EDGE_PP_MAX_CAND < t->shape[1]) {
        (void)snprintf(hs_model_diag, sizeof hs_model_diag,
                       "model setup: candidate buffer %d < %lu output rows "
                       "(build with -DEDGE_PP_MAX_CAND=%lu)",
                       (int)EDGE_PP_MAX_CAND, (unsigned long)t->shape[1],
                       (unsigned long)t->shape[1]);
        return -4;
    }
#endif
    hs_in_buf = tiku_npu_model_io_buffer(&hs_model, 0, 0U);
    hs_out_buf = tiku_npu_model_io_buffer(&hs_model, 1, 0U);
    if (hs_in_buf == NULL || hs_out_buf == NULL) {
        (void)snprintf(hs_model_diag, sizeof hs_model_diag,
                       "model setup: io buffer in %p out %p",
                       hs_in_buf, hs_out_buf);
        return -5;
    }
    hs_pp_in.data = (const int8_t *)hs_out_buf;
    hs_pp_in.scale = t->scale;
    hs_pp_in.zero_point = t->zero_point;
    hs_pp_in.input_size = (int)hs.hello.in_width;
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
    hs.hello.build_flags = BUILD_FLAG_HARNESS |
                           (HS_HAVE_DISC ? BUILD_FLAG_DISC : 0U) |
                           (HS_OFFLOAD ? BUILD_FLAG_OFFLOAD : 0U);
#if (TIKU_PROF_ENABLE + 0)
    hs.hello.build_flags |= BUILD_FLAG_PROFILING;
    if (tiku_cycles_exc_available()) {
        hs.hello.build_flags |= BUILD_FLAG_IRQ_COUNTED;
    }
#endif
    hs.hello.cpu_hz = (uint32_t)tiku_cpu_stm32n6_clock_get_hz();
    hs.hello.npu_hz = hs_npu_hz();
    hs.hello.in_channels = 3U;
    /* A model that failed the checks reports format 0: the host refuses it. */
    hs.hello.in_format = hs.model_ok ? FMT_INT8_RGB_PLANAR : 0U;
    hs.hello.max_det = HS_MAX_DET;
    hs.hello.prof_overhead = tiku_prof_overhead();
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
/*---------------------------------------------------------------------------*/
/* Boot diagnostics: why the board last reset                                */
/*---------------------------------------------------------------------------*/

/* A reset is invisible once the image is gone, and the kernel's fault dump goes
 * out the console alias of USART1, which the harness makes secure: it never
 * reaches the host.  So every boot reports what the kernel knows: the reset
 * cause (tiku_common_reset_reason, which also clears the hardware flags), the
 * state of the durable-region restore, and the fault record the handler saved
 * to the NOR mirror before it reset the part.  The record stays in the mirror
 * until the durable region is next flushed, so a record can be older than the
 * last reset: read it together with the cause.
 *
 * The same facts drive the LEDs for a few seconds, for a board with no host
 * attached (HS_FAULT_LED=0 turns that off):
 *   LD1  blinks the fault kind (1 hard, 2 memmanage, 3 bus, 4 usage,
 *        5 secure); solid when a watchdog reset left no fault record
 *   LD2  on: the fault was taken inside an exception handler
 *   LD3  on: the reset was the watchdog
 * It runs only if a fault record exists and the reset was a software reset
 * (the fault handler's) or the watchdog, or if the watchdog reset the part
 * with no record, which is what an interrupt that never returns looks like. */

#define HS_RR_NONE      0x0000U     /* tiku_cpu_stm32n6_reset_reason values */
#define HS_RR_BOR       0x0002U
#define HS_RR_PIN       0x0004U
#define HS_RR_SW        0x0006U     /* SYSRESETREQ, CPU lockup, bad low power */
#define HS_RR_WDT       0x0016U

static const char *hs_reset_name(uint16_t rr) {
    switch (rr) {
    case HS_RR_NONE: return "power-on";
    case HS_RR_BOR:  return "brownout";
    case HS_RR_PIN:  return "nrst-pin";
    case HS_RR_SW:   return "software/lockup";
    case HS_RR_WDT:  return "watchdog";
    default:         return "unknown";
    }
}

#if HS_FAULT_LED
#define HS_LED_STEP_TICKS   (TIKU_CLOCK_SECOND / 5U)    /* 200 ms */
#define HS_LED_GAP_STEPS    8U
#ifndef HS_LED_CYCLES
#define HS_LED_CYCLES       6U
#endif

static struct tiku_timer hs_led_timer;
static struct {
    uint8_t blinks;     /* LD1 blinks per cycle; unused with solid */
    uint8_t solid;      /* LD1 on throughout */
    uint8_t ld2;
    uint8_t ld3;
    uint8_t step;
    uint8_t cycle;
} hs_led;

static void hs_led_all_off(void) {
    tiku_led_off(0U);
    tiku_led_off(1U);
    tiku_led_off(2U);
}

/* One 200 ms step of the pattern, from TIKU_EVENT_TIMER. */
static void hs_led_step(void) {
    const unsigned len = hs_led.solid ? 10U : 2U * hs_led.blinks + HS_LED_GAP_STEPS;
    const int on1 = hs_led.solid ||
                    (hs_led.step < 2U * hs_led.blinks && (hs_led.step & 1U) == 0U);

    if (hs_led.cycle >= HS_LED_CYCLES) {
        hs_led_all_off();
        return;
    }
    if (on1) { tiku_led_on(0U); } else { tiku_led_off(0U); }
    if (hs_led.ld2) { tiku_led_on(1U); }
    if (hs_led.ld3) { tiku_led_on(2U); }
    if (++hs_led.step >= len) {
        hs_led.step = 0U;
        ++hs_led.cycle;
    }
    tiku_timer_set_event(&hs_led_timer, HS_LED_STEP_TICKS);
}

static void hs_led_start(uint8_t blinks, uint8_t solid, uint8_t ld2, uint8_t ld3) {
    tiku_led_init_all();
    hs_led_all_off();
    hs_led.blinks = blinks;
    hs_led.solid = solid;
    hs_led.ld2 = ld2;
    hs_led.ld3 = ld3;
    hs_led.step = 0U;
    hs_led.cycle = 0U;
    hs_led_step();
}
#endif /* HS_FAULT_LED */

static void hs_boot_diag(void) {
    const tiku_stm32n6_fault_record_t *f = tiku_stm32n6_fault_last();
    const uint16_t rr = tiku_common_reset_reason();
    const int have = (f->magic == TIKU_STM32N6_FAULT_MAGIC);
    const int restore = tiku_mem_arch_nvm_restore_status();
    /* A fault ends in a software reset (or the watchdog); any other cause means
     * the record is older than this reset. */
    const int fresh = have && (rr == HS_RR_SW || rr == HS_RR_WDT);
    char msg[MAX_LOG_TEXT];

    if (have) {
        (void)snprintf(msg, sizeof msg,
            "boot: reset %s (0x%04x), nvm restore %d; %s fault record #%lu %s "
            "cfsr %08lx hfsr %08lx addr %08lx pc %08lx lr %08lx psr %08lx",
            hs_reset_name(rr), (unsigned)rr, restore,
            fresh ? "last" : "OLDER",
            (unsigned long)f->count, tiku_stm32n6_fault_kind_name(f->kind),
            (unsigned long)f->cfsr, (unsigned long)f->hfsr,
            (unsigned long)f->addr, (unsigned long)f->pc,
            (unsigned long)f->lr, (unsigned long)f->psr);
    } else {
        (void)snprintf(msg, sizeof msg,
            "boot: reset %s (0x%04x), nvm restore %d; no fault record",
            hs_reset_name(rr), (unsigned)rr, restore);
    }
    hs_log(fresh ? 2U : 1U, msg);

#if HS_FAULT_LED
#if defined(HS_FAULT_LED_TEST) && HS_FAULT_LED_TEST
    /* Pattern test: pretend a bus fault inside an exception handler. */
    (void)fresh;
    hs_led_start((uint8_t)HS_FAULT_LED_TEST, 0U, 1U, 0U);
#else
    if (fresh) {
        hs_led_start((uint8_t)(f->kind + 1U), 0U,
                     (uint8_t)((f->psr & 0x1FFUL) != 0UL), rr == HS_RR_WDT);
    } else if (!have && rr == HS_RR_WDT) {
        hs_led_start(0U, 1U, 0U, 1U);
    }
#endif
#endif
}

#if HS_CRC_SELFTEST
static void hs_st_start(void);
#endif

static void hs_on_init(void) {
    int rc;
    uint32_t fault;

    memset(&hs, 0, sizeof hs);
    hs.cfg.score_floor_eval = HS_DEPLOY_SCORE_FLOOR;
    hs.cfg.score_floor_deploy = HS_DEPLOY_SCORE_FLOOR;
    hs.cfg.nms_iou = EDGE_PP_IOU_THR;
    hs.cfg.max_det = HS_MAX_DET;
    hs.cfg.flags = CFG_FLAG_PROFILE;
    hs.cfg.rx_timeout_ms = HS_DEFAULT_RX_TIMEOUT_MS;
    hs.cfg.disc_min = HS_DEFAULT_DISC_MIN;
    hs.cfg.disc_max = HS_DEFAULT_DISC_MAX;
    hs.cfg.disc_thr = HS_DEFAULT_DISC_THR;
    hs.cfg.disc_seed = HS_DEFAULT_DISC_SEED;
    hs.cfg.off_mode = OFF_MODE_NONE;
#if HS_HAVE_DISC
    hs_disc_load(&hs.cfg);
    tiku_trng_arch_init();
#endif

    tiku_prof_init();
    rc = hs_model_setup();
    hs.model_ok = (rc == 0);
    if (hs.model_ok) {
        /* No dirty lines over the input buffer, ever (protocol 7.4). */
        tiku_stm32n6_dcache_clean_invalidate(hs_in_buf, hs_in_bytes);
    }
    hs_hello_init();
#if HS_OFFLOAD
    /* Ethernet, before the boot HELLO: autonegotiation takes seconds, which
     * the host allows for the boot HELLO but not for a HELLO reply. */
    hs_off_init(hs.hello.in_scale, hs.hello.in_zero_point);
#endif

    fault = hs_hw_uart_init(HS_BAUD);
    if (fault != 0U) {
        /* No link to the host: leave the code for a debugger (SWD read of
         * hs_fault_code) and stay silent.  The host resets the board. */
        hs_fault_code = fault;
        return;
    }
    if (hs.model_ok) {
        fault = hs_hw_dma_init(hs_in_bytes, HS_OFFLOAD ? FRAME_LEN : 0U);
        hs.dma_fault = fault;
        hs.dma_ok = (fault == 0U);
    }
    hs_hw_uart_set_rto(hs.cfg.rx_timeout_ms);
    hs_enter_idle();
    hs_send(MSG_HELLO, SEQ_UNSOLICITED, HDR_FLAG_BOOT,
            &hs.hello, sizeof hs.hello);
    hs_boot_diag();
    if (!hs.model_ok) {
        hs_log(3U, hs_model_diag);
    } else if (!hs.dma_ok) {
        (void)snprintf(hs_model_diag, sizeof hs_model_diag,
                       "dma setup failed: code 0x%04lx",
                       (unsigned long)hs.dma_fault);
        hs_log(3U, hs_model_diag);
    }
#if HS_OFFLOAD
    hs_log(hs_off_boot_text(hs_model_diag, sizeof hs_model_diag) ? 1U : 3U,
           hs_model_diag);
#endif
#if HS_CRC_SELFTEST
    hs_st_start();
#endif
}

static void hs_on_rx_gap(void);
static void hs_on_fault(uint32_t code);
static void hs_on_tensor_done(void);
static void hs_on_crc_done(void);
static void hs_on_tx_done(void);

/* Feed the ring to the parser (IDLE only). */
static void hs_drain_ring(void) {
    uint8_t b;

    while (hs.state == ST_IDLE && hs_hw_rx_getc(&b)) {
        hs_parse_byte(b);
    }
}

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
    if (pend & HS_PEND_FAULT)       hs_on_fault(hs_fault_code);

    hs_drain_ring();
}

/* HS_EV_RX_GAP: the line went quiet for rx_timeout_ms after a byte. */
static void hs_on_rx_gap(void) {
    uint32_t remaining;

    switch (hs.state) {
    case ST_IDLE:
        /* The gap event can overtake the POLL that carries the last bytes
         * before it: parse what is in the ring first, so a packet that ended
         * just before the gap is not thrown away.  Then drop what is left of
         * a header or payload that stopped part-way: resynchronise, no error.
         * (Bytes that arrive after the gap but before this runs are counted
         * with the old packet; its CRC rejects it and the magic search
         * recovers.) */
        hs_drain_ring();
        hs_parser_reset();
        break;
    case ST_RX_TENSOR:
        if (!hs_hw_rx_gap_fresh()) {
            break;          /* queued before this transfer was armed */
        }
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

/* HS_EV_TENSOR_DONE: the tensor is in SRAM, or the frame in PSRAM.  Receiver
 * off, CRC DMA on. */
static void hs_on_tensor_done(void) {
    if (hs.state != ST_RX_TENSOR || !hs_hw_rx_tensor_complete()) {
        return;             /* stale: the transfer was aborted */
    }
    hs_hw_rx_disable();
#if HS_FAULT_INJECT
    if (hs.inject == HS_INJ_CRC_USEF) {
        hs_hw_inject = HS_INJ_CRC_USEF;
    }
#endif
    if (hs_hw_crc_dma_start(hs_rx_buf(), hs.img.tensor_len) != 0) {
        hs_send_error(hs.seq, ERR_INTERNAL, HS_FAULT_CRC_START);
        hs_enter_idle();
    }
}

/*---------------------------------------------------------------------------*/
/* CRC DMA self-test (-DHS_CRC_SELFTEST=1)                                   */
/*---------------------------------------------------------------------------*/

#if HS_CRC_SELFTEST

/* Case lengths: the smallest transfer; exactly one block (no node); one block
 * plus a 4-byte node (the addresses must carry on between blocks); the whole
 * tensor through the production list; and the whole tensor with its last byte
 * changed, whose CRC must differ (the engine reads real memory). */
#define HS_ST_CASES     5U
#define HS_ST_FLIP_CASE 4U

static struct {
    uint8_t  active;
    uint8_t  idx;           /* case in progress */
    uint8_t  ran;           /* cases completed */
    uint32_t len;
    uint32_t expect;        /* CRC-32 of the unmodified pattern */
    uint8_t  last;          /* the pattern's byte at len - 1 */
} hs_st;

/* The pattern is the byte stream of an LCG, so the expected CRC can be
 * regenerated chunk by chunk without the CPU ever reading the buffer. */
static uint32_t hs_st_next(uint32_t *s) {
    *s = *s * 1664525UL + 1013904223UL;
    return *s >> 24;
}

static void hs_st_fill(void) {
    volatile uint8_t *p = (volatile uint8_t *)hs_in_buf;
    uint32_t s = 1U;
    uint32_t i;

    for (i = 0U; i < hs_in_bytes; ++i) {
        p[i] = (uint8_t)hs_st_next(&s);
    }
    tiku_stm32n6_dcache_clean_invalidate(hs_in_buf, hs_in_bytes);
}

/* CRC-32 of the first len pattern bytes; *last is the byte at len - 1. */
static uint32_t hs_st_expect(uint32_t len, uint8_t *last) {
    uint8_t chunk[64];
    uint32_t s = 1U;
    uint32_t crc = 0xFFFFFFFFUL;
    uint32_t done = 0U;

    while (done < len) {
        const uint32_t n = (len - done < sizeof chunk) ? len - done
                                                       : (uint32_t)sizeof chunk;
        uint32_t i;

        for (i = 0U; i < n; ++i) {
            chunk[i] = (uint8_t)hs_st_next(&s);
        }
        crc = hs_crc32_update(crc, chunk, n);
        *last = chunk[n - 1U];
        done += n;
    }
    return crc ^ 0xFFFFFFFFUL;
}

static uint32_t hs_st_case_len(unsigned idx) {
    static const uint32_t fixed[3] = { 4U, 65532U, 65536U };

    return (idx < 3U) ? fixed[idx] : hs_in_bytes;
}

static void hs_st_next_case(void);

static void hs_st_fail(const char *why, uint32_t hw) {
    (void)snprintf(hs_model_diag, sizeof hs_model_diag,
                   "crc selftest: FAIL case %u len %lu hw %08lx sw %08lx (%s)",
                   (unsigned)hs_st.idx, (unsigned long)hs_st.len,
                   (unsigned long)hw, (unsigned long)hs_st.expect, why);
    hs_st.active = 0U;
    hs_hw_crc_test_end();
    tiku_stm32n6_dcache_clean_invalidate(hs_in_buf, hs_in_bytes);
    hs_log(3U, hs_model_diag);
}

/* HS_EV_CRC_DONE while a case is running. */
static void hs_st_done(void) {
    const uint32_t hw = hs_hw_crc_read() ^ 0xFFFFFFFFUL;
    const int ok = (hs_st.idx == HS_ST_FLIP_CASE) ? (hw != hs_st.expect)
                                                  : (hw == hs_st.expect);

    if (!ok) {
        hs_st_fail(hs_st.idx == HS_ST_FLIP_CASE ? "flipped byte not seen"
                                                : "crc mismatch", hw);
        return;
    }
    hs_hw_crc_test_end();
    ++hs_st.ran;
    ++hs_st.idx;
    hs_st_next_case();
}

static void hs_st_next_case(void) {
    uint32_t len = 0U;
    int rc;

    while (hs_st.idx < HS_ST_CASES) {
        len = hs_st_case_len(hs_st.idx);
        if (len <= hs_in_bytes) {
            break;
        }
        ++hs_st.idx;                    /* a model too small for this case */
    }
    if (hs_st.idx >= HS_ST_CASES) {
        hs_st.active = 0U;
        tiku_stm32n6_dcache_clean_invalidate(hs_in_buf, hs_in_bytes);
        (void)snprintf(hs_model_diag, sizeof hs_model_diag,
                       "crc selftest: pass (%u cases, %u skipped)",
                       (unsigned)hs_st.ran,
                       (unsigned)(HS_ST_CASES - hs_st.ran));
        hs_log(1U, hs_model_diag);
        return;
    }
    hs_st.len = len;
    hs_st.expect = hs_st_expect(len, &hs_st.last);
    if (hs_st.idx == HS_ST_FLIP_CASE) {
        volatile uint8_t *p = (volatile uint8_t *)hs_in_buf;

        p[len - 1U] = (uint8_t)~hs_st.last;
        tiku_stm32n6_dcache_clean_invalidate((const void *)&p[len - 1U], 1U);
    }
    rc = (len == hs_in_bytes) ? hs_hw_crc_dma_start(hs_in_buf, len)
                              : hs_hw_crc_test_start(hs_in_buf, len);
    if (rc != 0) {
        hs_st_fail("start refused", 0U);
    }
}

static void hs_st_start(void) {
    if (!hs.model_ok || !hs.dma_ok) {
        (void)snprintf(hs_model_diag, sizeof hs_model_diag,
                       "crc selftest: skipped (model %d dma %d)",
                       (int)hs.model_ok, (int)hs.dma_ok);
        hs_log(3U, hs_model_diag);
        return;
    }
    memset(&hs_st, 0, sizeof hs_st);
    hs_st.active = 1U;
    hs_st_fill();
    hs_st_next_case();
}

#endif /* HS_CRC_SELFTEST */

/* HS_EV_CRC_DONE: compare the CRC; on a match, make the NPU input from a
 * frame, and start the NPU. */
static void hs_on_crc_done(void) {
    uint32_t crc;
    int rc;

#if HS_CRC_SELFTEST
    if (hs_st.active) {
        hs_st_done();
        return;
    }
#endif
    crc = hs_hw_crc_read() ^ 0xFFFFFFFFUL;

    if (hs.state != ST_RX_TENSOR) {
        return;
    }
    if (crc != hs.img.tensor_crc) {
        hs_send_error(hs.seq, ERR_TENSOR_CRC, crc);
        hs_enter_idle();
        return;
    }

    hs.state = ST_RUN;
    hs_prof_start();
#if HS_OFFLOAD
    if (hs.is_frame) {
        hs_off_make_input(hs_in_buf, hs_in_bytes);
    }
#endif
    /* The driver times REGION_NPU, its cache work included (section 8.2). */
    rc = tiku_npu_run(&hs_model, hs_run_in, hs_run_out);
    if (rc != TIKU_NPU_OK) {
        hs_send_error(hs.seq, ERR_NPU_FAIL, (uint32_t)rc);
        hs_enter_idle();
        return;
    }
    {
        tiku_clock_time_t wd = HS_NPU_TIMEOUT_TICKS;

#if HS_FAULT_INJECT
        if (hs.inject == HS_INJ_NPU_WDT) {
            wd = TIKU_CLOCK_SECOND / 50U;       /* about 20 ms; a run takes 59 */
            if (wd == 0U) {
                wd = 1U;
            }
        }
#endif
        tiku_timer_set_event(&hs_npu_timer, wd);
    }
}

/* True if the deployed stage's detections are the start of the eval stage's:
 * the eval detections at or above the deployed floor, at most
 * HS_DEPLOY_MAX_OUT of them, field by field (protocol section 5.7).  By
 * construction they are, except when equal scores order differently because
 * the eval stage filled its candidate buffer (edge_pp_run replaces the weakest
 * candidate, which reorders it).  Build with -DEDGE_PP_MAX_CAND=<output rows>
 * (tikuharness build does; hs_model_setup refuses a smaller buffer) and the
 * buffer never fills, so this cannot fail; with the default 128 it did on 29
 * of 200 COCO images at 192. */
static int hs_deploy_matches(const edge_det_t *dep, int n_dep,
                             const edge_det_t *ev, int n_ev, int ev_capped,
                             float floor) {
    int m = 0;
    int i;

    /* edge_pp_run keeps scores strictly above its floor. */
    while (m < n_ev && m < HS_DEPLOY_MAX_OUT && ev[m].score > floor) {
        ++m;
    }
    if (m == n_ev && ev_capped && n_dep > m) {
        /* The eval list was cut at max_det (below HS_DEPLOY_MAX_OUT): only
         * its m entries can be compared. */
        n_dep = m;
    }
    if (m != n_dep) {
        return 0;
    }
    for (i = 0; i < n_dep; ++i) {
        if (dep[i].x1 != ev[i].x1 || dep[i].y1 != ev[i].y1 ||
            dep[i].x2 != ev[i].x2 || dep[i].y2 != ev[i].y2 ||
            dep[i].score != ev[i].score || dep[i].cls != ev[i].cls) {
            return 0;
        }
    }
    return 1;
}

/* TIKU_EVENT_NPU_DONE: the timed deployed stage (decode and NMS at the deployed
 * floor, features, discriminator), then the untimed eval stage (decode and NMS
 * at the eval floor, the detections RESULT returns); send RESULT. */
static void hs_on_npu_done(tiku_event_t ev, tiku_event_data_t data) {
    int model_err;
    int n;
    int n_dep;
    uint16_t status = 0U;
    uint16_t n_feat = 0U;
    uint16_t rflags = 0U;
    float disc = 0.0f;
    int disc_failed = 0;                /* a draw was tried and failed */
    uint32_t len;

    if (hs.state != ST_RUN || tiku_event_npu_model(ev, data) != &hs_model) {
        return;
    }
    tiku_timer_stop(&hs_npu_timer);
    /* The driver invalidated the output and ended REGION_NPU. */

    model_err = tiku_npu_model_last_error(&hs_model);
    if (model_err != TIKU_NPU_OK) {
        hs_send_error(hs.seq, ERR_NPU_FAIL, (uint32_t)model_err);
        hs_enter_idle();
        return;
    }

    /* Deployed stage, timed: decode and NMS as the live app does them, at the
     * deployed floor, keeping at most HS_DEPLOY_MAX_OUT. */
    tiku_prof_begin(HS_REGION_NMS);
    n_dep = edge_pp_run(&hs_pp_in, hs.cfg.score_floor_deploy, hs.cfg.nms_iou,
                        hs_deploy, HS_DEPLOY_MAX_OUT);
    tiku_prof_end(HS_REGION_NMS);

    if (hs.cfg.flags & (CFG_FLAG_FEATURES | CFG_FLAG_DISC)) {
        tiku_prof_begin(HS_REGION_FEAT);
        n_feat = hs_features(hs_deploy, n_dep, hs.cfg.score_floor_deploy);
        tiku_prof_end(HS_REGION_FEAT);
    }
    if ((hs.cfg.flags & CFG_FLAG_DISC) && HS_HAVE_DISC) {
        tiku_prof_begin(HS_REGION_DISC);
        uint8_t z = 0U;

        if (hs_discriminator(&disc, &z) == 0) {
            rflags |= RES_FLAG_DISC_VALID | (z ? RES_FLAG_DISC_Z : 0U);
        } else {
            disc = 0.0f;
            disc_failed = 1;
        }
        tiku_prof_end(HS_REGION_DISC);
    }
    if (!(hs.cfg.flags & CFG_FLAG_FEATURES)) {
        n_feat = 0U;
    }
#if HS_OFFLOAD
    hs_off_run(&hs.cfg, hs.img.image_id, disc_failed,
               (rflags & RES_FLAG_DISC_Z) ? 1U : 0U, disc, &hs_off);
    rflags |= RES_FLAG_OFFLOAD;
#else
    (void)disc_failed;
#endif
    tiku_prof_enable(0);
#if HS_OFFLOAD
    /* Untimed: the laptop's detections and its CRC against the bytes sent. */
    if (hs_off_finish(&hs_off)) {
        rflags |= RES_FLAG_EDGE_FINAL;
    }
#endif

    /* Eval stage, untimed: decode and NMS down to the eval floor, the
     * detections RESULT returns; one extra slot detects truncation.  The NPU
     * output is still intact: the RX DMA is re-armed only by the next
     * request, after this RESULT. */
    n = edge_pp_run(&hs_pp_in, hs.cfg.score_floor_eval, hs.cfg.nms_iou,
                    hs_dets, (int)hs.cfg.max_det + 1);
    if (n > (int)hs.cfg.max_det) {
        n = (int)hs.cfg.max_det;
        status |= RES_STATUS_TRUNC;
    }
    if (!hs_deploy_matches(hs_deploy, n_dep, hs_dets, n,
                           n == (int)hs.cfg.max_det,
                           hs.cfg.score_floor_deploy)) {
        status |= RES_STATUS_DEPLOY_DIFFERS;
#if HS_DEBUG_STATS
        ++hs_stats.deploy_diff;
#endif
    }

    if (hs.tx_busy) {
        hs_send_error(hs.seq, ERR_INTERNAL, HS_FAULT_TX_BUSY);
        hs_enter_idle();
        return;
    }
    /* Receiver on before the RESULT leaves, so no request can be missed. */
    hs_enter_idle();
    len = hs_build_result(n, status, n_feat, rflags, disc);
    hs_tx_kick(len);
#if HS_OFFLOAD && HS_OFF_FRAME_STATS
    {
        char msg[MAX_LOG_TEXT];

        hs_off_frame_stats(msg, sizeof msg);
        hs_log(1U, msg);
    }
#endif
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
    hs_log_flush_stash();
}

/* HS_EV_FAULT: USART line errors or a DMA transfer error. */
static void hs_on_fault(uint32_t code) {
#if HS_DEBUG_STATS
    hs_stats_fault(code);
#endif
#if HS_CRC_SELFTEST
    if (hs_st.active && code == HS_FAULT_DMA_CRC) {
        hs_st_fail("DMA error", 0U);
        return;
    }
#endif
    if (code == HS_FAULT_DMA_TX) {
        /* The packet never left.  Free the TX slot and send what waits for
         * it; reception is unaffected, so the state stays as it is.  (Doing
         * this inside RX_TENSOR's abort path left tx_busy set for good, and
         * the ERROR queued behind it never went out.) */
        ++hs.tx_drops;
        hs_on_tx_done();
        return;
    }
    switch (hs.state) {
    case ST_IDLE:
        hs_parser_reset();      /* the magic-number search recovers */
        break;
    case ST_RX_TENSOR:
        hs_hw_rx_tensor_abort();
        hs_send_error(hs.seq, ERR_INTERNAL, code);
        hs_enter_idle();
        break;
    default:
        break;                  /* RUN: the receiver is off */
    }
}

/* TIKU_EVENT_TIMER: the NPU did not finish.  It cannot be recovered in place:
 * report, refuse later images, and let the host reset the board (9.4). */
static void hs_on_timer(tiku_event_data_t data) {
#if HS_FAULT_LED
    if (data == (tiku_event_data_t)&hs_led_timer) {
        hs_led_step();
        return;
    }
#endif
    if (data != (tiku_event_data_t)&hs_npu_timer || hs.state != ST_RUN) {
        return;
    }
    hs.npu_dead = 1U;
    tiku_prof_enable(0);
    hs_send_error(hs.seq, ERR_INTERNAL, HS_FAULT_NPU_TIMEOUT);
    hs_enter_idle();
}

/* TIKU_EVENT_EXIT */
static void hs_on_exit(void) {
    tiku_timer_stop(&hs_npu_timer);
#if HS_FAULT_LED
    tiku_timer_stop(&hs_led_timer);
    hs_led_all_off();
#endif
    hs_hw_rx_tensor_abort();
    hs_hw_rx_disable();
    hs_hw_uart_release();       /* USART1 back to the console */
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
