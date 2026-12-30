/* harness_offload.c: the offload variant of the serial harness; see
 * harness_offload.h and harness_offload_plan.md section 4.  The dataset frame
 * received from the host is resized into the model input and, when the
 * discriminator says so, sent uncompressed to the laptop over chunked UDP.
 * The Ethernet link, the send and the CRC check are edge_offload.c's, the
 * resize is edge_resize.c's; this file owns the frame and the timed
 * regions. */
#include "tiku.h"

#if defined(TIKU_APP_STM32N6570_DK_HARNESS) && defined(HS_OFFLOAD) && HS_OFFLOAD

#include <stdio.h>
#include <string.h>

#include <kernel/timers/tiku_prof.h>
#include <arch/stm32n6/tiku_cache_arch.h>
#include <arch/stm32n6/tiku_hspi_arch.h>

#include "edge_offload.h"
#include "edge_resize.h"
#include "harness_offload.h"
#include "harness_timing.h"

#if !(TIKU_BOARD_HSPI_TIER + 0)
#error "The offload variant needs TIKU_BOARD_HSPI_TIER=1 (boot-time PSRAM)"
#endif

_Static_assert(HS_OFF_FRAME_BYTES <= TIKU_HSPI_FRAME_BYTES,
               "the frame exceeds the PSRAM frame slot");
/* edge_offload.h's codes are the wire's (harness_proto.h). */
_Static_assert(EDGE_OFF_MODE_NONE == OFF_MODE_NONE, "OFF_MODE_NONE");
_Static_assert(EDGE_OFF_STATUS_NOT_IMPL == OFF_STATUS_NOT_IMPL &&
               EDGE_OFF_STATUS_NO_FRAME == OFF_STATUS_NO_FRAME &&
               EDGE_OFF_STATUS_NO_LINK == OFF_STATUS_NO_LINK &&
               EDGE_OFF_STATUS_NO_PEER == OFF_STATUS_NO_PEER &&
               EDGE_OFF_STATUS_BAD_REPLY == OFF_STATUS_BAD_REPLY &&
               EDGE_OFF_STATUS_TIMEOUT == OFF_STATUS_TIMEOUT &&
               EDGE_OFF_STATUS_NO_RESULT == OFF_STATUS_NO_RESULT &&
               EDGE_OFF_STATUS_BAD_RESULT == OFF_STATUS_BAD_RESULT,
               "EDGE_OFF_STATUS_* equal OFF_STATUS_*");
_Static_assert(EDGE_OFF_MAX_DET == OFF_MAX_EDGE_DET, "OFF_MAX_EDGE_DET");

/* The frame lives at the start of the PSRAM frame slot: an address, not a
 * static (the slot is outside the linker's view).  The window is write-back
 * cached and only the RX DMA writes the frame: invalidate before the DMA
 * writes it and before the CPU reads it. */
static uint8_t *const hs_off_frame =
    (uint8_t *)((uintptr_t)TIKU_HSPI_MMAP_BASE + TIKU_HSPI_FRAME_ADDR);

static struct {
    uint8_t     ready;          /* the buffer holds this image's frame */
    uint16_t    side;           /* model input side */
    edge_rect_t src;            /* image area in the frame */
    edge_rect_t dst;            /* image area in the model input */
    int8_t      q[256];         /* pixel value -> model input */
    uint32_t    frames;         /* frames received since boot */
#if HS_OFF_FRAME_STATS
    uint32_t    in_crc;         /* CRC-32 of the NPU input made from it */
#endif
} hs_off;

/* The laptop's detections for this image, in frame pixels.  In AXISRAM1 (not
 * zeroed at boot; hs_off_run() clears it): the image window has little room
 * left for the stack. */
static edge_off_dets_t hs_off_dets
    __attribute__((section(".axisram1"), aligned(64)));

/*---------------------------------------------------------------------------*/
/* Interface                                                                 */
/*---------------------------------------------------------------------------*/

void hs_off_init(float in_scale, int32_t in_zero_point) {
    memset(&hs_off, 0, sizeof hs_off);
    if (in_scale > 0.0f) {
        edge_resize_table(hs_off.q, in_scale, in_zero_point);
    }
    edge_off_init();
}

int hs_off_boot_text(char *buf, size_t n) {
    static const char *const speed[] = {"10", "100", "1000"};
    int eth_rc;
    uint8_t eth_speed;
    const uint8_t eth = edge_off_eth_state(&eth_rc, &eth_speed);

    if (eth == EDGE_OFF_ETH_UP) {
        (void)snprintf(buf, n, "offload: eth link %s Mbit/s",
                       speed[eth_speed <= 2U ? eth_speed : 0U]);
        return 1;
    }
    if (eth == EDGE_OFF_ETH_LINK_DOWN) {
        (void)snprintf(buf, n, "offload: eth link down (code %d); "
                       "retried at every image", eth_rc);
    } else {
        (void)snprintf(buf, n, "offload: eth setup failed: code %d", eth_rc);
    }
    return 0;
}

int hs_off_set_rects(const frame_hdr_t *fh, uint32_t side) {
    const edge_rect_t s = {fh->src_x, fh->src_y, fh->src_w, fh->src_h};
    const edge_rect_t d = {fh->dst_x, fh->dst_y, fh->dst_w, fh->dst_h};

    if (!edge_resize_ok(&s, FRAME_SIDE, &d, side)) {
        return -1;
    }
    hs_off.src = s;
    hs_off.dst = d;
    hs_off.side = (uint16_t)side;
    return 0;
}

void *hs_off_frame_buf(void) {
    return hs_off_frame;
}

void hs_off_begin(void) {
    /* Untimed IDLE work: the link, then the received frames. */
    edge_off_idle();

    hs_off.ready = 0U;
    /* Drop the lines of the previous frame. */
    tiku_stm32n6_dcache_invalidate(hs_off_frame, HS_OFF_FRAME_BYTES);
}

void hs_off_make_input(void *in, uint32_t len) {
    tiku_prof_begin(HS_REGION_CROP);
    /* Lines the CPU fetched speculatively while the DMA wrote. */
    tiku_stm32n6_dcache_invalidate(hs_off_frame, HS_OFF_FRAME_BYTES);
    edge_resize_run(hs_off_frame, FRAME_SIDE, &hs_off.src, (int8_t *)in,
                    hs_off.side, &hs_off.dst, hs_off.q);
    /* Written back here, or the write-back falls in REGION_NPU. */
    tiku_stm32n6_dcache_clean_invalidate(in, len);
    tiku_prof_end(HS_REGION_CROP);
    hs_off.ready = 1U;
    ++hs_off.frames;
#if HS_OFF_FRAME_STATS
    {
        /* Before the run: the NPU may reuse its input buffer. */
        const uint8_t *p = (const uint8_t *)in;
        uint32_t crc = 0xFFFFFFFFUL;

        for (uint32_t i = 0U; i < len; ++i) {
            crc ^= p[i];
            for (unsigned b = 0U; b < 8U; ++b) {
                crc = (crc >> 1) ^ (0xEDB88320UL & (0UL - (crc & 1UL)));
            }
        }
        hs_off.in_crc = crc ^ 0xFFFFFFFFUL;
        tiku_stm32n6_dcache_invalidate(in, len);
    }
#endif
}

void hs_off_run(const config_t *cfg, uint32_t image_id, uint8_t z, float r,
                offload_t *out) {
    edge_off_result_t res;
    const void *msg = NULL;
    uint32_t len = 0U;
    int8_t rc;

    memset(&hs_off_dets, 0, sizeof hs_off_dets);
    memset(out, 0, sizeof *out);
    out->z = z;
    out->mode = cfg->off_mode;
    out->r = r;
    out->bytes_raw = HS_OFF_FRAME_BYTES;
    if (!z && !(cfg->flags & CFG_FLAG_OFFLOAD_FORCE)) {
        return;                         /* not sent: status 0, attempts 0 */
    }
    if (!hs_off.ready) {
        out->status |= OFF_STATUS_NO_FRAME;
    }
    out->status |= edge_off_ready();
    if (out->status != 0U) {
        return;
    }

    tiku_prof_begin(HS_REGION_COMP);
    rc = (int8_t)edge_off_compress(cfg->off_mode, hs_off_frame,
                                   HS_OFF_FRAME_BYTES, &msg, &len);
    tiku_prof_end(HS_REGION_COMP);
    if (rc != 0) {
        out->status |= OFF_STATUS_NOT_IMPL;
        return;
    }

    tiku_prof_begin(HS_REGION_OFFLOAD);
    edge_off_send_for_result(image_id, msg, len, &res);
    tiku_prof_end(HS_REGION_OFFLOAD);

    out->status |= res.status;
    out->chunks = res.chunks;
    out->attempts = res.attempts;
    out->send_us = res.send_us;
    out->wait_us = res.wait_us;
    out->bytes_sent = res.bytes_sent;
}

void hs_off_wait_result(offload_t *out) {
    edge_off_wait_result(&hs_off_dets);
    out->status |= hs_off_dets.status;
    out->result_us = hs_off_dets.wait_us;
    out->infer_us = hs_off_dets.infer_us;
}

int hs_off_verify(offload_t *out) {
    if (edge_off_verify() < 0) {
        /* The boxes may describe a damaged picture. */
        out->status |= OFF_STATUS_BAD_REPLY;
        out->bytes_sent = 0U;
    }
    if (out->attempts == 0U || out->status != 0U) {
        hs_off_dets.n = 0U;
        return 0;
    }
    out->n_edge = hs_off_dets.n;
    return 1;
}

const edge_det_t *hs_off_edge_dets(void) {
    return hs_off_dets.det;
}

#if HS_OFF_FRAME_STATS
void hs_off_frame_stats(char *buf, size_t n) {
    uint32_t h = 2166136261UL;                  /* FNV-1a, over the bytes */
    uint32_t sum[3] = {0U, 0U, 0U};
    const uint8_t *p = hs_off_frame;

    if (!hs_off.ready) {
        (void)snprintf(buf, n, "frame: none; frames %lu",
                       (unsigned long)hs_off.frames);
        return;
    }
    tiku_stm32n6_dcache_invalidate(hs_off_frame, HS_OFF_FRAME_BYTES);
    for (uint32_t i = 0U; i < HS_OFF_FRAME_BYTES; i += 3U) {
        for (uint32_t c = 0U; c < 3U; ++c) {
            h = (h ^ p[i + c]) * 16777619UL;
            sum[c] += p[i + c];
        }
    }
    (void)snprintf(buf, n,
                   "frame: fnv %08lx input %08lx mean r %lu g %lu b %lu "
                   "frames %lu",
                   (unsigned long)h, (unsigned long)hs_off.in_crc,
                   (unsigned long)(sum[0] / (HS_OFF_FRAME_BYTES / 3U)),
                   (unsigned long)(sum[1] / (HS_OFF_FRAME_BYTES / 3U)),
                   (unsigned long)(sum[2] / (HS_OFF_FRAME_BYTES / 3U)),
                   (unsigned long)hs_off.frames);
}
#endif /* HS_OFF_FRAME_STATS */

#endif /* TIKU_APP_STM32N6570_DK_HARNESS && HS_OFFLOAD */
