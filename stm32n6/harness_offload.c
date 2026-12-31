/* harness_offload.c: the offload variant of the serial harness; see
 * harness_offload.h and harness_offload_plan.md section 4.  The dataset frame
 * received from the host is resized into the model input and, when the
 * discriminator says so, sent uncompressed to the laptop over chunked UDP.
 * The frame buffer, the Ethernet link, the send and the final-list rule are
 * edge_offload.c's, the resize is edge_resize.c's; this file owns the timed
 * regions and the mapping to the wire's offload_t. */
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

static struct {
    uint16_t    side;           /* model input side */
    edge_rect_t src;            /* image area in the frame */
    edge_rect_t dst;            /* image area in the model input */
    int8_t      q[256];         /* pixel value -> model input */
    uint32_t    frames;         /* frames received since boot */
    edge_off_rec_t rec;         /* this image's send */
#if HS_OFF_FRAME_STATS
    uint32_t    in_crc;         /* CRC-32 of the NPU input made from it */
#endif
} hs_off;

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
    int eth_rc;
    unsigned mbit;
    const uint8_t eth = edge_off_eth_state(&eth_rc, &mbit);

    if (eth == EDGE_OFF_ETH_UP) {
        (void)snprintf(buf, n, "offload: eth link %u Mbit/s", mbit);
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
    return edge_off_frame();
}

void hs_off_begin(void) {
    /* Untimed IDLE work: the link, then the received frames. */
    edge_off_idle();
    edge_off_frame_begin(HS_OFF_FRAME_BYTES);
}

void hs_off_make_input(void *in, uint32_t len) {
    const uint8_t *frame = (const uint8_t *)edge_off_frame();

    tiku_prof_begin(HS_REGION_CROP);
    /* Lines the CPU fetched speculatively while the DMA wrote. */
    tiku_stm32n6_dcache_invalidate(frame, HS_OFF_FRAME_BYTES);
    edge_resize_run(frame, FRAME_SIDE, &hs_off.src, (int8_t *)in, hs_off.side,
                    &hs_off.dst, hs_off.q);
    /* Written back here, or the write-back falls in REGION_NPU. */
    tiku_stm32n6_dcache_clean_invalidate(in, len);
    tiku_prof_end(HS_REGION_CROP);
    edge_off_frame_ready();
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

/* The timed regions of edge_off_run(). */
static void hs_off_phase(uint8_t phase, uint8_t on) {
    const uint8_t region = phase == EDGE_OFF_PHASE_COMP ? HS_REGION_COMP
                                                        : HS_REGION_OFFLOAD;

    if (on) {
        tiku_prof_begin(region);
    } else {
        tiku_prof_end(region);
    }
}

void hs_off_run(const config_t *cfg, uint32_t image_id, int draw_failed,
                uint8_t z, float r, offload_t *out) {
    const edge_off_req_t req = {
        .msg_id = image_id,
        .want = !draw_failed &&
                (z != 0U || (cfg->flags & CFG_FLAG_OFFLOAD_FORCE) != 0U),
        .mode = cfg->off_mode,
        .phase = hs_off_phase,
    };

    edge_off_run(&req, &hs_off.rec);

    memset(out, 0, sizeof *out);
    out->z = z;
    out->mode = cfg->off_mode;
    out->r = r;
    out->bytes_raw = HS_OFF_FRAME_BYTES;
}

int hs_off_finish(offload_t *out) {
    const edge_off_rec_t *rec = &hs_off.rec;

    edge_off_finish(&hs_off.rec);
    out->status = rec->status;
    out->chunks = rec->chunks;
    out->attempts = rec->attempts;
    out->send_us = rec->send_us;
    out->wait_us = rec->wait_us;
    out->bytes_sent = rec->bytes_sent;
    out->result_us = rec->result_us;
    out->infer_us = rec->infer_us;
    out->n_edge = rec->n_edge;
    return rec->final;
}

const edge_det_t *hs_off_edge_dets(void) {
    return edge_off_dets();
}

#if HS_OFF_FRAME_STATS
void hs_off_frame_stats(char *buf, size_t n) {
    uint32_t h = 2166136261UL;                  /* FNV-1a, over the bytes */
    uint32_t sum[3] = {0U, 0U, 0U};
    const uint8_t *p = (const uint8_t *)edge_off_frame();

    if (!edge_off_frame_is_ready()) {
        (void)snprintf(buf, n, "frame: none; frames %lu",
                       (unsigned long)hs_off.frames);
        return;
    }
    tiku_stm32n6_dcache_invalidate(p, HS_OFF_FRAME_BYTES);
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
