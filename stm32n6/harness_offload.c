/* harness_offload.c: the offload variant of the serial harness; see
 * harness_offload.h and harness_offload_plan.md section 4.  The Pipe2 frame
 * is captured per image (O2) and sent, uncompressed, to the laptop over
 * chunked UDP when the discriminator says so (O4).  The Ethernet link, the
 * send and the CRC check are edge_offload.c's; this file owns the camera,
 * the frame and the timed regions. */
#include "tiku.h"

#if defined(TIKU_APP_STM32N6570_DK_HARNESS) && defined(HS_OFFLOAD) && HS_OFFLOAD

#include <stdio.h>
#include <string.h>

#include <kernel/timers/tiku_prof.h>
#include <arch/stm32n6/tiku_cache_arch.h>
#include <arch/stm32n6/tiku_dcmipp_arch.h>
#include <arch/stm32n6/tiku_hspi_arch.h>

#include "edge_offload.h"
#include "edge_pipeline.h"
#include "harness_offload.h"
#include "harness_timing.h"

#if !(TIKU_BOARD_HSPI_TIER + 0)
#error "The offload variant needs TIKU_BOARD_HSPI_TIER=1 (boot-time PSRAM)"
#endif

_Static_assert(HS_OFF_FRAME_BYTES == EDGE_P2_BYTES,
               "the offload frame is the Pipe2 stream");
_Static_assert(HS_OFF_FRAME_BYTES <= TIKU_HSPI_FRAME_BYTES,
               "the frame exceeds the PSRAM frame slot");
/* edge_offload.h's codes are the wire's (harness_proto.h). */
_Static_assert(EDGE_OFF_MODE_NONE == OFF_MODE_NONE, "OFF_MODE_NONE");
_Static_assert(EDGE_OFF_STATUS_NOT_IMPL == OFF_STATUS_NOT_IMPL &&
               EDGE_OFF_STATUS_NO_FRAME == OFF_STATUS_NO_FRAME &&
               EDGE_OFF_STATUS_NO_LINK == OFF_STATUS_NO_LINK &&
               EDGE_OFF_STATUS_NO_PEER == OFF_STATUS_NO_PEER &&
               EDGE_OFF_STATUS_BAD_REPLY == OFF_STATUS_BAD_REPLY &&
               EDGE_OFF_STATUS_TIMEOUT == OFF_STATUS_TIMEOUT,
               "EDGE_OFF_STATUS_* equal OFF_STATUS_*");

/* The frame lives at the start of the PSRAM frame slot: an address, not a
 * static (the slot is outside the linker's view).  The window is write-back
 * cached: invalidate before the DCMIPP writes it and before the CPU reads
 * it. */
static uint16_t *const hs_off_frame =
    (uint16_t *)((uintptr_t)TIKU_HSPI_MMAP_BASE + TIKU_HSPI_FRAME_ADDR);

static struct {
    uint8_t  cam_ok;            /* camera and Pipe2 are up */
    uint8_t  pending;           /* a snapshot is armed and not complete */
    uint8_t  ready;             /* this image's frame is complete */
    uint8_t  bad;               /* a bus or overrun error hit this frame */
    int      cam_rc;            /* hs_off_init's camera code */
    int      last_error;        /* DCMIPP error code of the last bad frame */
    uint32_t csi_errors;        /* CSI and lane errors since boot */
    uint32_t strays;            /* frame events nobody armed */
    uint32_t frames;            /* frames completed since boot */
} hs_off;

/*---------------------------------------------------------------------------*/
/* Interface                                                                 */
/*---------------------------------------------------------------------------*/

void hs_off_init(uint32_t side) {
    int rc;

    memset(&hs_off, 0, sizeof hs_off);
    if (side == 0U) {
        hs_off.cam_rc = -2;
    } else if (edge_sensor_init() != 0) {
        edge_camera_power_off();
        hs_off.cam_rc = -1;
    } else {
        rc = edge_dcmipp_start_side(side, &edge_pipe2_640_hooks,
                                    EDGE_CSI_IRQ_ERRORS);
        if (rc != 0) {
            edge_sensor_stop();
            edge_dcmipp_stop(1);
            edge_camera_power_off();
            hs_off.cam_rc = rc == -2 ? -3 : -2;
        } else {
            hs_off.cam_ok = 1U;
        }
    }
    edge_off_init();
}

int hs_off_boot_text(unsigned i, char *buf, size_t n) {
    static const char *const speed[] = {"10", "100", "1000"};
    int eth_rc;
    uint8_t eth_speed;
    const uint8_t eth = edge_off_eth_state(&eth_rc, &eth_speed);

    if (i == 0U) {
        if (hs_off.cam_ok) {
            return 0;
        }
        (void)snprintf(buf, n, "offload: camera setup failed: code %d",
                       hs_off.cam_rc);
        return 1;
    }
    if (i == 1U) {
        if (eth == EDGE_OFF_ETH_UP) {
            (void)snprintf(buf, n, "offload: eth link %s Mbit/s",
                           speed[eth_speed <= 2U ? eth_speed : 0U]);
        } else if (eth == EDGE_OFF_ETH_LINK_DOWN) {
            (void)snprintf(buf, n, "offload: eth link down (code %d); "
                           "retried at every image", eth_rc);
        } else {
            (void)snprintf(buf, n, "offload: eth setup failed: code %d",
                           eth_rc);
        }
        return 1;
    }
    return 0;
}

int hs_off_boot_failed(unsigned i) {
    return i == 0U ? !hs_off.cam_ok
                   : edge_off_eth_state(NULL, NULL) != EDGE_OFF_ETH_UP;
}

void hs_off_arm(void) {
    const tiku_dcmipp_plane_address_t out = {
        .plane = {(uintptr_t)hs_off_frame, 0U, 0U},
        .count = 1U,
    };

    /* Untimed IDLE work: the link, then the received frames. */
    edge_off_idle();

    hs_off.ready = 0U;
    hs_off.bad = 0U;
    hs_off.pending = 0U;
    if (!hs_off.cam_ok) {
        return;
    }
    /* Drop stale lines so they cannot be evicted over what the DCMIPP
     * writes. */
    tiku_stm32n6_dcache_invalidate(hs_off_frame, HS_OFF_FRAME_BYTES);
    if (tiku_dcmipp_arch_pipe_start_capture(PIPE2, &out, 0U,
                                            DCMIPP_CAPTURE_SNAPSHOT) ==
        TIKU_DCMIPP_OK) {
        hs_off.pending = 1U;
    }
}

void hs_off_event(tiku_event_data_t data) {
    int code = 0;
    int r = edge_dcmipp_event(data, &hs_off.csi_errors, &code);

    if (r < 0) {
        hs_off.bad = 1U;
        hs_off.last_error = code;
    } else if (r == (int)GOT_DISP && hs_off.pending) {
        hs_off.pending = 0U;
        hs_off.ready = 1U;
        ++hs_off.frames;
    } else if (r > 0) {
        ++hs_off.strays;
    }
}

void hs_off_run(const config_t *cfg, uint32_t image_id, uint8_t z, float r,
                offload_t *out) {
    edge_off_result_t res;
    const void *msg = NULL;
    uint32_t len = 0U;
    int8_t rc;

    memset(out, 0, sizeof *out);
    out->z = z;
    out->mode = cfg->off_mode;
    out->r = r;
    out->bytes_raw = HS_OFF_FRAME_BYTES;
    if (!z && !(cfg->flags & CFG_FLAG_OFFLOAD_FORCE)) {
        return;                         /* not sent: status 0, attempts 0 */
    }
    if (!hs_off.cam_ok || !hs_off.ready || hs_off.bad) {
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
    edge_off_send(image_id, msg, len, &res);
    tiku_prof_end(HS_REGION_OFFLOAD);

    out->status |= res.status;
    out->chunks = res.chunks;
    out->attempts = res.attempts;
    out->send_us = res.send_us;
    out->wait_us = res.wait_us;
    out->bytes_sent = res.bytes_sent;
}

void hs_off_verify(offload_t *out) {
    if (edge_off_verify() < 0) {
        out->status |= OFF_STATUS_BAD_REPLY;
        out->bytes_sent = 0U;
    }
}

#if HS_OFF_FRAME_STATS
int hs_off_frame_stats(char *buf, size_t n) {
    const volatile uint16_t *p = hs_off_frame;
    uint32_t h = 2166136261UL;                  /* FNV-1a, over the bytes */
    uint32_t sum[3] = {0U, 0U, 0U};
    uint32_t gmin = 63U;
    uint32_t gmax = 0U;
    uint32_t i;
    const uint32_t npix = HS_OFF_FRAME_W * HS_OFF_FRAME_H;

    if (!hs_off.cam_ok || !hs_off.ready || hs_off.bad) {
        (void)snprintf(buf, n,
                       "frame: none (cam %u ready %u bad %u err %d pending %u) "
                       "frames %lu csi_err %lu strays %lu",
                       (unsigned)hs_off.cam_ok, (unsigned)hs_off.ready,
                       (unsigned)hs_off.bad, hs_off.last_error,
                       (unsigned)hs_off.pending,
                       (unsigned long)hs_off.frames,
                       (unsigned long)hs_off.csi_errors,
                       (unsigned long)hs_off.strays);
        return 1;
    }
    tiku_stm32n6_dcache_invalidate(hs_off_frame, HS_OFF_FRAME_BYTES);
    for (i = 0U; i < npix; ++i) {
        const uint32_t px = p[i];
        const uint32_t g = (px >> 5) & 0x3FU;

        h = (h ^ (px & 0xFFU)) * 16777619UL;
        h = (h ^ (px >> 8)) * 16777619UL;
        sum[0] += px >> 11;
        sum[1] += g;
        sum[2] += px & 0x1FU;
        if (g < gmin) gmin = g;
        if (g > gmax) gmax = g;
    }
    /* Means scaled to 0..255 (5-bit and 6-bit fields). */
    (void)snprintf(buf, n,
                   "frame: fnv %08lx mean r %lu g %lu b %lu g6 min %lu max %lu "
                   "frames %lu csi_err %lu strays %lu",
                   (unsigned long)h,
                   (unsigned long)((uint64_t)sum[0] * 255U / (31U * npix)),
                   (unsigned long)((uint64_t)sum[1] * 255U / (63U * npix)),
                   (unsigned long)((uint64_t)sum[2] * 255U / (31U * npix)),
                   (unsigned long)gmin, (unsigned long)gmax,
                   (unsigned long)hs_off.frames,
                   (unsigned long)hs_off.csi_errors,
                   (unsigned long)hs_off.strays);
    return 1;
}
#endif /* HS_OFF_FRAME_STATS */

void hs_off_exit(void) {
    edge_sensor_stop();
    edge_dcmipp_stop(1);
    edge_camera_power_off();
    hs_off.cam_ok = 0U;
}

#endif /* TIKU_APP_STM32N6570_DK_HARNESS && HS_OFFLOAD */
