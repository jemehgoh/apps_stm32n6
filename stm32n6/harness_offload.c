/* harness_offload.c: the offload variant of the serial harness; see
 * harness_offload.h and harness_offload_plan.md section 4.  The Pipe2 frame
 * is captured per image (O2) and sent, uncompressed, to the laptop over
 * chunked UDP when the discriminator says so (O4). */
#include "tiku.h"

#if defined(TIKU_APP_STM32N6570_DK_HARNESS) && defined(HS_OFFLOAD) && HS_OFFLOAD

#include <stdio.h>
#include <string.h>

#include <kernel/timers/tiku_prof.h>
#include <arch/stm32n6/tiku_cache_arch.h>
#include <arch/stm32n6/tiku_dcmipp_arch.h>
#include <arch/stm32n6/tiku_eth_arch.h>
#include <arch/stm32n6/tiku_hspi_arch.h>
#include <tikukits/net/chunk/tiku_kits_net_chunk.h>
#include <tikukits/net/eth/tiku_kits_net_eth.h>
#include <tikukits/net/ipv4/tiku_kits_net_ipv4.h>
#include <tikukits/net/ipv4/tiku_kits_net_udp.h>

#include "edge_pipeline.h"
#include "harness_offload.h"
#include "harness_timing.h"

#if !(TIKU_BOARD_HSPI_TIER + 0)
#error "The offload variant needs TIKU_BOARD_HSPI_TIER=1 (boot-time PSRAM)"
#endif
#if !(TIKU_DRV_ETH_ENABLE + 0) || !(TIKU_KITS_NET_ETH_ENABLE + 0)
#error "The offload variant needs TIKU_DRV_ETH_ENABLE=1 and TIKU_KITS_NET_ETH_ENABLE=1"
#endif

_Static_assert(HS_OFF_FRAME_BYTES == EDGE_P2_BYTES,
               "the offload frame is the Pipe2 stream");
_Static_assert(HS_OFF_FRAME_BYTES <= TIKU_HSPI_FRAME_BYTES,
               "the frame exceeds the PSRAM frame slot");

/* The laptop end (apps.mk: HS_OFF_PEER_IP, HS_OFF_PEER_PORT,
 * HS_OFF_LOCAL_PORT); the defaults are the E3-E6 bench set-up.  The N6's
 * own address is the make variable IP (TIKU_KITS_NET_IP_ADDR). */
#ifndef HS_OFF_PEER_IP
#define HS_OFF_PEER_IP          {169, 254, 85, 18}
#endif
#ifndef HS_OFF_PEER_PORT
#define HS_OFF_PEER_PORT        9000U
#endif
#ifndef HS_OFF_LOCAL_PORT
#define HS_OFF_LOCAL_PORT       9100U
#endif
/* Autonegotiation wait at boot, before the boot HELLO. */
#define HS_OFF_LINK_WAIT_MS     4000UL
/* Wait for the laptop's reply after the last chunk; no resends. */
#define HS_OFF_REPLY_TIMEOUT_MS 300U
#define HS_OFF_REPLY_CAP        64U

/* The frame lives at the start of the PSRAM frame slot: an address, not a
 * static (the slot is outside the linker's view).  The window is write-back
 * cached: invalidate before the DCMIPP writes it and before the CPU reads
 * it. */
static uint16_t *const hs_off_frame =
    (uint16_t *)((uintptr_t)TIKU_HSPI_MMAP_BASE + TIKU_HSPI_FRAME_ADDR);

static const uint8_t hs_off_mac[6] = {0x02, 0x54, 0x49, 0x4B, 0x55, 0x01};

enum { ETH_NONE, ETH_NO_PHY, ETH_LINK_DOWN, ETH_UP };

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
    uint8_t  eth;               /* ETH_* */
    uint8_t  speed;             /* tiku_eth_speed_t once up */
    int      eth_rc;            /* first failing driver code */
    /* The last send, for hs_off_verify(). */
    const uint8_t *sent;
    uint32_t sent_len;
    uint32_t reply_crc;
} hs_off;

static uint8_t hs_off_reply[HS_OFF_REPLY_CAP];
static uint32_t hs_off_crc_table[256];

/*---------------------------------------------------------------------------*/
/* Helpers                                                                   */
/*---------------------------------------------------------------------------*/

static uint32_t hs_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | p[3];
}

static void hs_off_crc_init(void) {
    uint32_t i;
    uint32_t k;

    for (i = 0U; i < 256U; ++i) {
        uint32_t c = i;

        for (k = 0U; k < 8U; ++k) {
            c = (c & 1U) ? (c >> 1) ^ 0xEDB88320UL : c >> 1;
        }
        hs_off_crc_table[i] = c;
    }
}

/* CRC-32 (zlib), as the laptop computes it. */
static uint32_t hs_off_crc32(const uint8_t *p, uint32_t n) {
    uint32_t c = 0xFFFFFFFFUL;

    while (n-- != 0U) {
        c = hs_off_crc_table[(c ^ *p++) & 0xFFU] ^ (c >> 8);
    }
    return ~c;
}

/* The link is up: rings, addresses, UDP and the chunk kit. */
static int hs_off_eth_finish(void) {
    static const tiku_kits_net_chunk_cfg_t cfg = {
        .dst_ip = HS_OFF_PEER_IP,
        .dst_port = HS_OFF_PEER_PORT,
        .local_port = HS_OFF_LOCAL_PORT,
        .chunk_data = TIKU_KITS_NET_CHUNK_DATA_MAX,
        .timeout_ms = HS_OFF_REPLY_TIMEOUT_MS,
        .retries = 0U,
    };
    tiku_eth_link_t link;
    tiku_eth_err_t rc = tiku_eth_link_status(&link);

    if (rc != TIKU_ETH_OK || !link.up) {
        return 0;
    }
    rc = tiku_eth_link_apply(&link);
    if (rc == TIKU_ETH_OK) {
        rc = tiku_eth_tx_start(hs_off_mac);
    }
    if (rc == TIKU_ETH_OK) {
        rc = tiku_eth_rx_start();
    }
    if (rc != TIKU_ETH_OK) {
        hs_off.eth_rc = (int)rc;
        return 0;
    }
    tiku_kits_net_eth_set_mac(hs_off_mac);
    tiku_kits_net_ipv4_set_link(&tiku_kits_net_eth_link);
    tiku_kits_net_udp_init();
    if (tiku_kits_net_chunk_init(&cfg) != TIKU_KITS_NET_OK) {
        hs_off.eth_rc = -100;
        return 0;
    }
    hs_off.speed = (uint8_t)link.speed;
    hs_off.eth = ETH_UP;
    return 1;
}

static void hs_off_eth_init(void) {
    tiku_eth_phy_id_t id;
    tiku_eth_err_t rc = tiku_eth_init();

    if (rc == TIKU_ETH_OK) {
        rc = tiku_eth_phy_scan(&id);
    }
    if (rc != TIKU_ETH_OK) {
        hs_off.eth = ETH_NO_PHY;
        hs_off.eth_rc = (int)rc;
        return;
    }
    /* A timeout only means no link yet: hs_off_arm() keeps looking. */
    rc = tiku_eth_phy_start(HS_OFF_LINK_WAIT_MS);
    if (rc != TIKU_ETH_OK && rc != TIKU_ETH_ERR_TIMEOUT) {
        hs_off.eth = ETH_NO_PHY;
        hs_off.eth_rc = (int)rc;
        return;
    }
    hs_off.eth = ETH_LINK_DOWN;
    (void)hs_off_eth_finish();
}

/* Drain the RX ring: learns the laptop's MAC from its hello datagrams and
 * answers ARP and ping.  The ring drops frames while nobody polls. */
static void hs_off_eth_poll(void) {
    uint16_t size;
    uint16_t len = 0U;
    uint8_t *buf = tiku_kits_net_ipv4_get_buf(&size);
    unsigned n;

    for (n = 0U; n < 64U &&
                 tiku_kits_net_eth_link.poll_rx(buf, size, &len); ++n) {
        tiku_kits_net_ipv4_input(buf, len);
    }
}

/* The compression slot (HS_REGION_COMP).  OFF_MODE_NONE passes the frame
 * through; CONFIG refuses the other modes until they exist (O6). */
static int hs_compress(uint8_t mode, const void *src, uint32_t len,
                       const void **out, uint32_t *out_len) {
    if (mode != OFF_MODE_NONE) {
        return -1;
    }
    *out = src;
    *out_len = len;
    return 0;
}

/*---------------------------------------------------------------------------*/
/* Interface                                                                 */
/*---------------------------------------------------------------------------*/

void hs_off_init(uint32_t side) {
    int rc;

    memset(&hs_off, 0, sizeof hs_off);
    hs_off_crc_init();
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
    hs_off_eth_init();
}

int hs_off_boot_text(unsigned i, char *buf, size_t n) {
    static const char *const speed[] = {"10", "100", "1000"};

    if (i == 0U) {
        if (hs_off.cam_ok) {
            return 0;
        }
        (void)snprintf(buf, n, "offload: camera setup failed: code %d",
                       hs_off.cam_rc);
        return 1;
    }
    if (i == 1U) {
        if (hs_off.eth == ETH_UP) {
            (void)snprintf(buf, n, "offload: eth link %s Mbit/s",
                           speed[hs_off.speed <= 2U ? hs_off.speed : 0U]);
        } else if (hs_off.eth == ETH_LINK_DOWN) {
            (void)snprintf(buf, n, "offload: eth link down (code %d); "
                           "retried at every image", hs_off.eth_rc);
        } else {
            (void)snprintf(buf, n, "offload: eth setup failed: code %d",
                           hs_off.eth_rc);
        }
        return 1;
    }
    return 0;
}

int hs_off_boot_failed(unsigned i) {
    return i == 0U ? !hs_off.cam_ok : hs_off.eth != ETH_UP;
}

void hs_off_arm(void) {
    const tiku_dcmipp_plane_address_t out = {
        .plane = {(uintptr_t)hs_off_frame, 0U, 0U},
        .count = 1U,
    };

    /* Untimed IDLE work: the link, then the received frames. */
    if (hs_off.eth == ETH_LINK_DOWN) {
        (void)hs_off_eth_finish();
    }
    if (hs_off.eth == ETH_UP) {
        hs_off_eth_poll();
    }

    hs_off.ready = 0U;
    hs_off.bad = 0U;
    hs_off.pending = 0U;
    hs_off.sent = NULL;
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
    tiku_kits_net_chunk_result_t res;
    const void *msg = NULL;
    uint32_t len = 0U;
    int8_t rc;

    memset(out, 0, sizeof *out);
    out->z = z;
    out->mode = cfg->off_mode;
    out->r = r;
    out->bytes_raw = HS_OFF_FRAME_BYTES;
    hs_off.sent = NULL;
    if (!z && !(cfg->flags & CFG_FLAG_OFFLOAD_FORCE)) {
        return;                         /* not sent: status 0, attempts 0 */
    }
    if (!hs_off.cam_ok || !hs_off.ready || hs_off.bad) {
        out->status |= OFF_STATUS_NO_FRAME;
    }
    if (hs_off.eth != ETH_UP) {
        out->status |= OFF_STATUS_NO_LINK;
    } else if (!tiku_kits_net_eth_peer_known()) {
        out->status |= OFF_STATUS_NO_PEER;
    }
    if (out->status != 0U) {
        return;
    }

    tiku_prof_begin(HS_REGION_COMP);
    rc = (int8_t)hs_compress(cfg->off_mode, hs_off_frame, HS_OFF_FRAME_BYTES,
                             &msg, &len);
    tiku_prof_end(HS_REGION_COMP);
    if (rc != 0) {
        out->status |= OFF_STATUS_NOT_IMPL;
        return;
    }

    memset(&res, 0, sizeof res);
    tiku_prof_begin(HS_REGION_OFFLOAD);
    /* The CPU reads the frame through the cache: drop lines that may have
     * been loaded before the DCMIPP finished. */
    tiku_stm32n6_dcache_invalidate(msg, len);
    rc = tiku_kits_net_chunk_call(image_id, (const uint8_t *)msg, len,
                                  hs_off_reply, sizeof hs_off_reply, &res);
    tiku_prof_end(HS_REGION_OFFLOAD);

    out->chunks = res.chunks;
    out->attempts = res.attempts;
    out->send_us = res.send_us;
    out->wait_us = res.wait_us;
    if (rc == TIKU_KITS_NET_ERR_TIMEOUT) {
        out->status |= OFF_STATUS_TIMEOUT;
    } else if (rc == TIKU_KITS_NET_ERR_NOLINK) {
        out->status |= OFF_STATUS_NO_PEER;
    } else if (rc != TIKU_KITS_NET_OK || res.reply_len < 12U ||
               hs_be32(hs_off_reply) != 0U ||
               hs_be32(hs_off_reply + 4) != len) {
        out->status |= OFF_STATUS_BAD_REPLY;
    } else {
        out->bytes_sent = len;
        hs_off.sent = (const uint8_t *)msg;
        hs_off.sent_len = len;
        hs_off.reply_crc = hs_be32(hs_off_reply + 8);
    }
}

void hs_off_verify(offload_t *out) {
    if (hs_off.sent == NULL) {
        return;
    }
    if (hs_off_crc32(hs_off.sent, hs_off.sent_len) != hs_off.reply_crc) {
        out->status |= OFF_STATUS_BAD_REPLY;
        out->bytes_sent = 0U;
    }
    hs_off.sent = NULL;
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
