/* edge_offload.c: the offload module shared by the harness's and the edge
 * bench's offload variants; see edge_offload.h.  The Ethernet driver polls:
 * nothing here raises an interrupt. */
#include "tiku.h"

#if defined(EDGE_OFFLOAD) && EDGE_OFFLOAD

#include <stddef.h>
#include <string.h>

#include <arch/stm32n6/tiku_cache_arch.h>
#include <arch/stm32n6/tiku_eth_arch.h>
#include <arch/stm32n6/tiku_hspi_arch.h>
#include <tikukits/net/chunk/tiku_kits_net_chunk.h>
#include <tikukits/net/eth/tiku_kits_net_eth.h>
#include <tikukits/net/ipv4/tiku_kits_net_ipv4.h>
#include <tikukits/net/ipv4/tiku_kits_net_udp.h>

#include "edge_offload.h"

#if !(TIKU_DRV_ETH_ENABLE + 0) || !(TIKU_KITS_NET_ETH_ENABLE + 0)
#error "The offload variant needs TIKU_DRV_ETH_ENABLE=1 and TIKU_KITS_NET_ETH_ENABLE=1"
#endif
#if !(TIKU_BOARD_HSPI_TIER + 0)
#error "The offload variant needs TIKU_BOARD_HSPI_TIER=1 (boot-time PSRAM)"
#endif

/* The laptop end (apps.mk sets these from the make variables HS_OFF_PEER_IP,
 * HS_OFF_PEER_PORT and HS_OFF_LOCAL_PORT); the defaults are the E3-E6 bench set-up.  The N6's
 * own address is the make variable IP (TIKU_KITS_NET_IP_ADDR). */
#ifndef EDGE_OFF_PEER_IP
#define EDGE_OFF_PEER_IP          {169, 254, 85, 18}
#endif
#ifndef EDGE_OFF_PEER_PORT
#define EDGE_OFF_PEER_PORT        9000U
#endif
#ifndef EDGE_OFF_LOCAL_PORT
#define EDGE_OFF_LOCAL_PORT       9100U
#endif
/* Autonegotiation wait at boot. */
#define EDGE_OFF_LINK_WAIT_MS     4000UL
/* Wait for the laptop's reply after the last chunk; no resends. */
#define EDGE_OFF_REPLY_TIMEOUT_MS 300U
#define EDGE_OFF_REPLY_CAP        64U
/* Wait for the results after that reply; leaves room for a model's inference
 * on the laptop. */
#ifndef EDGE_OFF_RESULT_TIMEOUT_MS
#define EDGE_OFF_RESULT_TIMEOUT_MS 1000U
#endif
/* Results message: status u16, n_det u16, infer_us u32, 8 reserved bytes;
 * then per box x1, y1, x2, y2, score as float, class u16, 2 reserved bytes. */
#define EO_RES_HDR              16U
#define EO_RES_BOX              24U
#define EO_RES_CAP              (EO_RES_HDR + EDGE_OFF_MAX_DET * EO_RES_BOX)

static const uint8_t eo_mac[6] = {0x02, 0x54, 0x49, 0x4B, 0x55, 0x01};

/* The frame lives at the start of the PSRAM frame slot: an address, not a
 * static (the slot is outside the linker's view).  The window is write-back
 * cached and only a DMA writes the frame: invalidate before the DMA writes it
 * and before the CPU reads it. */
static uint8_t *const eo_frame =
    (uint8_t *)((uintptr_t)TIKU_HSPI_MMAP_BASE + TIKU_HSPI_FRAME_ADDR);

static struct {
    uint8_t  eth;               /* EDGE_OFF_ETH_* */
    uint8_t  speed;             /* tiku_eth_speed_t once up */
    int      eth_rc;            /* first failing driver code */
    uint8_t  frame_ready;       /* eo_frame holds a complete frame */
    uint32_t frame_len;         /* its length, from edge_off_frame_begin() */
    /* The last good send, for eo_verify(). */
    const uint8_t *sent;
    uint32_t sent_len;
    uint32_t reply_crc;
    uint8_t  result_due;        /* eo_wait_result() has one to collect */
} eo;

static uint8_t eo_reply[EDGE_OFF_REPLY_CAP];
static uint8_t eo_results[EO_RES_CAP]
    __attribute__((section(".axisram1"), aligned(64)));
static uint32_t eo_crc_table[256];

/* The laptop's detections for the last frame.  In AXISRAM1 (not zeroed at
 * boot; edge_off_run() clears the header): the image window has little room
 * left for the stack. */
static struct {
    uint16_t   status;          /* EDGE_OFF_STATUS_NO_RESULT, _BAD_RESULT or 0 */
    uint16_t   n;               /* boxes in det; 0 unless status is 0 */
    uint32_t   infer_us;        /* inference time the laptop reports */
    uint32_t   wait_us;         /* the reply complete to the results complete */
    edge_det_t det[EDGE_OFF_MAX_DET];
} eo_dets __attribute__((section(".axisram1"), aligned(64)));

/*---------------------------------------------------------------------------*/
/* Helpers                                                                   */
/*---------------------------------------------------------------------------*/

static uint32_t eo_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | p[3];
}

static uint16_t eo_be16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] << 8 | p[1]);
}

/* A big-endian float; returns 0 for an infinity or a NaN. */
static int eo_bef32(const uint8_t *p, float *out) {
    const uint32_t u = eo_be32(p);

    memcpy(out, &u, sizeof *out);
    return (u & 0x7F800000UL) != 0x7F800000UL;
}

/* One box of the results message, checked; returns 0 if it is refused. */
static int eo_box(const uint8_t *p, edge_det_t *d) {
    const uint16_t cls = eo_be16(p + 20);

    if (!eo_bef32(p, &d->x1) || !eo_bef32(p + 4, &d->y1) ||
        !eo_bef32(p + 8, &d->x2) || !eo_bef32(p + 12, &d->y2) ||
        !eo_bef32(p + 16, &d->score) || cls >= EDGE_OFF_N_CLASSES) {
        return 0;
    }
    d->cls = (uint8_t)cls;
    return d->x1 >= 0.0f && d->y1 >= 0.0f && d->x1 < d->x2 && d->y1 < d->y2 &&
           d->x2 <= EDGE_OFF_SIDE && d->y2 <= EDGE_OFF_SIDE;
}

static void eo_crc_init(void) {
    uint32_t i;
    uint32_t k;

    for (i = 0U; i < 256U; ++i) {
        uint32_t c = i;

        for (k = 0U; k < 8U; ++k) {
            c = (c & 1U) ? (c >> 1) ^ 0xEDB88320UL : c >> 1;
        }
        eo_crc_table[i] = c;
    }
}

/* CRC-32 (zlib), as the laptop computes it. */
static uint32_t eo_crc32(const uint8_t *p, uint32_t n) {
    uint32_t c = 0xFFFFFFFFUL;

    while (n-- != 0U) {
        c = eo_crc_table[(c ^ *p++) & 0xFFU] ^ (c >> 8);
    }
    return ~c;
}

/* The link is up: rings, addresses, UDP and the chunk kit. */
static int eo_eth_finish(void) {
    static const tiku_kits_net_chunk_cfg_t cfg = {
        .dst_ip = EDGE_OFF_PEER_IP,
        .dst_port = EDGE_OFF_PEER_PORT,
        .local_port = EDGE_OFF_LOCAL_PORT,
        .chunk_data = TIKU_KITS_NET_CHUNK_DATA_MAX,
        .timeout_ms = EDGE_OFF_REPLY_TIMEOUT_MS,
        .retries = 0U,
    };
    tiku_eth_link_t link;
    tiku_eth_err_t rc = tiku_eth_link_status(&link);

    if (rc != TIKU_ETH_OK || !link.up) {
        return 0;
    }
    rc = tiku_eth_link_apply(&link);
    if (rc == TIKU_ETH_OK) {
        rc = tiku_eth_tx_start(eo_mac);
    }
    if (rc == TIKU_ETH_OK) {
        rc = tiku_eth_rx_start();
    }
    if (rc != TIKU_ETH_OK) {
        eo.eth_rc = (int)rc;
        return 0;
    }
    tiku_kits_net_eth_set_mac(eo_mac);
    tiku_kits_net_ipv4_set_link(&tiku_kits_net_eth_link);
    tiku_kits_net_udp_init();
    if (tiku_kits_net_chunk_init(&cfg) != TIKU_KITS_NET_OK) {
        eo.eth_rc = -100;
        return 0;
    }
    eo.speed = (uint8_t)link.speed;
    eo.eth = EDGE_OFF_ETH_UP;
    return 1;
}

static void eo_eth_init(void) {
    tiku_eth_phy_id_t id;
    tiku_eth_err_t rc = tiku_eth_init();

    if (rc == TIKU_ETH_OK) {
        rc = tiku_eth_phy_scan(&id);
    }
    if (rc != TIKU_ETH_OK) {
        eo.eth = EDGE_OFF_ETH_NO_PHY;
        eo.eth_rc = (int)rc;
        return;
    }
    /* A timeout only means no link yet: edge_off_idle() keeps looking. */
    rc = tiku_eth_phy_start(EDGE_OFF_LINK_WAIT_MS);
    if (rc != TIKU_ETH_OK && rc != TIKU_ETH_ERR_TIMEOUT) {
        eo.eth = EDGE_OFF_ETH_NO_PHY;
        eo.eth_rc = (int)rc;
        return;
    }
    eo.eth = EDGE_OFF_ETH_LINK_DOWN;
    (void)eo_eth_finish();
}

/* Drain the RX ring: learns the laptop's MAC from its hello datagrams and
 * answers ARP and ping.  The ring drops frames while nobody polls. */
static void eo_eth_poll(void) {
    uint16_t size;
    uint16_t len = 0U;
    uint8_t *buf = tiku_kits_net_ipv4_get_buf(&size);
    unsigned n;

    for (n = 0U; n < 64U &&
                 tiku_kits_net_eth_link.poll_rx(buf, size, &len); ++n) {
        tiku_kits_net_ipv4_input(buf, len);
    }
}

/* EDGE_OFF_STATUS_NO_LINK or EDGE_OFF_STATUS_NO_PEER if a send cannot
 * start, else 0. */
static uint16_t eo_link_status(void) {
    if (eo.eth != EDGE_OFF_ETH_UP) {
        return EDGE_OFF_STATUS_NO_LINK;
    }
    if (!tiku_kits_net_eth_peer_known()) {
        return EDGE_OFF_STATUS_NO_PEER;
    }
    return 0U;
}

/* The compression slot.  EDGE_OFF_MODE_NONE passes src through (*out = src);
 * every other mode returns -1 and leaves *out unset. */
static int eo_compress(uint8_t mode, const uint8_t *src, uint32_t len,
                       const uint8_t **out, uint32_t *out_len) {
    if (mode != EDGE_OFF_MODE_NONE) {
        return -1;
    }
    *out = src;
    *out_len = len;
    return 0;
}

/* Send msg and check the laptop's reply (status 0 and the length); adds to
 * rec->status, which stays 0 on a good reply. */
static void eo_send(uint32_t msg_id, const uint8_t *msg, uint32_t len,
                    edge_off_rec_t *rec) {
    tiku_kits_net_chunk_result_t cr;
    int8_t rc;

    /* Armed before the send: the results may be right behind the reply. */
    (void)tiku_kits_net_chunk_expect(msg_id | EDGE_OFF_RESULT_ID_BIT,
                                     eo_results, sizeof eo_results);
    memset(&cr, 0, sizeof cr);
    eo.sent = NULL;
    /* The CPU reads the frame through the cache: drop lines that may have
     * been loaded before the DMA finished. */
    tiku_stm32n6_dcache_invalidate(msg, len);
    rc = tiku_kits_net_chunk_call(msg_id, msg, len, eo_reply, sizeof eo_reply,
                                  &cr);

    rec->chunks = cr.chunks;
    rec->attempts = cr.attempts;
    rec->send_us = cr.send_us;
    rec->wait_us = cr.wait_us;
    if (rc == TIKU_KITS_NET_ERR_TIMEOUT) {
        rec->status |= EDGE_OFF_STATUS_TIMEOUT;
    } else if (rc == TIKU_KITS_NET_ERR_NOLINK) {
        rec->status |= EDGE_OFF_STATUS_NO_PEER;
    } else if (rc != TIKU_KITS_NET_OK || cr.reply_len < 12U ||
               eo_be32(eo_reply) != 0U ||
               eo_be32(eo_reply + 4) != len) {
        rec->status |= EDGE_OFF_STATUS_BAD_REPLY;
    } else {
        rec->bytes_sent = len;
        eo.sent = msg;
        eo.sent_len = len;
        eo.reply_crc = eo_be32(eo_reply + 8);
    }
    eo.result_due = rec->status == 0U;
    if (!eo.result_due) {
        tiku_kits_net_chunk_expect_cancel();
    }
}

/* Wait for the results of the last send (up to EDGE_OFF_RESULT_TIMEOUT_MS)
 * into eo_dets and check them: one bad box refuses the whole message.
 * Returns at once if that send failed. */
static void eo_wait_result(void) {
    uint32_t len = 0U;
    uint32_t n;
    uint32_t i;
    int8_t rc;

    if (!eo.result_due) {
        return;
    }
    eo.result_due = 0U;

    rc = tiku_kits_net_chunk_wait(EDGE_OFF_RESULT_TIMEOUT_MS, &len,
                                  &eo_dets.wait_us);
    if (rc == TIKU_KITS_NET_ERR_OVERFLOW) {
        eo_dets.status = EDGE_OFF_STATUS_BAD_RESULT;
        return;
    }
    if (rc != TIKU_KITS_NET_OK) {
        eo_dets.status = EDGE_OFF_STATUS_NO_RESULT;
        return;
    }
    if (len < EO_RES_HDR) {
        eo_dets.status = EDGE_OFF_STATUS_BAD_RESULT;
        return;
    }
    if (eo_be16(eo_results) != 0U) {
        eo_dets.status = EDGE_OFF_STATUS_NO_RESULT;
        return;
    }
    n = eo_be16(eo_results + 2);
    eo_dets.infer_us = eo_be32(eo_results + 4);
    if (n > EDGE_OFF_MAX_DET || len != EO_RES_HDR + n * EO_RES_BOX) {
        eo_dets.status = EDGE_OFF_STATUS_BAD_RESULT;
        return;
    }
    for (i = 0U; i < n; ++i) {
        if (!eo_box(eo_results + EO_RES_HDR + i * EO_RES_BOX, &eo_dets.det[i])) {
            eo_dets.status = EDGE_OFF_STATUS_BAD_RESULT;
            return;
        }
    }
    eo_dets.n = (uint16_t)n;
}

/* After a good send: CRC-32 of the bytes sent against the laptop's; about
 * 45 ms per 1,228,800 B.  Returns -1 on a mismatch, 0 on a match or when
 * nothing was sent since the last call. */
static int eo_verify(void) {
    const uint8_t *sent = eo.sent;

    if (sent == NULL) {
        return 0;
    }
    eo.sent = NULL;
    return eo_crc32(sent, eo.sent_len) == eo.reply_crc ? 0 : -1;
}

/*---------------------------------------------------------------------------*/
/* Interface                                                                 */
/*---------------------------------------------------------------------------*/

void edge_off_init(void) {
    memset(&eo, 0, sizeof eo);
    eo_crc_init();
    eo_eth_init();
}

void edge_off_idle(void) {
    if (eo.eth == EDGE_OFF_ETH_LINK_DOWN) {
        (void)eo_eth_finish();
    }
    if (eo.eth == EDGE_OFF_ETH_UP) {
        eo_eth_poll();
    }
}

uint8_t edge_off_eth_state(int *rc, unsigned *mbit) {
    static const uint16_t speed[] = {10U, 100U, 1000U};

    if (rc != NULL) {
        *rc = eo.eth_rc;
    }
    if (mbit != NULL) {
        *mbit = speed[eo.speed <= 2U ? eo.speed : 0U];
    }
    return eo.eth;
}

void *edge_off_frame(void) {
    return eo_frame;
}

void edge_off_frame_begin(uint32_t len) {
    eo.frame_ready = 0U;
    eo.frame_len = len;
    /* Drop the lines of the previous frame. */
    tiku_stm32n6_dcache_invalidate(eo_frame, len);
}

void edge_off_frame_ready(void) {
    eo.frame_ready = 1U;
}

int edge_off_frame_is_ready(void) {
    return eo.frame_ready != 0U;
}

void edge_off_run(const edge_off_req_t *req, edge_off_rec_t *rec) {
    const uint8_t *msg = NULL;
    uint32_t len = 0U;
    int rc;

    memset(rec, 0, sizeof *rec);
    eo_dets.status = 0U;
    eo_dets.n = 0U;
    eo_dets.infer_us = 0U;
    eo_dets.wait_us = 0U;
    if (!req->want) {
        return;
    }
    if (!eo.frame_ready) {
        rec->status |= EDGE_OFF_STATUS_NO_FRAME;
    }
    rec->status |= eo_link_status();
    if (rec->status != 0U) {
        return;
    }

    if (req->phase != NULL) {
        req->phase(EDGE_OFF_PHASE_COMP, 1U);
    }
    rc = eo_compress(req->mode, eo_frame, eo.frame_len, &msg, &len);
    if (req->phase != NULL) {
        req->phase(EDGE_OFF_PHASE_COMP, 0U);
    }
    if (rc != 0) {
        rec->status |= EDGE_OFF_STATUS_NOT_IMPL;
        return;
    }

    if (req->phase != NULL) {
        req->phase(EDGE_OFF_PHASE_SEND, 1U);
    }
    eo_send(req->msg_id, msg, len, rec);
    if (req->phase != NULL) {
        req->phase(EDGE_OFF_PHASE_SEND, 0U);
    }
    rec->sent = 1U;
}

void edge_off_finish(edge_off_rec_t *rec) {
    if (!rec->sent) {
        return;
    }
    /* The results first: they may be waiting in the RX ring, and result_us
     * counts from the reply. */
    eo_wait_result();
    rec->status |= eo_dets.status;
    rec->result_us = eo_dets.wait_us;
    rec->infer_us = eo_dets.infer_us;
    if (eo_verify() < 0) {
        /* The boxes may describe a damaged picture. */
        rec->status |= EDGE_OFF_STATUS_BAD_REPLY;
        rec->bytes_sent = 0U;
    }
    if (rec->status == 0U) {
        rec->final = 1U;
        rec->n_edge = eo_dets.n;
    }
}

const edge_det_t *edge_off_dets(void) {
    return eo_dets.det;
}

#endif /* EDGE_OFFLOAD */
