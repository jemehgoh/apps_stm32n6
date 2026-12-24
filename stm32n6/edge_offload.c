/* edge_offload.c: the offload core shared by the harness's and the edge
 * bench's offload variants; see edge_offload.h.  The Ethernet driver polls:
 * nothing here raises an interrupt. */
#include "tiku.h"

#if (defined(TIKU_APP_STM32N6570_DK_HARNESS) && defined(HS_OFFLOAD) && \
     HS_OFFLOAD) || defined(TIKU_APP_STM32N6570_DK_EDGE_BENCH_OFFLOAD)

#include <stddef.h>
#include <string.h>

#include <arch/stm32n6/tiku_cache_arch.h>
#include <arch/stm32n6/tiku_eth_arch.h>
#include <tikukits/net/chunk/tiku_kits_net_chunk.h>
#include <tikukits/net/eth/tiku_kits_net_eth.h>
#include <tikukits/net/ipv4/tiku_kits_net_ipv4.h>
#include <tikukits/net/ipv4/tiku_kits_net_udp.h>

#include "edge_offload.h"

#if !(TIKU_DRV_ETH_ENABLE + 0) || !(TIKU_KITS_NET_ETH_ENABLE + 0)
#error "The offload variant needs TIKU_DRV_ETH_ENABLE=1 and TIKU_KITS_NET_ETH_ENABLE=1"
#endif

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
/* Autonegotiation wait at boot. */
#define HS_OFF_LINK_WAIT_MS     4000UL
/* Wait for the laptop's reply after the last chunk; no resends. */
#define HS_OFF_REPLY_TIMEOUT_MS 300U
#define HS_OFF_REPLY_CAP        64U

static const uint8_t eo_mac[6] = {0x02, 0x54, 0x49, 0x4B, 0x55, 0x01};

static struct {
    uint8_t  eth;               /* EDGE_OFF_ETH_* */
    uint8_t  speed;             /* tiku_eth_speed_t once up */
    int      eth_rc;            /* first failing driver code */
    /* The last good send, for edge_off_verify(). */
    const uint8_t *sent;
    uint32_t sent_len;
    uint32_t reply_crc;
} eo;

static uint8_t eo_reply[HS_OFF_REPLY_CAP];
static uint32_t eo_crc_table[256];

/*---------------------------------------------------------------------------*/
/* Helpers                                                                   */
/*---------------------------------------------------------------------------*/

static uint32_t eo_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | p[3];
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
    rc = tiku_eth_phy_start(HS_OFF_LINK_WAIT_MS);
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

uint8_t edge_off_eth_state(int *rc, uint8_t *speed) {
    if (rc != NULL) {
        *rc = eo.eth_rc;
    }
    if (speed != NULL) {
        *speed = eo.speed;
    }
    return eo.eth;
}

uint16_t edge_off_ready(void) {
    if (eo.eth != EDGE_OFF_ETH_UP) {
        return EDGE_OFF_STATUS_NO_LINK;
    }
    if (!tiku_kits_net_eth_peer_known()) {
        return EDGE_OFF_STATUS_NO_PEER;
    }
    return 0U;
}

int edge_off_compress(uint8_t mode, const void *src, uint32_t len,
                      const void **out, uint32_t *out_len) {
    if (mode != EDGE_OFF_MODE_NONE) {
        return -1;
    }
    *out = src;
    *out_len = len;
    return 0;
}

void edge_off_send(uint32_t msg_id, const void *msg, uint32_t len,
                   edge_off_result_t *res) {
    tiku_kits_net_chunk_result_t cr;
    int8_t rc;

    memset(res, 0, sizeof *res);
    memset(&cr, 0, sizeof cr);
    eo.sent = NULL;
    /* The CPU reads the frame through the cache: drop lines that may have
     * been loaded before the DMA finished. */
    tiku_stm32n6_dcache_invalidate(msg, len);
    rc = tiku_kits_net_chunk_call(msg_id, (const uint8_t *)msg, len,
                                  eo_reply, sizeof eo_reply, &cr);

    res->chunks = cr.chunks;
    res->attempts = cr.attempts;
    res->send_us = cr.send_us;
    res->wait_us = cr.wait_us;
    if (rc == TIKU_KITS_NET_ERR_TIMEOUT) {
        res->status |= EDGE_OFF_STATUS_TIMEOUT;
    } else if (rc == TIKU_KITS_NET_ERR_NOLINK) {
        res->status |= EDGE_OFF_STATUS_NO_PEER;
    } else if (rc != TIKU_KITS_NET_OK || cr.reply_len < 12U ||
               eo_be32(eo_reply) != 0U ||
               eo_be32(eo_reply + 4) != len) {
        res->status |= EDGE_OFF_STATUS_BAD_REPLY;
    } else {
        res->bytes_sent = len;
        eo.sent = (const uint8_t *)msg;
        eo.sent_len = len;
        eo.reply_crc = eo_be32(eo_reply + 8);
    }
}

int edge_off_verify(void) {
    const uint8_t *sent = eo.sent;

    if (sent == NULL) {
        return 0;
    }
    eo.sent = NULL;
    return eo_crc32(sent, eo.sent_len) == eo.reply_crc ? 0 : -1;
}

#endif /* harness offload or edge bench offload */
