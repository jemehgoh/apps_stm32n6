/* edge_offload.h: the offload core shared by the harness's offload variant
 * (harness_offload.c) and the edge bench's offload variant: the Ethernet link
 * with the chunked-UDP kit, the compression slot, the send with its reply
 * check, and the CRC-32 check against the laptop's reply (the host's
 * tikuharness/offload_rx.py receives).
 *
 * The caller owns the frame (its address, the camera that fills it) and the
 * timing: nothing here calls the profiler.  The harness wraps
 * edge_off_compress() in HS_REGION_COMP and edge_off_send() in
 * HS_REGION_OFFLOAD.
 *
 * The laptop end comes from HS_OFF_PEER_IP, HS_OFF_PEER_PORT and
 * HS_OFF_LOCAL_PORT (apps.mk); the N6's own address is the make variable
 * IP. */
#ifndef EDGE_OFFLOAD_H
#define EDGE_OFFLOAD_H

#include <stdint.h>

#include "edge_postprocess.h"

/* Compression modes; the values are the wire's OFF_MODE_* (harness_proto.h). */
#define EDGE_OFF_MODE_NONE        0u

/* Send status bits; the values are the wire's OFF_STATUS_* (harness_proto.h,
 * checked there by harness_offload.c). */
#define EDGE_OFF_STATUS_NOT_IMPL  (1u << 0)  /* compression mode not built */
#define EDGE_OFF_STATUS_NO_FRAME  (1u << 1)  /* the caller's frame was not complete */
#define EDGE_OFF_STATUS_NO_LINK   (1u << 2)  /* Ethernet link down */
#define EDGE_OFF_STATUS_NO_PEER   (1u << 3)  /* the laptop's MAC is not known yet */
#define EDGE_OFF_STATUS_BAD_REPLY (1u << 4)  /* reply length or CRC wrong */
#define EDGE_OFF_STATUS_TIMEOUT   (1u << 5)  /* no reply in time */
/* Only in edge_off_dets_t.status. */
#define EDGE_OFF_STATUS_NO_RESULT (1u << 6)  /* no results in time, or refused */
#define EDGE_OFF_STATUS_BAD_RESULT (1u << 7) /* malformed results message */

/* The laptop's detections follow its reply as a second message
 * (offload_results_plan.md section 3): msg_id with bit 31 set, a 16-byte
 * header, then at most EDGE_OFF_MAX_DET boxes of 24 bytes, big-endian, in
 * pixels of the EDGE_OFF_SIDE x EDGE_OFF_SIDE frame. */
#define EDGE_OFF_RESULT_ID_BIT    0x80000000UL
#define EDGE_OFF_MAX_DET          100u
#define EDGE_OFF_SIDE             640.0f
#define EDGE_OFF_N_CLASSES        80u

/* Link state, edge_off_eth_state(). */
enum {
    EDGE_OFF_ETH_NONE,          /* edge_off_init() not called */
    EDGE_OFF_ETH_NO_PHY,        /* driver or PHY failed: no retry */
    EDGE_OFF_ETH_LINK_DOWN,     /* no link yet: edge_off_idle() retries */
    EDGE_OFF_ETH_UP
};

/* One send. */
typedef struct {
    uint16_t status;            /* EDGE_OFF_STATUS_* */
    uint16_t chunks;            /* datagrams sent */
    uint16_t attempts;          /* tries of the whole message */
    uint32_t send_us;           /* sending the chunks */
    uint32_t wait_us;           /* waiting for the reply */
    uint32_t bytes_sent;        /* len on a good reply, else 0 */
} edge_off_result_t;

/* The laptop's detections for one send. */
typedef struct {
    uint16_t status;            /* EDGE_OFF_STATUS_NO_RESULT, _BAD_RESULT or 0 */
    uint16_t n;                 /* boxes in det; 0 unless status is 0 */
    uint32_t infer_us;          /* inference time the laptop reports */
    uint32_t wait_us;           /* the reply complete to the results complete */
    edge_det_t det[EDGE_OFF_MAX_DET];
} edge_off_dets_t;

/* The CRC table, then Ethernet: driver, PHY scan, autonegotiation (blocks up
 * to 4 s), and, if the link is up, rings, MAC, IPv4, UDP and the chunk kit.
 * Once, at boot.  A failure only leaves the state below EDGE_OFF_ETH_UP. */
void edge_off_init(void);

/* Untimed idle work: retry a link that was down, then drain the RX ring
 * (learns the laptop's MAC from its hello datagrams, answers ARP and ping;
 * the ring drops frames while nobody polls). */
void edge_off_idle(void);

/* EDGE_OFF_ETH_*; *rc gets the first failing driver code and *speed the
 * tiku_eth_speed_t once up (either may be NULL). */
uint8_t edge_off_eth_state(int *rc, uint8_t *speed);

/* EDGE_OFF_STATUS_NO_LINK or EDGE_OFF_STATUS_NO_PEER if a send cannot
 * start, else 0. */
uint16_t edge_off_ready(void);

/* The compression slot.  EDGE_OFF_MODE_NONE passes src through (*out = src);
 * every other mode returns -1 and leaves *out unset. */
int edge_off_compress(uint8_t mode, const void *src, uint32_t len,
                      const void **out, uint32_t *out_len);

/* Send msg (len bytes) as message msg_id and check the laptop's reply
 * (status 0 and the length).  Invalidates msg in the data cache first: the
 * CPU reads it through the cache after a DMA wrote it.  Blocks for the send
 * and the reply (about 111 ms for 819,200 B).  Call only when
 * edge_off_ready() is 0. */
void edge_off_send(uint32_t msg_id, const void *msg, uint32_t len,
                   edge_off_result_t *res);

/* edge_off_send() for a frame whose detections are wanted: also gets ready
 * for the results message, which edge_off_wait_result() then collects. */
void edge_off_send_for_result(uint32_t msg_id, const void *msg, uint32_t len,
                              edge_off_result_t *res);

/* Wait for the results of the last edge_off_send_for_result() (up to
 * HS_OFF_RESULT_TIMEOUT_MS) and check them: one bad box refuses the whole
 * message.  Call it straight after the send: work done in between counts in
 * wait_us.  Returns at once with an empty list and status 0 if that send
 * failed. */
void edge_off_wait_result(edge_off_dets_t *out);

/* After a good send: CRC-32 of the bytes sent against the laptop's; about
 * 30 ms per 819,200 B.  Returns -1 on a mismatch, 0 on a match or when
 * nothing was sent since the last call. */
int edge_off_verify(void);

#endif /* EDGE_OFFLOAD_H */
