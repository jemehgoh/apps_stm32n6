/* edge_offload.h: the offload module shared by the harness's offload variant
 * (harness_offload.c) and the edge bench's offload variant: the 640x640 frame
 * in the PSRAM, the Ethernet link with the chunked-UDP kit, the compression
 * slot, the send with its reply check, the laptop's detections, and the
 * decision whether those are the final result (the host's
 * tikuharness/offload_rx.py is the other end).
 *
 * For each frame:
 *   edge_off_frame_begin()   before the DMA or the camera writes the frame
 *   edge_off_frame_ready()   once it is complete
 *   edge_off_run()           in the timed stage: compress and send, if wanted
 *   edge_off_finish()        after it: the laptop's detections, the CRC check
 *
 * The caller decides whether to send (the discriminator and the force setting
 * are its own), fills the frame, and owns the timing: nothing here calls the
 * profiler.  The harness times the two phases of edge_off_run() through the
 * request's callback; the bench marks the whole call on a pin.
 *
 * The laptop end comes from EDGE_OFF_PEER_IP, EDGE_OFF_PEER_PORT and
 * EDGE_OFF_LOCAL_PORT, which apps.mk sets from the make variables
 * HS_OFF_PEER_IP, HS_OFF_PEER_PORT and HS_OFF_LOCAL_PORT; the N6's own address
 * is the make variable IP. */
#ifndef EDGE_OFFLOAD_H
#define EDGE_OFFLOAD_H

#include <stdint.h>

#include "edge_postprocess.h"

/* Compression modes; the values are the wire's OFF_MODE_* (harness_proto.h). */
#define EDGE_OFF_MODE_NONE        0u

/* Send status bits; the values are the wire's OFF_STATUS_* (harness_proto.h,
 * checked there by harness_offload.c). */
#define EDGE_OFF_STATUS_NOT_IMPL  (1u << 0)  /* compression mode not built */
#define EDGE_OFF_STATUS_NO_FRAME  (1u << 1)  /* the frame was not complete */
#define EDGE_OFF_STATUS_NO_LINK   (1u << 2)  /* Ethernet link down */
#define EDGE_OFF_STATUS_NO_PEER   (1u << 3)  /* the laptop's MAC is not known yet */
#define EDGE_OFF_STATUS_BAD_REPLY (1u << 4)  /* reply length or CRC wrong */
#define EDGE_OFF_STATUS_TIMEOUT   (1u << 5)  /* no reply in time */
/* From edge_off_finish(): the frame still arrived. */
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

/* What edge_off_req_t.phase reports. */
enum {
    EDGE_OFF_PHASE_COMP,        /* the compression slot */
    EDGE_OFF_PHASE_SEND         /* cache invalidate, chunks and reply */
};

/* One frame's request. */
typedef struct {
    uint32_t msg_id;            /* names the message; bit 31 must be clear */
    uint8_t  want;              /* 0: do not send, only clear the record */
    uint8_t  mode;              /* EDGE_OFF_MODE_* */
    /* Called with on = 1 at the start and 0 at the end of each phase; may be
     * NULL. */
    void   (*phase)(uint8_t phase, uint8_t on);
} edge_off_req_t;

/* What happened to it.  status 0 with sent 0: not asked to send. */
typedef struct {
    uint16_t status;            /* EDGE_OFF_STATUS_* */
    uint16_t chunks;            /* datagrams sent */
    uint16_t attempts;          /* tries of the whole message */
    uint16_t n_edge;            /* the laptop's boxes; 0 unless final */
    uint8_t  sent;              /* a send was tried, whatever came of it */
    uint8_t  final;             /* the laptop's detections are the final result */
    uint32_t bytes_sent;        /* the length once the laptop has it, else 0 */
    uint32_t send_us;           /* sending the chunks */
    uint32_t wait_us;           /* waiting for the reply */
    uint32_t result_us;         /* the reply complete to the results complete */
    uint32_t infer_us;          /* inference time the laptop reports */
} edge_off_rec_t;

/* The CRC table, then Ethernet: driver, PHY scan, autonegotiation (blocks up
 * to 4 s), and, if the link is up, rings, MAC, IPv4, UDP and the chunk kit.
 * Once, at boot.  A failure only leaves the state below EDGE_OFF_ETH_UP. */
void edge_off_init(void);

/* Untimed idle work: retry a link that was down, then drain the RX ring
 * (learns the laptop's MAC from its hello datagrams, answers ARP and ping;
 * the ring drops frames while nobody polls). */
void edge_off_idle(void);

/* EDGE_OFF_ETH_*; *rc gets the first failing driver code and *mbit the link
 * speed once up (either may be NULL). */
uint8_t edge_off_eth_state(int *rc, unsigned *mbit);

/* The frame, at the start of the PSRAM frame slot, cache-line aligned.  The
 * caller asserts that its size fits TIKU_HSPI_FRAME_BYTES. */
void *edge_off_frame(void);

/* Before a frame of len bytes is written by a DMA: the buffer no longer
 * counts as holding a frame, and its cache lines are dropped. */
void edge_off_frame_begin(uint32_t len);

/* The frame of the last edge_off_frame_begin() is complete. */
void edge_off_frame_ready(void);
int edge_off_frame_is_ready(void);

/* If the request wants it, compress and send the frame and check the laptop's
 * reply (status 0 and the length).  Fills *rec, except for what
 * edge_off_finish() adds.  Blocks for the send and the reply (about 160 ms for
 * 1,228,800 B). */
void edge_off_run(const edge_off_req_t *req, edge_off_rec_t *rec);

/* Straight after the timed stage, for every edge_off_run(): collect the
 * laptop's detections (blocks up to EDGE_OFF_RESULT_TIMEOUT_MS; work done
 * before this call counts in result_us), then check the CRC-32 of the bytes
 * sent against the laptop's (about 45 ms per 1,228,800 B).  The detections are
 * final only if every step was good.  Returns at once if nothing was sent. */
void edge_off_finish(edge_off_rec_t *rec);

/* The laptop's detections, edge_off_rec_t.n_edge of them, in frame pixels;
 * valid until the next edge_off_run(). */
const edge_det_t *edge_off_dets(void);

#endif /* EDGE_OFFLOAD_H */
