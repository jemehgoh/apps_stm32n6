/* harness_offload.h: the offload variant of the serial harness
 * (harness_offload_plan.md).  Built only with HS_OFFLOAD=1
 * (TIKU_STM32N6_DK_HARNESS_OFFLOAD=1).
 *
 * Before the boot HELLO, hs_off_init() brings up the IMX335, the ISP and the
 * 640x640 RGB565 Pipe2 stream (edge_pipe2_640_hooks) into the PSRAM frame
 * slot, and the Ethernet link with the chunked-UDP kit.  It may wait seconds
 * for autonegotiation, which the host allows for the boot HELLO but not for a
 * HELLO reply.  The harness LOGs the outcome after the HELLO
 * (hs_off_boot_text).
 *
 * Each accepted IMAGE_HDR calls hs_off_arm(): untimed, it retries a link that
 * was down, drains the Ethernet RX ring (learning the laptop's MAC from its
 * hello datagrams) and arms one Pipe2 snapshot, which completes while the
 * tensor is still arriving; hs_off_event() takes the DCMIPP events.
 *
 * After the discriminator, inside the timed stage, hs_off_run() sends the
 * frame when z is set or CONFIG forces it: HS_REGION_COMP (the compression
 * slot, a pass-through for OFF_MODE_NONE), then HS_REGION_OFFLOAD (cache
 * invalidate and tiku_kits_net_chunk_call, msg_id = image_id).  The record
 * goes into offload_t, which RESULT carries after the features
 * (RES_FLAG_OFFLOAD).  After profiling stops, hs_off_verify() checks the CRC
 * the laptop returned against the bytes sent.
 *
 * The camera streams the whole time, with the CSI start/end-of-frame
 * interrupts off (EDGE_CSI_IRQ_ERRORS), and the Ethernet driver polls: nothing
 * interrupts REGION_NPU. */
#ifndef HARNESS_OFFLOAD_H
#define HARNESS_OFFLOAD_H

#include <stddef.h>
#include <stdint.h>

#include "tiku.h"
#include <arch/stm32n6/tiku_dcmipp_arch.h>      /* TIKU_DCMIPP_EVENT_ID */

#include "harness_proto.h"

/* The Pipe2 frame: 640x640 RGB565. */
#define HS_OFF_FRAME_W          640U
#define HS_OFF_FRAME_H          640U
#define HS_OFF_FRAME_BYTES      (HS_OFF_FRAME_W * HS_OFF_FRAME_H * 2U)

/* Debug build (-DHS_OFF_FRAME_STATS=1): after every RESULT, a LOG with the
 * frame's checksum and channel statistics, to show the frames are real and
 * fresh.  Costs a CPU pass over the 819,200 B frame in PSRAM, untimed. */
#ifndef HS_OFF_FRAME_STATS
#define HS_OFF_FRAME_STATS      0
#endif

/* Camera with Pipe1 at side x side (the model's input side; the pipe feeds
 * the ISP and is never armed; 0 = no model, no camera), then Ethernet.  Once,
 * before the boot HELLO.  Failures only disable the offload: every image then
 * reports OFF_STATUS_NO_FRAME or OFF_STATUS_NO_LINK. */
void hs_off_init(uint32_t side);

/* Boot LOG line i (0 camera, 1 Ethernet) into buf; returns 1 if there is
 * one.  hs_off_boot_failed(i) says whether it reports a failure. */
int hs_off_boot_text(unsigned i, char *buf, size_t n);
int hs_off_boot_failed(unsigned i);

/* IDLE work at an accepted IMAGE_HDR: link, RX ring, Pipe2 snapshot. */
void hs_off_arm(void);

/* One TIKU_DCMIPP_EVENT_ID event. */
void hs_off_event(tiku_event_data_t data);

/* Send the current frame if z is set or cfg asks for it
 * (CFG_FLAG_OFFLOAD_FORCE), and fill *out; status 0 with attempts 0 means not
 * sent.  Called inside the timed deployed stage, with profiling on; times its
 * own regions (HS_REGION_COMP, HS_REGION_OFFLOAD).  r is the discriminator's
 * draw, copied into *out. */
void hs_off_run(const config_t *cfg, uint32_t image_id, uint8_t z, float r,
                offload_t *out);

/* After the timed stage: CRC-32 of the bytes sent against the laptop's; a
 * mismatch sets OFF_STATUS_BAD_REPLY.  About 30 ms per frame, untimed. */
void hs_off_verify(offload_t *out);

#if HS_OFF_FRAME_STATS
/* Text for the LOG after RESULT (debug build): checksum and statistics of the
 * image's frame.  Returns 1 if buf holds a message. */
int hs_off_frame_stats(char *buf, size_t n);
#endif

/* Stop the sensor and the DCMIPP and power the camera off. */
void hs_off_exit(void);

#endif /* HARNESS_OFFLOAD_H */
