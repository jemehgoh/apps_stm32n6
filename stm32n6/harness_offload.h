/* harness_offload.h: the offload variant of the serial harness
 * (harness_offload_plan.md).  Built only with HS_OFFLOAD=1
 * (TIKU_STM32N6_DK_HARNESS_OFFLOAD=1).
 *
 * One 640x640 RGB888 dataset image serves both the NPU and the offload.  The
 * host sends it with FRAME_HDR; the RX DMA writes it into the PSRAM frame
 * slot (hs_off_frame_buf) and hs_off_make_input() resizes it into the model
 * input, timed as HS_REGION_CROP, before the NPU starts.  An image sent with
 * IMAGE_HDR has no frame: an offload then reports OFF_STATUS_NO_FRAME.
 *
 * Before the boot HELLO, hs_off_init() brings up the Ethernet link with the
 * chunked-UDP kit.  It may wait seconds for autonegotiation, which the host
 * allows for the boot HELLO but not for a HELLO reply.  The harness LOGs the
 * outcome after the HELLO (hs_off_boot_text).
 *
 * After the discriminator, inside the timed stage, hs_off_run() sends the
 * frame when z is set or CONFIG forces it: HS_REGION_COMP (the compression
 * slot, a pass-through for OFF_MODE_NONE), then HS_REGION_OFFLOAD (cache
 * invalidate and tiku_kits_net_chunk_call, msg_id = image_id).  The record
 * goes into offload_t, which RESULT carries after the features
 * (RES_FLAG_OFFLOAD).  The frame, the send and the rule for whose list is final
 * are edge_offload.c's, shared with the edge bench.
 *
 * The laptop follows its reply with its own detections for the frame
 * (offload_results_plan.md).  After profiling stops, hs_off_finish() collects
 * them, then checks the CRC the laptop returned against the bytes sent.  If
 * both succeed they are the image's final result
 * (RES_FLAG_EDGE_FINAL), and RESULT carries them; if not, the N6's own
 * detections are.
 *
 * The Ethernet driver polls: nothing interrupts REGION_NPU. */
#ifndef HARNESS_OFFLOAD_H
#define HARNESS_OFFLOAD_H

#include <stddef.h>
#include <stdint.h>

#include "edge_postprocess.h"
#include "harness_proto.h"

#define HS_OFF_FRAME_BYTES      FRAME_LEN

/* Debug build (-DHS_OFF_FRAME_STATS=1): after every RESULT, a LOG with the
 * frame's checksum and channel means and the CRC-32 of the NPU input made from
 * it.  Costs untimed CPU passes over both. */
#ifndef HS_OFF_FRAME_STATS
#define HS_OFF_FRAME_STATS      0
#endif

/* The input quantisation table (skipped if in_scale is not positive: no
 * model), then Ethernet.  Once, before the boot HELLO.  An Ethernet failure
 * only disables the offload: every send then reports OFF_STATUS_NO_LINK. */
void hs_off_init(float in_scale, int32_t in_zero_point);

/* Boot LOG line on Ethernet into buf; returns 1 if the link is up, else 0. */
int hs_off_boot_text(char *buf, size_t n);

/* Check and keep a FRAME_HDR's rectangles for a side x side model input.
 * Returns 0, or -1 (nothing kept) if edge_resize_ok() refuses them. */
int hs_off_set_rects(const frame_hdr_t *fh, uint32_t side);

/* The frame buffer, HS_OFF_FRAME_BYTES in PSRAM, cache-line aligned. */
void *hs_off_frame_buf(void);

/* IDLE work at an accepted IMAGE_HDR or FRAME_HDR: link and RX ring; the
 * buffer no longer counts as holding a frame, and is ready for the DMA. */
void hs_off_begin(void);

/* The frame has arrived with the right CRC: resize it into the model input
 * (len bytes at in) and write that back to memory.  Call with profiling on. */
void hs_off_make_input(void *in, uint32_t len);

/* Send the current frame if z is set or cfg asks for it
 * (CFG_FLAG_OFFLOAD_FORCE), and start *out, which hs_off_finish() completes;
 * status 0 with attempts 0 means not sent.  draw_failed says that a draw was
 * tried and failed: then nothing is sent, forced or not.  Called inside the timed deployed stage, with profiling on; times its
 * own regions (HS_REGION_COMP, HS_REGION_OFFLOAD).  r is the discriminator's
 * draw, copied into *out. */
void hs_off_run(const config_t *cfg, uint32_t image_id, int draw_failed,
                uint8_t z, float r, offload_t *out);

/* Straight after the timed stage, untimed: collect the laptop's detections, if
 * the frame was sent and confirmed (blocks up to EDGE_OFF_RESULT_TIMEOUT_MS),
 * check the CRC-32 of the bytes sent against the laptop's (tens of ms per
 * frame; a mismatch sets OFF_STATUS_BAD_REPLY) and complete *out.  Returns 1
 * if the laptop's detections are the final result, else 0. */
int hs_off_finish(offload_t *out);

/* The laptop's detections for RESULT, offload_t.n_edge of them. */
const edge_det_t *hs_off_edge_dets(void);

#if HS_OFF_FRAME_STATS
/* Text for the LOG after RESULT (debug build). */
void hs_off_frame_stats(char *buf, size_t n);
#endif

#endif /* HARNESS_OFFLOAD_H */
