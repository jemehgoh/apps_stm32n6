/**
 * @file edge_postprocess.h
 * @brief Decode + NMS for the st_yoloxn_d033_w025_192 person detector.
 *
 * Three raw int8 heads, NCHW [1,6,H,W], channels per cell:
 *   0,1 tx,ty   2,3 tw,th   4 objectness logit   5 class logit
 * Decode (fitted offline, see tools/npu/edge_decode_fit.py):
 *   cx = (gx + tx) * stride, cy = (gy + ty) * stride
 *   w  = exp(tw) * EDGE_PP_ANCHOR_W, h = exp(th) * EDGE_PP_ANCHOR_H
 *   score = sigmoid(obj) * sigmoid(cls)
 * No hardware dependency, no allocation.
 */

#ifndef EDGE_POSTPROCESS_H_
#define EDGE_POSTPROCESS_H_

#include <stdint.h>

/* Anchor in model pixels (192x192), the same on all three scales. ESTIMATED
 * from two captured frames: ST does not publish it for this model. */
#ifndef EDGE_PP_ANCHOR_W
#define EDGE_PP_ANCHOR_W    71.0f
#endif
#ifndef EDGE_PP_ANCHOR_H
#define EDGE_PP_ANCHOR_H    107.0f
#endif
#ifndef EDGE_PP_SCORE_THR
#define EDGE_PP_SCORE_THR   0.4f
#endif
#ifndef EDGE_PP_IOU_THR
#define EDGE_PP_IOU_THR     0.3f    /* low: the three scales scatter the centre */
#endif
#ifndef EDGE_PP_MAX_CAND
#define EDGE_PP_MAX_CAND    128
#endif
/* Boxes reported per frame. 1 = single-person demo: the three scales scatter
 * the centre of one person by up to ~25 px, which NMS cannot merge, so only
 * the best box is kept. Build with -DEDGE_PP_MAX_OUT=8 to see every box. */
#ifndef EDGE_PP_MAX_OUT
#define EDGE_PP_MAX_OUT     1
#endif
#define EDGE_PP_INPUT_SIZE  192.0f
#define EDGE_PP_CHANNELS    6

typedef struct {
    float x1, y1, x2, y2, score;        /* model pixels, 0..192 */
} edge_det_t;

typedef struct {
    const int8_t *data[3];              /* NCHW int8 */
    uint16_t grid[3];                   /* H == W */
    uint8_t stride[3];
    float scale[3];
    int32_t zero_point[3];
} edge_pp_input_t;

/** Decode, threshold, NMS. Returns the number of detections written to out
 *  (best score first), at most max_out. */
int edge_pp_run(const edge_pp_input_t *in, float score_thr, float iou_thr,
                edge_det_t *out, int max_out);

#endif /* EDGE_POSTPROCESS_H_ */
