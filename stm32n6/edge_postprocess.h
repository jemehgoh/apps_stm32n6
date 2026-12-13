/**
 * @file edge_postprocess.h
 * @brief Decode + per-class NMS for st_yolodv2milli_actrelu_pt_coco_<size> (80 COCO
 *        classes, anchor-free, one output).
 *
 * Output: one int8 tensor [1,756,85], cell-major (85 bytes per cell, CHPos_First
 * in the generated network.c). Rows 0-575 are the 24x24 grid (stride 8), 576-719
 * the 12x12 grid (stride 16), 720-755 the 6x6 grid (stride 32), each row-major in
 * (gy, gx). Row = [tx, ty, tw, th, obj, cls0..cls79]; obj and cls are already
 * sigmoided in the model, the box terms are raw. All 85 channels share one scale
 * and zero point.
 *
 * Decode (YOLOX flat grid, validated against COCO ground truth for this model):
 *   cx = (gx + tx) * s, cy = (gy + ty) * s, w = exp(tw) * s, h = exp(th) * s
 *   cls = argmax(cls0..79), score = obj * cls_prob[cls]
 * then per-class greedy NMS. Boxes are in model pixels (0..input_size).
 * No hardware dependency, no allocation.
 */

#ifndef EDGE_POSTPROCESS_H_
#define EDGE_POSTPROCESS_H_

#include <stdint.h>

#define EDGE_PP_NUM_CLASSES 80
#define EDGE_PP_ROW         (5 + EDGE_PP_NUM_CLASSES)   /* 85 */

/* The head has three grids, at strides 8, 16 and 32 of the (square) model
 * input, in that order in the output tensor. */
#define EDGE_PP_STRIDE_MIN  8
#define EDGE_PP_STRIDE_MAX  32

#ifndef EDGE_PP_SCORE_THR
#define EDGE_PP_SCORE_THR   0.40f
#endif
/* The value the model was validated with (decode_config.yaml). */
#ifndef EDGE_PP_IOU_THR
#define EDGE_PP_IOU_THR     0.65f
#endif
#ifndef EDGE_PP_MAX_CAND
#define EDGE_PP_MAX_CAND    128
#endif
#ifndef EDGE_PP_MAX_OUT
#define EDGE_PP_MAX_OUT     16
#endif
/* exp(4) * 32 = 1747 px, far past any supported input: same result after the
 * clip, no overflow. */
#define EDGE_PP_WH_CLAMP    4.0f

typedef struct {
    float x1, y1, x2, y2;               /* model pixels, 0..input_size */
    float score;
    uint8_t cls;                        /* 0..79, COCO-80 order */
} edge_det_t;

typedef struct {
    const int8_t *data;                 /* [rows][85] int8, cell-major */
    float scale;
    int32_t zero_point;
    int input_size;                     /* model input side in pixels: a
                                         * multiple of 32 (see EDGE_PP_SIZE_OK) */
} edge_pp_input_t;

/** True if size is a decodable model input side: a positive multiple of 32. */
#define EDGE_PP_SIZE_OK(size) \
    ((size) >= EDGE_PP_STRIDE_MAX && ((size) % EDGE_PP_STRIDE_MAX) == 0)

/** Output rows of a model with the given input side: the cells of the three
 *  grids, size/8, size/16 and size/32 squared (192 -> 756, 256 -> 1344,
 *  320 -> 2100).  A constant expression for a constant size. */
#define EDGE_PP_ROWS_FOR(size) \
    (((size) / 8) * ((size) / 8) + ((size) / 16) * ((size) / 16) + \
     ((size) / 32) * ((size) / 32))

/** Decode, threshold, per-class NMS. Writes at most max_out detections to out,
 *  best score first, and returns their number. */
int edge_pp_run(const edge_pp_input_t *in, float score_thr, float iou_thr,
                edge_det_t *out, int max_out);

/** COCO-80 label of a class id ("?" if out of range). */
const char *edge_pp_label(unsigned cls);

#endif /* EDGE_POSTPROCESS_H_ */
