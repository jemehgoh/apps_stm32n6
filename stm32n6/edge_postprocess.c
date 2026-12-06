/**
 * @file edge_postprocess.c
 * @brief COCO flat-grid decode + per-class NMS; see edge_postprocess.h.
 */

#include "edge_postprocess.h"

#include <math.h>

/* Standard COCO-80 order (0 = person), the coco80 mapping of the model. */
static const char *const edge_coco_labels[EDGE_PP_NUM_CLASSES] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
};

/* Grids in output order: rows 0..575, 576..719, 720..755. */
static const struct {
    uint8_t grid;
    uint8_t stride;
} pp_scales[3] = { { 24U, 8U }, { 12U, 16U }, { 6U, 32U } };

static edge_det_t pp_cand[EDGE_PP_MAX_CAND];

const char *edge_pp_label(unsigned cls) {
    return cls < (unsigned)EDGE_PP_NUM_CLASSES ? edge_coco_labels[cls] : "?";
}

static float pp_clip(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static float pp_iou(const edge_det_t *a, const edge_det_t *b) {
    float ix1 = a->x1 > b->x1 ? a->x1 : b->x1;
    float iy1 = a->y1 > b->y1 ? a->y1 : b->y1;
    float ix2 = a->x2 < b->x2 ? a->x2 : b->x2;
    float iy2 = a->y2 < b->y2 ? a->y2 : b->y2;
    float iw = ix2 - ix1;
    float ih = iy2 - iy1;
    float inter, uni;

    if (iw <= 0.0f || ih <= 0.0f) {
        return 0.0f;
    }
    inter = iw * ih;
    uni = (a->x2 - a->x1) * (a->y2 - a->y1) +
          (b->x2 - b->x1) * (b->y2 - b->y1) - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

int edge_pp_run(const edge_pp_input_t *in, float score_thr, float iou_thr,
                edge_det_t *out, int max_out) {
    const float sc = in->scale;
    const int32_t zp = in->zero_point;
    const int8_t *row = in->data;
    int32_t obj_q_min;
    int n = 0;
    int h;

    if (sc <= 0.0f || max_out <= 0) {
        return 0;
    }
    /* score = obj * cls, and a sigmoided cls requantised with this scale is at
     * most 1 + sc (rounding). A row whose obj is at or below
     * score_thr / (1 + sc) can never pass: reject it on the integer value. */
    obj_q_min = zp + (int32_t)floorf(score_thr / ((1.0f + sc) * sc)) + 1;

    for (h = 0; h < 3; ++h) {
        const int g = (int)pp_scales[h].grid;
        const float stride = (float)pp_scales[h].stride;
        int y, x;

        for (y = 0; y < g; ++y) {
            for (x = 0; x < g; ++x, row += EDGE_PP_ROW) {
                const int8_t *cls_q = row + 5;
                int best = 0;
                int k;
                float score, cx, cy, w, hh;
                edge_det_t c;

                if ((int32_t)row[4] < obj_q_min) {
                    continue;
                }
                /* Dequantisation is monotonic: argmax on the raw bytes. */
                for (k = 1; k < EDGE_PP_NUM_CLASSES; ++k) {
                    if (cls_q[k] > cls_q[best]) {
                        best = k;
                    }
                }
                score = (float)((int32_t)row[4] - zp) * sc *
                        ((float)((int32_t)cls_q[best] - zp) * sc);
                if (!(score > score_thr)) {     /* strict, as the reference */
                    continue;
                }
                cx = ((float)x + (float)((int32_t)row[0] - zp) * sc) * stride;
                cy = ((float)y + (float)((int32_t)row[1] - zp) * sc) * stride;
                w = expf(pp_clip((float)((int32_t)row[2] - zp) * sc, -10.0f,
                                 EDGE_PP_WH_CLAMP)) * stride;
                hh = expf(pp_clip((float)((int32_t)row[3] - zp) * sc, -10.0f,
                                  EDGE_PP_WH_CLAMP)) * stride;
                c.x1 = pp_clip(cx - w * 0.5f, 0.0f, EDGE_PP_INPUT_SIZE);
                c.y1 = pp_clip(cy - hh * 0.5f, 0.0f, EDGE_PP_INPUT_SIZE);
                c.x2 = pp_clip(cx + w * 0.5f, 0.0f, EDGE_PP_INPUT_SIZE);
                c.y2 = pp_clip(cy + hh * 0.5f, 0.0f, EDGE_PP_INPUT_SIZE);
                if (c.x2 - c.x1 < 1.0f || c.y2 - c.y1 < 1.0f) {
                    continue;
                }
                c.score = score;
                c.cls = (uint8_t)best;

                if (n < EDGE_PP_MAX_CAND) {
                    pp_cand[n++] = c;
                } else {
                    /* Full: replace the weakest candidate if this is better. */
                    int worst = 0;

                    for (k = 1; k < n; ++k) {
                        if (pp_cand[k].score < pp_cand[worst].score) {
                            worst = k;
                        }
                    }
                    if (c.score > pp_cand[worst].score) {
                        pp_cand[worst] = c;
                    }
                }
            }
        }
    }

    /* Sort by score, best first (insertion sort, stable, n <= MAX_CAND). */
    {
        int i, j;

        for (i = 1; i < n; ++i) {
            edge_det_t t = pp_cand[i];

            for (j = i - 1; j >= 0 && pp_cand[j].score < t.score; --j) {
                pp_cand[j + 1] = pp_cand[j];
            }
            pp_cand[j + 1] = t;
        }
    }

    /* Greedy NMS per class: only a kept box of the same class suppresses. */
    {
        int i, j, kept = 0;

        for (i = 0; i < n && kept < max_out; ++i) {
            int keep = 1;

            for (j = 0; j < kept; ++j) {
                if (out[j].cls == pp_cand[i].cls &&
                    pp_iou(&pp_cand[i], &out[j]) > iou_thr) {
                    keep = 0;
                    break;
                }
            }
            if (keep) {
                out[kept++] = pp_cand[i];
            }
        }
        return kept;
    }
}
