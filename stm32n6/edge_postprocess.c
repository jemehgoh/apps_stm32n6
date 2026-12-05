/**
 * @file edge_postprocess.c
 * @brief Decode + NMS for the person detector; see edge_postprocess.h.
 */

#include "edge_postprocess.h"

#include <math.h>

static edge_det_t pp_cand[EDGE_PP_MAX_CAND];

static float pp_sigmoid(float x) {
    if (x > 20.0f) {
        x = 20.0f;
    } else if (x < -20.0f) {
        x = -20.0f;
    }
    return 1.0f / (1.0f + expf(-x));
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
    int n = 0;
    int h;

    for (h = 0; h < 3; ++h) {
        const int g = (int)in->grid[h];
        const int plane = g * g;
        const int8_t *d = in->data[h];
        const float sc = in->scale[h];
        const int32_t zp = in->zero_point[h];
        const float stride = (float)in->stride[h];
        int y, x;

        for (y = 0; y < g; ++y) {
            for (x = 0; x < g; ++x) {
                const int cell = y * g + x;
                float obj = pp_sigmoid((float)((int32_t)d[4 * plane + cell] -
                                               zp) * sc);
                float score, cls;
                edge_det_t c;
                float cx, cy, w, hh;

                if (obj < score_thr) {
                    continue;       /* score = obj * cls <= obj */
                }
                cls = pp_sigmoid((float)((int32_t)d[5 * plane + cell] - zp) *
                                 sc);
                score = obj * cls;
                if (score < score_thr) {
                    continue;
                }
                cx = ((float)x + (float)((int32_t)d[cell] - zp) * sc) * stride;
                cy = ((float)y + (float)((int32_t)d[plane + cell] - zp) * sc) *
                     stride;
                w = expf(pp_clip((float)((int32_t)d[2 * plane + cell] - zp) *
                                 sc, -10.0f, 10.0f)) * EDGE_PP_ANCHOR_W;
                hh = expf(pp_clip((float)((int32_t)d[3 * plane + cell] - zp) *
                                  sc, -10.0f, 10.0f)) * EDGE_PP_ANCHOR_H;
                c.x1 = pp_clip(cx - w * 0.5f, 0.0f, EDGE_PP_INPUT_SIZE);
                c.y1 = pp_clip(cy - hh * 0.5f, 0.0f, EDGE_PP_INPUT_SIZE);
                c.x2 = pp_clip(cx + w * 0.5f, 0.0f, EDGE_PP_INPUT_SIZE);
                c.y2 = pp_clip(cy + hh * 0.5f, 0.0f, EDGE_PP_INPUT_SIZE);
                c.score = score;

                if (n < EDGE_PP_MAX_CAND) {
                    pp_cand[n++] = c;
                } else {
                    /* Full: replace the weakest candidate if this is better. */
                    int k, worst = 0;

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

    /* Sort by score, best first (insertion sort, n <= EDGE_PP_MAX_CAND). */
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

    /* Greedy NMS (single class). */
    {
        int i, j, kept = 0;

        for (i = 0; i < n && kept < max_out; ++i) {
            int keep = 1;

            for (j = 0; j < kept; ++j) {
                if (pp_iou(&pp_cand[i], &out[j]) > iou_thr) {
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
