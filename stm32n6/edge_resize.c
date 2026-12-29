/* edge_resize.c: see edge_resize.h.
 *
 * Coefficients are 11-bit fixed point (2048 = 1.0).  The horizontal pass keeps
 * (sum >> 4), at most 32655, in 16 bits; the vertical pass multiplies each of
 * two rows by its coefficient, keeps the upper 16 bits of each product, adds
 * them and rounds the last two bits.  These truncations are OpenCV's, and the
 * testcase inputs depend on them.  When both ratios are exactly 2, OpenCV
 * averages 2x2 blocks, and so does this. */
#include "edge_resize.h"

#include <math.h>
#include <string.h>

typedef struct {
    uint16_t i0;            /* first source index */
    uint16_t i1;            /* second, clamped to the last */
    int16_t  w0;            /* weights */
    int16_t  w1;
} rs_coef_t;

static rs_coef_t rs_x[EDGE_RESIZE_MAX];
/* Two horizontally resized source rows, three planes each. */
static int16_t rs_row[2][3][EDGE_RESIZE_MAX];

/* Coefficient d of n_src -> n_dst.  The position is rounded to float before
 * its fraction is taken; that rounding decides some weights. */
static void rs_coef(rs_coef_t *c, uint32_t d, uint32_t n_src, uint32_t n_dst) {
    const double scale = 1.0 / ((double)n_dst / (double)n_src);
    /* volatile: a fused multiply-subtract would round differently. */
    const volatile double pos = ((double)d + 0.5) * scale;
    float f = (float)(pos - 0.5);
    uint32_t i = (uint32_t)f;           /* n_dst <= n_src: f >= 0 */

    f -= (float)i;
    if (i >= n_src - 1U) {
        i = n_src - 1U;
        f = 0.0f;
    }
    c->i0 = (uint16_t)i;
    c->i1 = (uint16_t)(i + 1U < n_src ? i + 1U : i);
    c->w0 = (int16_t)lrintf((1.0f - f) * 2048.0f);
    c->w1 = (int16_t)lrintf(f * 2048.0f);
}

int edge_resize_ok(const edge_rect_t *s, uint32_t src_side,
                   const edge_rect_t *d, uint32_t dst_side) {
    return s->w != 0U && s->h != 0U && d->w != 0U && d->h != 0U &&
           (uint32_t)s->x + s->w <= src_side &&
           (uint32_t)s->y + s->h <= src_side &&
           (uint32_t)d->x + d->w <= dst_side &&
           (uint32_t)d->y + d->h <= dst_side &&
           d->w <= s->w && d->h <= s->h &&
           d->w <= EDGE_RESIZE_MAX && d->h <= EDGE_RESIZE_MAX;
}

void edge_resize_table(int8_t q[256], float scale, int32_t zero_point) {
    for (int32_t p = 0; p < 256; ++p) {
        long v = lrintf((float)p / scale) + (long)zero_point;

        q[p] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
    }
}

static void rs_hpass(int16_t row[3][EDGE_RESIZE_MAX], const uint8_t *src,
                     uint32_t n) {
    for (uint32_t i = 0U; i < n; ++i) {
        const rs_coef_t c = rs_x[i];
        const uint8_t *a = src + 3U * c.i0;
        const uint8_t *b = src + 3U * c.i1;

        row[0][i] = (int16_t)((a[0] * c.w0 + b[0] * c.w1) >> 4);
        row[1][i] = (int16_t)((a[1] * c.w0 + b[1] * c.w1) >> 4);
        row[2][i] = (int16_t)((a[2] * c.w0 + b[2] * c.w1) >> 4);
    }
}

void edge_resize_run(const uint8_t *src, uint32_t src_side,
                     const edge_rect_t *s, int8_t *dst, uint32_t dst_side,
                     const edge_rect_t *d, const int8_t q[256]) {
    const uint32_t stride = 3U * src_side;
    const uint32_t plane = dst_side * dst_side;
    const uint8_t *top = src + (uint32_t)s->y * stride + 3U * s->x;
    uint32_t have[2] = {UINT32_MAX, UINT32_MAX};    /* source row in rs_row[] */

    memset(dst, q[EDGE_RESIZE_PAD], 3U * plane);
    dst += (uint32_t)d->y * dst_side + d->x;

    if (s->w == 2U * d->w && s->h == 2U * d->h) {
        for (uint32_t y = 0U; y < d->h; ++y, dst += dst_side) {
            const uint8_t *a = top + 2U * y * stride;
            const uint8_t *b = a + stride;

            for (uint32_t x = 0U; x < d->w; ++x, a += 6, b += 6) {
                for (uint32_t c = 0U; c < 3U; ++c) {
                    dst[c * plane + x] =
                        q[(a[c] + a[c + 3U] + b[c] + b[c + 3U] + 2U) >> 2];
                }
            }
        }
        return;
    }

    for (uint32_t x = 0U; x < d->w; ++x) {
        rs_coef(&rs_x[x], x, s->w, d->w);
    }
    for (uint32_t y = 0U; y < d->h; ++y, dst += dst_side) {
        rs_coef_t cy;
        uint32_t k0;
        uint32_t k1;

        rs_coef(&cy, y, s->h, d->h);
        /* Source row i lives in rs_row[i & 1]: neighbours never collide, and a
         * row the last output line used is not computed again. */
        k0 = cy.i0 & 1U;
        k1 = cy.i1 & 1U;
        if (have[k0] != cy.i0) {
            rs_hpass(rs_row[k0], top + (uint32_t)cy.i0 * stride, d->w);
            have[k0] = cy.i0;
        }
        if (have[k1] != cy.i1) {
            rs_hpass(rs_row[k1], top + (uint32_t)cy.i1 * stride, d->w);
            have[k1] = cy.i1;
        }
        for (uint32_t c = 0U; c < 3U; ++c) {
            const int16_t *a = rs_row[k0][c];
            const int16_t *b = rs_row[k1][c];
            int8_t *out = dst + c * plane;

            for (uint32_t x = 0U; x < d->w; ++x) {
                int32_t v = (((a[x] * cy.w0) >> 16) + ((b[x] * cy.w1) >> 16) +
                             2) >> 2;

                out[x] = q[v > 255 ? 255 : v];
            }
        }
    }
}
