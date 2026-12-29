/* edge_resize.h: shrink the image area of a letterboxed RGB888 frame into a
 * model's planar int8 input.  No hardware dependency; the host's
 * tikuharness/resize.py is the bit-exact reference. */
#ifndef EDGE_RESIZE_H
#define EDGE_RESIZE_H

#include <stdint.h>

/* Largest side of the destination rectangle. */
#define EDGE_RESIZE_MAX     640U
/* Pixel value around the image area. */
#define EDGE_RESIZE_PAD     114U

typedef struct {
    uint16_t x, y, w, h;
} edge_rect_t;

/* 1 if s lies inside a src_side square, d inside a dst_side square, neither
 * is empty and d is no larger than s in either direction. */
int edge_resize_ok(const edge_rect_t *s, uint32_t src_side,
                   const edge_rect_t *d, uint32_t dst_side);

/* q[p] = clamp(round(p / scale) + zero_point, -128, 127) for p = 0..255. */
void edge_resize_table(int8_t q[256], float scale, int32_t zero_point);

/* Resize rectangle s of the src_side x src_side RGB888 frame src into
 * rectangle d of dst (dst_side x dst_side, planes R, G, B), fill the rest with
 * EDGE_RESIZE_PAD, and map every value through q.  The rectangles must pass
 * edge_resize_ok().  The result equals OpenCV's INTER_LINEAR for uint8.  Uses
 * static work buffers: not reentrant. */
void edge_resize_run(const uint8_t *src, uint32_t src_side,
                     const edge_rect_t *s, int8_t *dst, uint32_t dst_side,
                     const edge_rect_t *d, const int8_t q[256]);

#endif /* EDGE_RESIZE_H */
