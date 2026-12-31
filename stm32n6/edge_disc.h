/* edge_disc.h: the random discriminator shared by the harness and the edge
 * bench's offload variant: r uniform in [min, max), z = (r >= thr), u from
 * Marsaglia's xorshift32 seeded with seed, or from the TRNG when the seed is
 * 0 (the caller initialises the TRNG).
 *
 * The host's reference (host/src/tikuharness/disc.py) matches r bit for bit
 * because the compiler fuses the multiply-add into one vfma.f32 (a single
 * rounding).  The expression in edge_disc_draw() must keep that form, and
 * the functions stay static inline so the draw compiles in the caller. */
#ifndef EDGE_DISC_H
#define EDGE_DISC_H

#include <stdint.h>

#include <arch/stm32n6/tiku_trng_arch.h>

/* Test hook: 1 makes every draw from the TRNG (seed 0) fail, to check what the
 * apps do then. */
#ifndef EDGE_DISC_TEST_FAIL
#define EDGE_DISC_TEST_FAIL 0
#endif

typedef struct {
    float    min;               /* r is drawn uniform in [min, max) */
    float    max;
    float    thr;               /* z = (r >= thr) */
    uint32_t seed;              /* xorshift32 seed; 0 = hardware TRNG */
    uint32_t state;             /* xorshift32 state */
} edge_disc_t;

/* Restart the sequence at the seed: the draws that follow are
 * disc.draws(seed, n, min, max, thr) on the host. */
static inline void edge_disc_reseed(edge_disc_t *d) {
    d->state = d->seed;
}

/* One draw into *r and *z.  Returns 0, or -1 if the TRNG fails (no draw,
 * *r and *z unchanged). */
static inline int edge_disc_draw(edge_disc_t *d, float *r, uint8_t *z) {
    uint32_t u;

    if (d->seed != 0U) {
        u = d->state;
        u ^= u << 13;
        u ^= u >> 17;
        u ^= u << 5;
        d->state = u;
    } else if (EDGE_DISC_TEST_FAIL ||
               tiku_trng_arch_read_u32(&u) != TIKU_TRNG_OK) {
        return -1;
    }
    *r = d->min + (d->max - d->min) * ((float)(u >> 8) * 0x1p-24f);
    *z = (*r >= d->thr) ? 1U : 0U;
    return 0;
}

#endif /* EDGE_DISC_H */
