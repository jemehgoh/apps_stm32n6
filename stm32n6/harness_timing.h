/* harness_timing.h: the harness's timed regions and its timing_t mapping.
 *
 * The kernel profiler (kernel/timers/tiku_prof.h) does the measuring; this
 * header only names the harness's regions and turns one tiku_prof snapshot
 * into the wire timing_t (harness_protocol.md section 8).  It is a header so
 * the tests repo can check the mapping on hardware (TEST_harness_timing). */
#ifndef HARNESS_TIMING_H
#define HARNESS_TIMING_H

#include <stdint.h>
#include <string.h>

#include <kernel/timers/tiku_prof.h>

#include "harness_proto.h"

/* The NPU driver times REGION_NPU itself; the harness times the others.  The
 * region number is the index into timing_t.cyc[] and the bit in valid. */
enum {
    HS_REGION_NPU  = TIKU_PROF_REGION_NPU,
    HS_REGION_NMS  = TIKU_PROF_REGION_APP_FIRST,
    HS_REGION_FEAT,
    HS_REGION_DISC,
    HS_REGION_CROP,
    HS_REGION_COMP,             /* offload variant: frame compression */
    HS_REGION_OFFLOAD           /* offload variant: send and peer reply */
};

_Static_assert(HS_REGION_NPU == 0 && HS_REGION_NMS == 1,
               "timing_t.cyc[0] is REGION_NPU and cyc[1] REGION_NMS");
_Static_assert(HS_REGION_OFFLOAD + 1 == PROF_N_REGIONS,
               "one timing_t.cyc[] slot per harness region");
_Static_assert(PROF_N_REGIONS <= TIKU_PROF_MAX_REGIONS,
               "the kernel profiler has a slot for every harness region");

/* Fill the wire timing_t from one snapshot.  tim_npu and tim_hz carry the
 * reference timer (LPTIM1 on the DK); irq_npu counts unexpected interrupts
 * only, and means something only when HELLO.build_flags has
 * BUILD_FLAG_IRQ_COUNTED.  npu_hz is the caller's: the profiler has none. */
static inline void hs_timing_fill(timing_t *out,
                                  const tiku_prof_snapshot_t *s,
                                  uint32_t npu_hz)
{
    memset(out, 0, sizeof *out);
    out->cpu_hz = s->cpu_hz;
    out->npu_hz = npu_hz;
    for (unsigned r = 0u; r < PROF_N_REGIONS; r++) {
        out->cyc[r] = s->cyc[r];
    }
    out->tim_npu = s->ref_npu;
    out->tim_hz = s->ref_hz;
    out->irq_npu = s->irq_npu;
    out->valid = (uint16_t)(s->valid & ((1u << PROF_N_REGIONS) - 1u));
}

#endif /* HARNESS_TIMING_H */
