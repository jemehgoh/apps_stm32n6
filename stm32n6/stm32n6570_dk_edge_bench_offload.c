/* STM32N6570-DK pipeline bench, offload variant (edge_bench_offload_plan.md).
 *
 * A copy of stm32n6570_dk_edge_bench.c (edge_bench_plan.md, steps 2-3), which
 * is left unchanged, with a second capture pipe, the random discriminator, a
 * UDP offload of the Pipe2 frame to the laptop and a third marker pin, P3
 * (PG2, see below). After B4 each cycle draws z and, when z = 1 or the build
 * forces it, sends the 640x640 frame (edge_offload.c); P3 marks that span.
 * The laptop then returns its detections, which become the cycle's final list
 * unless some step of the offload failed.
 *
 * The edge_detect pipeline without the display, with stage markers for an
 * external logic analyser (Analog Discovery 2):
 *
 *   capture (IMX335 -> DCMIPP Pipe1 + Pipe2) -> preprocessing -> NPU run
 *   -> postprocessing
 *
 * Each cycle arms the Pipe1 snapshot (the model input) and the Pipe2 snapshot
 * (640x640 RGB565, edge_pipe2_640_hooks, into the PSRAM frame slot) back to
 * back, so both capture the same sensor frame. The CSI interrupts are errors
 * only (EDGE_CSI_IRQ_ERRORS): no per-frame start/end events. No LTDC, no
 * display buffers, no overlay; the LCD controller is held in reset and the
 * backlight stays off. The camera and NPU code is shared with edge_detect
 * (edge_pipeline.c).
 *
 * The firmware is loaded once per session. After boot it waits for a rising
 * edge on TRIG (PE7, driven by the AD2), runs one round of EDGE_BENCH_RUNS
 * cycles and goes back to waiting:
 *
 *   WAIT   sensor off, TRIG armed (edges in other states: ignored_trig)
 *   SETTLE sensor restarted at the trigger, SETTLE_TICKS for the stream to settle
 *   ROUND  a kernel timer fires every EDGE_BENCH_PERIOD_MS, each tick one cycle
 *
 * A recoverable error (cycle or post timeout, arm failure, bus/overrun) fails
 * the round and returns to WAIT; anything else (NPU, camera start, hspi) is
 * fatal and needs a reload. The serial log contract is in edge_bench_plan.md.
 *
 * Boundaries (all marked in the main process):
 *   B0 cycle start          period timer tick, before the snapshots are armed
 *   B1 capture done         the later of the Pipe1 and Pipe2 frame-complete
 *                           events
 *   B2 preprocessing done   edge_prepare_input() returned, before the NPU run
 *   B3 NPU done             TIKU_EVENT_NPU_DONE, before the cache invalidate
 *   B4 postprocessing done  EDGE_EV_POST_DONE
 *   B5 offload start        right after B4, before the discriminator draw
 *   B6 offload done         after the laptop's reply (or the draw alone),
 *                           before the untimed wait for the laptop's
 *                           detections, CRC check, log line and RX drain
 * P1 is high from B0 to B4. P2 is low at B0 and toggles at B1, B2, B3 and B4,
 * so a valid cycle has exactly four P2 edges inside the P1 pulse: the
 * edge_bench pattern. P3 is high from B5 to B6, outside the P1 pulse; a draw
 * alone (no send) is under a microsecond, too short for the AD2 to see.
 *
 * Completion is reported on serial: the cycle line comes after the laptop's
 * detections (or the time limit for them) if the frame was sent, else after
 * the draw. So the round's done line follows the last cycle's detections.
 *
 * Ethernet comes up at boot (autonegotiation blocks for seconds) and stays up
 * between rounds. The discriminator restarts at its seed at every round start,
 * so each round's z sequence is disc.draws(seed, n) on the host.
 *
 * Build: make BOARD=stm32n6570_dk TIKU_STM32N6_DK_EDGE_BENCH_OFFLOAD_ENABLE=1
 * (the Makefile also turns on TIKU_NPU_ENABLE for this app). */
#include "tiku.h"

#if defined(TIKU_APP_STM32N6570_DK_EDGE_BENCH_OFFLOAD)

#include <string.h>

#include <interfaces/npu/tiku_npu.h>
#include <kernel/timers/tiku_cycles.h>

#include <arch/stm32n6/tiku_cache_arch.h>
#include <arch/stm32n6/tiku_cpu_common.h>
#include <arch/stm32n6/tiku_dcmipp_arch.h>
#include <arch/stm32n6/tiku_device_select.h>
#include <arch/stm32n6/tiku_gpio_arch.h>
#include <arch/stm32n6/tiku_gpio_irq_arch.h>
#include <hal/tiku_gpio_irq_hal.h>
#include <arch/stm32n6/tiku_hspi_arch.h>
#include <arch/stm32n6/tiku_npu_arch.h>
#include <arch/stm32n6/tiku_stm32n6_regs.h>
#include <arch/stm32n6/tiku_trng_arch.h>
#include "edge_disc.h"
#include "edge_offload.h"
#include "edge_postprocess.h"
#include "edge_pipeline.h"

#if !(TIKU_HAS_NPU + 0)
#error "edge_bench needs the NPU: build with TIKU_NPU_ENABLE=1"
#endif
#if !(TIKU_BOARD_HSPI_TIER + 0)
#error "edge_bench needs the PSRAM: the NPU exec RAM lives there"
#endif

/* Cycles per round and the period between cycle starts. The period must exceed
 * the slowest cycle, or a tick lands on a running cycle and is skipped. */
#ifndef EDGE_BENCH_RUNS
#define EDGE_BENCH_RUNS         100U
#endif
#ifndef EDGE_BENCH_PERIOD_MS
#define EDGE_BENCH_PERIOD_MS    1000U
#endif

/* 1 leaves the sensor streaming between rounds (more idle power, no restart
 * before each round); 0 stops it in WAIT and restarts it at the trigger (D3).
 * The settle wait stays either way. */
#ifndef EDGE_BENCH_KEEP_STREAMING
#define EDGE_BENCH_KEEP_STREAMING 0
#endif

/* Test hook: in this round number the capture timeout is one tick, shorter than
 * any capture, so the round fails with a cycle timeout
 * (BENCH_ERR_CAPTURE_TMO, -6) and the recovery to WAIT can be checked.
 * 0 never forces. */
#ifndef EDGE_BENCH_FORCE_TIMEOUT_ROUND
#define EDGE_BENCH_FORCE_TIMEOUT_ROUND 0U
#endif

/* The discriminator (edge_disc.h): r uniform in [MIN, MAX), z = (r >= THR),
 * xorshift32 from SEED, or the TRNG for SEED 0. The defaults are the
 * harness's. THR = MAX never sends (run N). Set at build time: the bench has
 * no CONFIG channel; the ready line echoes them. */
#ifndef EDGE_BENCH_DISC_MIN
#define EDGE_BENCH_DISC_MIN     0.0f
#endif
#ifndef EDGE_BENCH_DISC_MAX
#define EDGE_BENCH_DISC_MAX     1.0f
#endif
#ifndef EDGE_BENCH_DISC_THR
#define EDGE_BENCH_DISC_THR     0.5f
#endif
#ifndef EDGE_BENCH_DISC_SEED
#define EDGE_BENCH_DISC_SEED    1UL
#endif

/* 1 sends the frame after every cycle, whatever z says (run F). */
#ifndef EDGE_BENCH_OFFLOAD_FORCE
#define EDGE_BENCH_OFFLOAD_FORCE 0
#endif

/* Compression mode (edge_off_compress). Only none exists until harness O6. */
#ifndef EDGE_BENCH_OFF_MODE
#define EDGE_BENCH_OFF_MODE     EDGE_OFF_MODE_NONE
#endif
#if EDGE_BENCH_OFF_MODE != EDGE_OFF_MODE_NONE
#error "EDGE_BENCH_OFF_MODE: only mode none (0) is built until harness step O6"
#endif

#define SETTLE_TICKS        TIKU_CLOCK_SECOND
#define CYCLE_TIMEOUT_TICKS TIKU_CLOCK_SECOND
#define NPU_TIMEOUT_TICKS   ((3U * TIKU_CLOCK_SECOND) / 2U)
#define TICKS_TO_MS(t)      (((unsigned long)(t) * 1000UL) / TIKU_CLOCK_SECOND)
#define PERIOD_TICKS        ((uint32_t)(((unsigned long)EDGE_BENCH_PERIOD_MS * \
                                         TIKU_CLOCK_SECOND) / 1000UL))

/* The Pipe2 frame at the start of the PSRAM frame slot: an address, not a
 * static (the slot is outside the linker's view). The window is write-back
 * cached: bench_arm() invalidates it before the DCMIPP writes it. */
_Static_assert(EDGE_P2_BYTES <= TIKU_HSPI_FRAME_BYTES,
               "the Pipe2 frame exceeds the PSRAM frame slot");
_Static_assert(EDGE_P2_BYTES == 819200U,
               "the offloaded frame is 640x640 RGB565 (563 chunks)");
static uint16_t *const bench_p2_frame =
    (uint16_t *)((uintptr_t)TIKU_HSPI_MMAP_BASE + TIKU_HSPI_FRAME_ADDR);

/* P3 marks the discriminator + offload span (B5..B6, step F3). PG2 is ARDUINO
 * D11 (CN12 pin 4, next to TRIG/P1/P2 on D8-D10), wired to AD2 DIO3. It is a
 * 3.3 V digital pad (TT_a, as PA3) and not in the LTDC AF14 set, the ETH1
 * RGMII table (tiku_eth_arch.c; its PG3/PG4 neighbours are, but not on the
 * header) or the board header. UM3300 Table 24's "PG2 LCD_G1" is its known
 * row shift: LCD_G1 is PG1. PG2 also reaches STMod+ CN4 pin 2 only with the
 * SPI5 solder bridges on (default: UART2 PD5 there), so wire at D11. The pin
 * stays in this app, not the board header; override it with EXTRA_CFLAGS for
 * other wiring. */
#ifndef EDGE_BENCH_P3_PORT
#define EDGE_BENCH_P3_PORT      STM32N6_GPIO_PORT_G
#endif
#ifndef EDGE_BENCH_P3_PIN
#define EDGE_BENCH_P3_PIN       2U
#endif

#if (EDGE_BENCH_P3_PORT == TIKU_BOARD_BENCH_TRIG_PORT && EDGE_BENCH_P3_PIN == TIKU_BOARD_BENCH_TRIG_PIN) || \
    (EDGE_BENCH_P3_PORT == TIKU_BOARD_BENCH_P1_PORT   && EDGE_BENCH_P3_PIN == TIKU_BOARD_BENCH_P1_PIN)   || \
    (EDGE_BENCH_P3_PORT == TIKU_BOARD_BENCH_P2_PORT   && EDGE_BENCH_P3_PIN == TIKU_BOARD_BENCH_P2_PIN)
#error "P3 must be a fourth pin, not TRIG, P1 or P2"
#endif

/* 1: one 100 ms P3 pulse at boot, before the ready line, to prove the P3 ->
 * DIO3 wiring in WaveForms. Outside any round, so the bench ignores it. */
#ifndef EDGE_BENCH_P3_SELFTEST
#define EDGE_BENCH_P3_SELFTEST  0
#endif

/* Stage markers. P2 is low whenever a cycle starts, so BENCH_MARK_STAGE()
 * gives rise, fall, rise, fall at B1..B4 (B4 is BENCH_MARK_END()). The port
 * writes are single BSRR stores; the high speed setting keeps the edges clean.
 * P3 is set up here too and driven only by BENCH_MARK_OFF_START/END (F3). */
#define BENCH_MARK_INIT()    do { \
    tiku_stm32n6_gpio_init_output(TIKU_BOARD_BENCH_P1_PORT, \
                                  TIKU_BOARD_BENCH_P1_PIN); \
    tiku_stm32n6_gpio_init_output(TIKU_BOARD_BENCH_P2_PORT, \
                                  TIKU_BOARD_BENCH_P2_PIN); \
    tiku_stm32n6_gpio_init_output(EDGE_BENCH_P3_PORT, EDGE_BENCH_P3_PIN); \
    tiku_stm32n6_gpio_set_speed(TIKU_BOARD_BENCH_P1_PORT, \
                                TIKU_BOARD_BENCH_P1_PIN, 2U); \
    tiku_stm32n6_gpio_set_speed(TIKU_BOARD_BENCH_P2_PORT, \
                                TIKU_BOARD_BENCH_P2_PIN, 2U); \
    tiku_stm32n6_gpio_set_speed(EDGE_BENCH_P3_PORT, EDGE_BENCH_P3_PIN, 2U); \
} while (0)
#define BENCH_MARK_START()   tiku_stm32n6_gpio_set( \
    TIKU_BOARD_BENCH_P1_PORT, TIKU_BOARD_BENCH_P1_PIN, 1U)
#define BENCH_MARK_STAGE()   tiku_stm32n6_gpio_toggle( \
    TIKU_BOARD_BENCH_P2_PORT, TIKU_BOARD_BENCH_P2_PIN)
#define BENCH_MARK_END()     do { \
    tiku_stm32n6_gpio_set(TIKU_BOARD_BENCH_P1_PORT, \
                          TIKU_BOARD_BENCH_P1_PIN, 0U); \
    tiku_stm32n6_gpio_set(TIKU_BOARD_BENCH_P2_PORT, \
                          TIKU_BOARD_BENCH_P2_PIN, 0U); \
} while (0)
#define BENCH_MARK_OFF_START() tiku_stm32n6_gpio_set( \
    EDGE_BENCH_P3_PORT, EDGE_BENCH_P3_PIN, 1U)
#define BENCH_MARK_OFF_END()   tiku_stm32n6_gpio_set( \
    EDGE_BENCH_P3_PORT, EDGE_BENCH_P3_PIN, 0U)
#define BENCH_MARK_IDLE()    do { \
    BENCH_MARK_END(); \
    BENCH_MARK_OFF_END(); \
} while (0)

typedef enum {
    EDGE_STATE_IDLE = 0,
    EDGE_STATE_CAPTURING,
    EDGE_STATE_INFERRING,
    EDGE_STATE_POSTPROCESSING,
} edge_state_t;

/* TIKU_EVENT_USER + 1 is the DCMIPP event id. */
#define EDGE_EV_INFER_DONE  ((tiku_event_t)(TIKU_EVENT_USER + 0x10U))
#define EDGE_EV_POST_DONE   ((tiku_event_t)(TIKU_EVENT_USER + 0x11U))

static struct tiku_timer edge_timer;
static struct tiku_timer edge_cycle_timer;

TIKU_PROCESS(edge_main_process, "N657 edge bench offload");
TIKU_PROCESS(edge_post_process, "N657 edge bench offload post");

/* Hand-over between the two processes, as in edge_detect: edge_main posts
 * EDGE_EV_INFER_DONE once the output tensor is visible to the CPU; edge_post
 * fills edge_post_result and posts EDGE_EV_POST_DONE. Static, so no data is
 * copied in the event. */
static struct {
    int count;
    edge_det_t det[EDGE_MAX_DETS];
    uint32_t cycles;                    /* DWT cycles spent in edge_pp_run */
} edge_post_result;

/* Error path: markers low, everything off, then blink the status LED. */
static void edge_fail_safe(void) {
    BENCH_MARK_IDLE();
    edge_sensor_stop();
    edge_dcmipp_stop(1);
    edge_camera_power_off();
    tiku_timer_stop(&edge_timer);
    tiku_timer_stop(&edge_cycle_timer);
    tiku_common_led2_init();
    tiku_timer_set_event(&edge_timer, TIKU_CLOCK_SECOND / 2U);
}

/* Second process: postprocessing. Cooperative, so it runs to completion
 * before edge_main gets the CPU back. DCMIPP and timer events are broadcast to
 * every process, so anything but its own event is ignored.
 * The event data is edge_pp_input(); edge_main invalidated the output tensor
 * before posting. If the reply cannot be posted, edge_main's cycle timer
 * reports a post timeout. */
TIKU_PROCESS_THREAD(edge_post_process, ev, data) {
    static uint32_t c0;

    TIKU_PROCESS_BEGIN();

    while (1) {
        TIKU_PROCESS_WAIT_EVENT_UNTIL(ev == EDGE_EV_INFER_DONE);
        c0 = edge_cycles();
        edge_post_result.count =
            edge_pp_run((const edge_pp_input_t *)data, EDGE_SCORE_THR,
                        EDGE_NMS_IOU, edge_post_result.det, EDGE_MAX_DETS);
        edge_post_result.cycles = edge_cycles() - c0;
        if (!tiku_process_post(&edge_main_process, EDGE_EV_POST_DONE,
                               &edge_post_result)) {
            TIKU_PRINTF("bench: post-done event dropped\n");
        }
    }

    TIKU_PROCESS_END();
}

/* ------------------------------------------------------------------------- */
/* Round state                                                                */
/* ------------------------------------------------------------------------- */

typedef enum {
    BENCH_WAIT = 0,     /* sensor off, TRIG armed */
    BENCH_SETTLE,       /* sensor restarted, waiting SETTLE_TICKS */
    BENCH_ROUND,        /* cycles running */
} bench_state_t;

/* Boot and round errors, printed as error=<code>. The values are part of the
 * serial log contract (edge_bench_plan.md): do not renumber. `error` can also
 * hold edge_npu_setup()'s step codes (-20 .. -26), all fatal. */
enum {
    BENCH_OK               = 0,
    BENCH_ERR_SENSOR_INIT  = -2,
    BENCH_ERR_DCMIPP_SETUP = -3,
    BENCH_ERR_SENSOR_START = -4,
    BENCH_ERR_ARM          = -5,        /* recoverable */
    BENCH_ERR_CAPTURE_TMO  = -6,        /* recoverable */
    BENCH_ERR_BUS_OVERRUN  = -7,        /* recoverable */
    BENCH_ERR_NPU_TMO      = -9,
    BENCH_ERR_NPU_START    = -10,       /* edge_npu_run() refused */
    BENCH_ERR_NPU_RUN      = -11,       /* the run finished with an error */
    BENCH_ERR_POST_TMO     = -12,       /* recoverable */
    BENCH_ERR_HSPI         = -13,
    BENCH_ERR_TRIG_IRQ     = -14,
    BENCH_ERR_POST_EVENT   = -15,       /* infer-done event dropped */
    BENCH_ERR_TRNG         = -16,       /* recoverable */
};

/* File scope so the helpers below can reach them; only edge_main_process
 * writes them. */
static bench_state_t bstate;
static edge_state_t state;              /* cycle sub-state, valid in ROUND */
static int error;
static uint32_t round_no;               /* counts from 1 since boot */
static uint32_t tick;
static uint32_t cycles_done;
static uint32_t npu_runs;               /* cumulative since boot */
static uint32_t skipped;
static uint32_t got;
static uint32_t last_pipe;              /* GOT_* bit that completed last */
static uint32_t stray;
static uint32_t ignored_trig;           /* cumulative since boot */
static uint32_t csi_errors;
static int last_tick_seen;
static int camera_on;
static unsigned long npu_min_x10;
static unsigned long npu_max_x10;
static uint32_t sent_n;                 /* cycles that sent a frame          */
static uint32_t edge_final_n;           /* cycles whose final list is the laptop's */
static uint32_t overrun;                /* ticks handled more than a tick late */

/* The laptop's detections of the last sent frame, in frame pixels. AXISRAM1
 * is not zeroed at boot: only valid once a cycle has sent. */
static edge_off_dets_t bench_edge
    __attribute__((section(".axisram1"), aligned(64)));

/* The discriminator, from the EDGE_BENCH_DISC_* settings; reseeded at every
 * round start. */
static edge_disc_t bench_disc = {
    .min = EDGE_BENCH_DISC_MIN,
    .max = EDGE_BENCH_DISC_MAX,
    .thr = EDGE_BENCH_DISC_THR,
    .seed = EDGE_BENCH_DISC_SEED,
    .state = EDGE_BENCH_DISC_SEED,
};

/* A float's bits, so the log carries settings and r exactly. */
static unsigned long bench_f32_bits(float f) {
    uint32_t u;

    memcpy(&u, &f, sizeof u);
    return (unsigned long)u;
}

/* The index of the best box, or -1 for an empty list. */
static int bench_top(const edge_det_t *det, int n) {
    int top = -1;
    int i;

    for (i = 0; i < n; ++i) {
        if (top < 0 || det[i].score > det[top].score) {
            top = i;
        }
    }
    return top;
}

/* A score in whole percent. */
static int bench_pct(float score) {
    return (int)(score * 100.0f + 0.5f);
}

/* Hundredths of a microsecond, at the kernel's measured cycle rate. */
static unsigned long bench_cycles_to_us100(uint32_t cycles) {
    const uint32_t hz = tiku_cycles_hz();

    return hz == 0U ? 0UL :
           (unsigned long)(((uint64_t)cycles * 100000000ULL) / hz);
}

/* Hundredths of a millisecond, the same way. */
static unsigned long bench_cycles_to_ms100(uint32_t cycles) {
    const uint32_t hz = tiku_cycles_hz();

    return hz == 0U ? 0UL :
           (unsigned long)(((uint64_t)cycles * 100000ULL) / hz);
}

/* CSI error breakdown, cumulative since boot, for the `edge: csi_err` line.
 * By the bench state the event was handled in: WAIT holds the boot start/stop
 * and every round teardown, SETTLE the round's stream start, ROUND steady
 * streaming. By error code, and for D-PHY lane errors the CSI_SR1 flags seen
 * (OR-ed). */
#define BENCH_CSI_TYPES ((unsigned)DCMIPP_ERROR_CSI_DPHY_LANE + 1U)
static uint32_t csi_by_state[3];
static uint32_t csi_by_type[BENCH_CSI_TYPES];
static uint32_t csi_lane_flags;

static void bench_csi_account(tiku_event_data_t data) {
    tiku_dcmipp_event_t e;

    if (tiku_dcmipp_arch_event_from_data(data, &e) != TIKU_DCMIPP_OK ||
        e.type != DCMIPP_EVENT_ERROR ||
        e.error == DCMIPP_ERROR_AXI_TRANSFER ||
        e.error == DCMIPP_ERROR_PIPE_OVERRUN) {
        return;
    }
    ++csi_by_state[bstate];
    if ((unsigned)e.error < BENCH_CSI_TYPES) {
        ++csi_by_type[e.error];
    }
    if (e.error == DCMIPP_ERROR_CSI_DPHY_LANE) {
        csi_lane_flags |= e.raw_status;
    }
}

static void bench_csi_print(void) {
    unsigned i;

    TIKU_PRINTF("edge: csi_err=%u wait=%u settle=%u round=%u types=",
                (unsigned)csi_errors, (unsigned)csi_by_state[BENCH_WAIT],
                (unsigned)csi_by_state[BENCH_SETTLE],
                (unsigned)csi_by_state[BENCH_ROUND]);
    for (i = 0U; i < BENCH_CSI_TYPES; ++i) {
        if (csi_by_type[i] != 0U) {
            TIKU_PRINTF("%u:%u,", i, (unsigned)csi_by_type[i]);
        }
    }
    TIKU_PRINTF(" lane_flags=0x%08lx\n", (unsigned long)csi_lane_flags);
}

/* Per-round counters (npu_runs, ignored_trig and csi_errors stay cumulative). */
static void bench_round_reset(void) {
    ++round_no;
    tick = 0U;
    cycles_done = 0U;
    skipped = 0U;
    got = 0U;
    stray = 0U;
    last_tick_seen = 0;
    state = EDGE_STATE_IDLE;
    npu_min_x10 = 0xFFFFFFFFUL;
    npu_max_x10 = 0UL;
    sent_n = 0U;
    edge_final_n = 0U;
    overrun = 0U;
    /* Every round's z sequence starts at the seed, whatever ran before
     * (retried or reloaded rounds): the harness's reseed-on-CONFIG rule. */
    edge_disc_reseed(&bench_disc);
}

/* Power the module, program the sensor, start the receiver and the stream:
 * Pipe1 at the model's side and the coupled 640x640 Pipe2. The CSI
 * interrupts are errors only: per-frame events would be broadcast to every
 * process and queue up while the main process blocks (the offload send).
 * The prints are edge_dcmipp_start()'s plus a Pipe2 line.
 * BENCH_OK, or BENCH_ERR_SENSOR_INIT, _DCMIPP_SETUP or _SENSOR_START. */
static int bench_camera_up(void) {
    const uint32_t nn = edge_nn_size();
    int rc;

    if (edge_sensor_init() != 0) {
        return BENCH_ERR_SENSOR_INIT;
    }
    TIKU_PRINTF("edge: pipe1 crop=%u out=%ux%u ratio=%lu div=%lu pitch=%lu\n",
                (unsigned)NN_CROP_SIZE, (unsigned)nn, (unsigned)nn,
                (unsigned long)EDGE_NN_RATIO(nn), (unsigned long)EDGE_NN_DIV(nn),
                (unsigned long)(nn * NN_CHANNELS));
    TIKU_PRINTF("edge: pipe2 crop=%u out=%ux%u rgb565 ratio=%lu div=%lu "
                "pitch=%lu slot=0x%08lx\n", (unsigned)EDGE_P2_CROP_SIZE,
                (unsigned)EDGE_P2_W, (unsigned)EDGE_P2_H,
                (unsigned long)EDGE_P2_RATIO, (unsigned long)EDGE_P2_DIV,
                (unsigned long)EDGE_P2_PITCH,
                (unsigned long)(uintptr_t)bench_p2_frame);
    rc = edge_dcmipp_start_side(nn, &edge_pipe2_640_hooks,
                                EDGE_CSI_IRQ_ERRORS);
    if (rc != 0) {
        return rc == EDGE_DCMIPP_ERR_SENSOR_START ? BENCH_ERR_SENSOR_START
                                                  : BENCH_ERR_DCMIPP_SETUP;
    }
    /* Read back: what the ISP actually runs with. */
    TIKU_PRINTF("edge: isp blc=0x%08lx excr1=0x%08lx excr2=0x%08lx\n",
                (unsigned long)TIKU_REG32(STM32N6_DCMIPP_P1BLCCR),
                (unsigned long)TIKU_REG32(STM32N6_DCMIPP_P1EXCR1),
                (unsigned long)TIKU_REG32(STM32N6_DCMIPP_P1EXCR2));
    camera_on = 1;
    return BENCH_OK;
}

static void bench_camera_down(void) {
    edge_sensor_stop();
    edge_dcmipp_stop(1);
    edge_camera_power_off();
    camera_on = 0;
}

/* Back to the state WAIT expects: markers low, timers off, cycle state clear,
 * camera down unless it is meant to keep streaming. */
static void bench_round_teardown(int keep_camera) {
    BENCH_MARK_IDLE();
    tiku_timer_stop(&edge_timer);
    tiku_timer_stop(&edge_cycle_timer);
    state = EDGE_STATE_IDLE;
    got = 0U;
    if (camera_on && !keep_camera) {
        bench_camera_down();
    }
}

/* Arm both snapshots back to back: nothing between the two calls, so both
 * requests latch before the next frame start and both pipes complete on the
 * same sensor frame (as edge_detect's edge_arm()). BENCH_OK or
 * BENCH_ERR_ARM. */
static int bench_arm(void) {
    const tiku_dcmipp_plane_address_t out2 = {
        .plane = {(uintptr_t)bench_p2_frame, 0U, 0U},
        .count = 1U,
    };
    int rc1;
    int rc2;

    /* Drop any stale cache lines so they cannot be evicted over the frames the
     * DCMIPP writes (edge_arm_nn() does the same for the Pipe1 frame). */
    tiku_stm32n6_dcache_invalidate(bench_p2_frame, EDGE_P2_BYTES);
    rc1 = edge_arm_nn();
    rc2 = tiku_dcmipp_arch_pipe_start_capture(PIPE2, &out2, 0U,
                                              DCMIPP_CAPTURE_SNAPSHOT);
    return (rc1 == 0 && rc2 == TIKU_DCMIPP_OK) ? BENCH_OK : BENCH_ERR_ARM;
}

/* Recoverable: the round is lost but the NPU and model are in a known state
 * (BENCH_ERR_TRNG, from the discriminator, touches neither).
 * An NPU timeout or run failure leaves the NPU unknown, and a failed camera
 * start leaves the sensor unknown: those need a reload. */
static int bench_error_is_fatal(int err) {
    switch (err) {
    case BENCH_ERR_ARM:
    case BENCH_ERR_CAPTURE_TMO:
    case BENCH_ERR_BUS_OVERRUN:
    case BENCH_ERR_POST_TMO:
    case BENCH_ERR_TRNG:
        return 0;
    default:
        return 1;                       /* and edge_npu_setup()'s codes */
    }
}

TIKU_PROCESS_THREAD(edge_main_process, ev, data) {
    static tiku_clock_time_t t_tick;
    static uint32_t cyc_npu;
    static unsigned long cap_ms;
    static unsigned long prep_x10;
    static unsigned long npu_x10;
    static unsigned long post_x10;
    static unsigned long total_ms;
    static uint32_t late_ticks;
    struct tiku_timer *expired;

    TIKU_PROCESS_BEGIN();

    bstate = BENCH_WAIT;
    state = EDGE_STATE_IDLE;
    error = BENCH_OK;
    round_no = 0U;
    npu_runs = 0U;
    ignored_trig = 0U;
    csi_errors = 0U;
    camera_on = 0;
    bench_round_reset();
    round_no = 0U;

    BENCH_MARK_INIT();
    BENCH_MARK_IDLE();
#if EDGE_BENCH_P3_SELFTEST
    /* Wiring check (step F0): one 100 ms P3 pulse before anything else. */
    BENCH_MARK_OFF_START();
    tiku_timer_set_event(&edge_timer, TIKU_CLOCK_SECOND / 10U);
    TIKU_PROCESS_WAIT_EVENT_UNTIL(ev == TIKU_EVENT_TIMER &&
                                  tiku_event_timer(ev, data) == &edge_timer);
    BENCH_MARK_OFF_END();
    TIKU_PRINTF("bench: p3 selftest\n");
#endif
    /* LCD controller held in reset, panel dark (D8): the pads must not float. */
    TIKU_BOARD_LCD_INIT();

    /* The NPU's exec RAM is in the PSRAM, which the boot brings up. */
    if (!tiku_hspi_ready()) {
        TIKU_PRINTF("bench: hspi not ready, boot_status=%d\n",
                    (int)tiku_hspi_boot_status());
        error = BENCH_ERR_HSPI;
    } else if (tiku_hspi_mmap_enable() != TIKU_HSPI_OK) {
        TIKU_PRINTF("bench: hspi window would not open\n");
        error = BENCH_ERR_HSPI;
    } else if ((error = edge_npu_setup()) != 0) {
        /* error holds the step code */
    } else {
        /* Prove the camera once so a wiring or sensor fault shows at boot. */
        error = bench_camera_up();
    }
    if (error != BENCH_OK) {
        TIKU_PRINTF("bench: fatal error=%d\n", error);
        edge_fail_safe();
        while (1) {
            TIKU_PROCESS_WAIT_EVENT_UNTIL(ev == TIKU_EVENT_TIMER);
            tiku_common_led2_toggle();
            tiku_timer_reset(&edge_timer);
        }
    }
    if (!EDGE_BENCH_KEEP_STREAMING) {
        bench_camera_down();
    }

    /* The discriminator's TRNG (used with seed 0), then Ethernet: once, at
     * boot, since autonegotiation blocks for seconds. A link that is down is
     * not fatal: sends report NO_LINK and edge_off_idle() keeps retrying; the
     * host aborts on the eth line. */
    tiku_trng_arch_init();
    edge_off_init();
    {
        static const char *const speed_txt[] = {"10", "100", "1000"};
        int eth_rc;
        uint8_t eth_speed;

        if (edge_off_eth_state(&eth_rc, &eth_speed) == EDGE_OFF_ETH_UP) {
            TIKU_PRINTF("bench: eth link %s\n",
                        speed_txt[eth_speed <= 2U ? eth_speed : 0U]);
        } else {
            TIKU_PRINTF("bench: eth link down code=%d\n", eth_rc);
        }
    }

    /* TRIG idles low through its pull-down (the EXTI backend leaves PUPDR
     * alone); a rising edge starts a round. */
    tiku_stm32n6_gpio_set_pull(TIKU_BOARD_BENCH_TRIG_PORT,
                               TIKU_BOARD_BENCH_TRIG_PIN, 2U);
    if (tiku_gpio_irq_arch_enable(TIKU_BOARD_BENCH_TRIG_PORT,
                                  TIKU_BOARD_BENCH_TRIG_PIN,
                                  TIKU_GPIO_EDGE_RISING) != TIKU_GPIO_IRQ_OK) {
        TIKU_PRINTF("bench: fatal error=%d\n", BENCH_ERR_TRIG_IRQ);
        edge_fail_safe();
        while (1) {
            TIKU_PROCESS_WAIT_EVENT_UNTIL(ev == TIKU_EVENT_TIMER);
            tiku_common_led2_toggle();
            tiku_timer_reset(&edge_timer);
        }
    }

    TIKU_PRINTF("bench: ready build=%s %s nn=%u runs=%u period_ms=%u "
                "keep_stream=%u pipe2=1 offload=1 disc_min=0x%08lx "
                "disc_max=0x%08lx disc_thr=0x%08lx disc_seed=%lu force=%u "
                "mode=%u p3=%c%u results=1\n", __DATE__, __TIME__,
                (unsigned)edge_nn_size(), (unsigned)EDGE_BENCH_RUNS,
                (unsigned)EDGE_BENCH_PERIOD_MS,
                (unsigned)EDGE_BENCH_KEEP_STREAMING,
                bench_f32_bits(bench_disc.min), bench_f32_bits(bench_disc.max),
                bench_f32_bits(bench_disc.thr),
                (unsigned long)bench_disc.seed,
                (unsigned)(EDGE_BENCH_OFFLOAD_FORCE != 0),
                (unsigned)EDGE_BENCH_OFF_MODE,
                (char)('A' + EDGE_BENCH_P3_PORT),
                (unsigned)EDGE_BENCH_P3_PIN);
    TIKU_PRINTF("edge: cpu cycles per ms=%lu\n",
                (unsigned long)(tiku_cycles_hz() / 1000U));

    while (1) {
        TIKU_PROCESS_WAIT_EVENT();

        if (ev == TIKU_DCMIPP_EVENT_ID) {
            bench_csi_account(data);
        }

        if (ev == TIKU_EVENT_GPIO) {
            uint32_t pk = tiku_event_u32(ev, data);

            if (TIKU_GPIO_IRQ_PORT(pk) == TIKU_BOARD_BENCH_TRIG_PORT &&
                TIKU_GPIO_IRQ_PIN(pk) == TIKU_BOARD_BENCH_TRIG_PIN) {
                if (bstate != BENCH_WAIT) {
                    ++ignored_trig;
                } else {
                    if (round_no == 0U) {
                        bench_csi_print();      /* the boot start and stop */
                    }
                    bench_round_reset();
                    bstate = BENCH_SETTLE;
                    if (!camera_on) {
                        error = bench_camera_up();
                    }
                    if (error == BENCH_OK) {
                        tiku_timer_set_event(&edge_timer, SETTLE_TICKS);
                    }
                }
            }
        } else if (bstate == BENCH_WAIT) {
            /* Nothing runs between rounds. A streaming sensor
             * (EDGE_BENCH_KEEP_STREAMING) still produces DCMIPP events;
             * they are drained and dropped. */
            if (ev == TIKU_DCMIPP_EVENT_ID) {
                int code;

                (void)edge_dcmipp_event(data, &csi_errors, &code);
            }
        } else if (bstate == BENCH_SETTLE) {
            if (ev == TIKU_EVENT_TIMER &&
                tiku_event_timer(ev, data) == &edge_timer) {
                /* Untimed: learn the laptop's MAC from the hellos that
                 * queued up in WAIT, so a send can start at cycle 1. */
                edge_off_idle();
                TIKU_PRINTF("bench: round=%u start\n", (unsigned)round_no);
                bstate = BENCH_ROUND;
                tiku_timer_set_event(&edge_timer, PERIOD_TICKS);
            } else if (ev == TIKU_DCMIPP_EVENT_ID) {
                int code = 0;

                if (edge_dcmipp_event(data, &csi_errors, &code) < 0) {
                    TIKU_PRINTF("bench: bus/overrun error %d\n", code);
                    error = BENCH_ERR_BUS_OVERRUN;
                }
            }
        } else if (ev == TIKU_EVENT_TIMER) {
            expired = tiku_event_timer(ev, data);

            if (expired == &edge_timer) {
                t_tick = tiku_clock_time();
                /* A tick that expired during a blocking send is handled
                 * afterwards, when the cycle is already IDLE: it starts
                 * late instead of being skipped. Count it. */
                late_ticks = (uint32_t)(t_tick -
                    tiku_timer_expiration_time(&edge_timer));
                if (late_ticks > 1U) {
                    ++overrun;
                }
                ++tick;
                if (tick < EDGE_BENCH_RUNS) {
                    /* Re-arm from the previous expiry: no drift. */
                    tiku_timer_reset(&edge_timer);
                } else {
                    last_tick_seen = 1;
                }

                if (state != EDGE_STATE_IDLE) {
                    ++skipped;
                    TIKU_PRINTF("bench: tick=%u skipped (cycle still "
                                "running)\n", (unsigned)tick);
                } else {
                    got = 0U;
                    BENCH_MARK_START();                         /* B0 */
                    error = bench_arm();
                    if (error != BENCH_OK) {
                        TIKU_PRINTF("bench: arm failed at tick %u\n",
                                    (unsigned)tick);
                    } else {
                        state = EDGE_STATE_CAPTURING;
                        tiku_timer_set_event(&edge_cycle_timer,
                            round_no == EDGE_BENCH_FORCE_TIMEOUT_ROUND ?
                            1U : CYCLE_TIMEOUT_TICKS);
                    }
                }
            } else if (expired == &edge_cycle_timer &&
                       state == EDGE_STATE_CAPTURING) {
                TIKU_PRINTF("bench: cycle timeout at tick %u, got=0x%x\n",
                            (unsigned)tick, (unsigned)got);
                error = BENCH_ERR_CAPTURE_TMO;
            } else if (expired == &edge_cycle_timer &&
                       state == EDGE_STATE_INFERRING) {
                TIKU_PRINTF("bench: NPU timeout at tick %u\n", (unsigned)tick);
                error = BENCH_ERR_NPU_TMO;
            } else if (expired == &edge_cycle_timer &&
                       state == EDGE_STATE_POSTPROCESSING) {
                TIKU_PRINTF("bench: post timeout at tick %u\n",
                            (unsigned)tick);
                error = BENCH_ERR_POST_TMO;
            }
        } else if (ev == TIKU_DCMIPP_EVENT_ID) {
            int code = 0;
            int r = edge_dcmipp_event(data, &csi_errors, &code);

            if (r < 0) {
                TIKU_PRINTF("bench: bus/overrun error %d\n", code);
                error = BENCH_ERR_BUS_OVERRUN;
            } else if (r > 0) {
                if (state != EDGE_STATE_CAPTURING ||
                    (got & (uint32_t)r) != 0U) {
                    ++stray;
                } else {
                    got |= (uint32_t)r;
                    last_pipe = (uint32_t)r;
                }
                if (state == EDGE_STATE_CAPTURING &&
                    got == (GOT_NN | GOT_DISP)) {
                    uint32_t c0;
                    uint32_t c1;
                    int rc;

                    BENCH_MARK_STAGE();                         /* B1 */
                    tiku_timer_stop(&edge_cycle_timer);
                    cap_ms = TICKS_TO_MS(tiku_clock_time() - t_tick);

                    /* Inference on the Pipe1 frame. */
                    c0 = edge_cycles();
                    edge_prepare_input();
                    c1 = edge_cycles();
                    BENCH_MARK_STAGE();                         /* B2 */
                    prep_x10 = edge_cycles_to_ms10(c1 - c0);
                    cyc_npu = edge_cycles();
                    rc = edge_npu_run();
                    if (rc != TIKU_NPU_OK) {
                        TIKU_PRINTF("bench: npu run rc=%d at tick %u\n", rc,
                                    (unsigned)tick);
                        error = BENCH_ERR_NPU_START;
                    } else {
                        state = EDGE_STATE_INFERRING;
                        tiku_timer_set_event(&edge_cycle_timer,
                                             NPU_TIMEOUT_TICKS);
                    }
                }
            }
        } else if (ev == TIKU_EVENT_NPU_DONE &&
                   state == EDGE_STATE_INFERRING &&
                   tiku_event_npu_model(ev, data) == edge_pipeline_model()) {
            int model_err;

            BENCH_MARK_STAGE();                                 /* B3 */
            model_err = tiku_npu_model_last_error(edge_pipeline_model());
            npu_x10 = edge_cycles_to_ms10(edge_cycles() - cyc_npu);
            tiku_timer_stop(&edge_cycle_timer);
            ++npu_runs;
            if (model_err != TIKU_NPU_OK) {
                TIKU_PRINTF("bench: npu run failed, last_error=%d\n",
                            model_err);
                error = BENCH_ERR_NPU_RUN;
            } else {
                if (npu_x10 < npu_min_x10) {
                    npu_min_x10 = npu_x10;
                }
                if (npu_x10 > npu_max_x10) {
                    npu_max_x10 = npu_x10;
                }
                /* The NPU wrote the output tensor behind the cache. */
                tiku_stm32n6_dcache_invalidate(edge_nn_info()->out_buf[0],
                                               edge_nn_info()->out_bytes[0]);
                state = EDGE_STATE_POSTPROCESSING;
                tiku_timer_set_event(&edge_cycle_timer, CYCLE_TIMEOUT_TICKS);
                if (!tiku_process_post(&edge_post_process, EDGE_EV_INFER_DONE,
                                       edge_pp_input())) {
                    TIKU_PRINTF("bench: infer-done event dropped\n");
                    error = BENCH_ERR_POST_EVENT;
                }
            }
        } else if (ev == EDGE_EV_POST_DONE &&
                   state == EDGE_STATE_POSTPROCESSING) {
            int top;
            int edge_top = -1;
            edge_off_result_t res;
            const void *msg = NULL;
            uint32_t len = 0U;
            uint32_t msg_id = 0U;
            uint32_t c5;
            uint32_t c_disc;
            uint32_t c6;
            uint16_t off_status = 0U;
            float r = 0.0f;
            uint8_t z = 0U;
            uint8_t sent = 0U;
            uint8_t edge_final = 0U;
            uint32_t result_us = 0U;
            uint32_t infer_us = 0U;
            unsigned n_edge = 0U;
            int disc_rc;

            BENCH_MARK_END();                                   /* B4 */
            tiku_timer_stop(&edge_cycle_timer);
            total_ms = TICKS_TO_MS(tiku_clock_time() - t_tick);
            post_x10 = edge_cycles_to_ms10(edge_post_result.cycles);
            state = EDGE_STATE_IDLE;
            ++cycles_done;
            top = bench_top(edge_post_result.det, edge_post_result.count);

            /* B5..B6: the discriminator and, when it says so (or the build
             * forces it), the send. P3 marks the span; nothing else runs in
             * it. */
            memset(&res, 0, sizeof res);
            BENCH_MARK_OFF_START();                             /* B5 */
            c5 = edge_cycles();
            disc_rc = edge_disc_draw(&bench_disc, &r, &z);
            c_disc = edge_cycles();
            if (disc_rc == 0 && (z != 0U || EDGE_BENCH_OFFLOAD_FORCE)) {
                off_status = edge_off_ready();
                if (off_status == 0U &&
                    edge_off_compress(EDGE_BENCH_OFF_MODE, bench_p2_frame,
                                      EDGE_P2_BYTES, &msg, &len) != 0) {
                    off_status = EDGE_OFF_STATUS_NOT_IMPL;
                }
                if (off_status == 0U) {
                    /* Unique per session; the host decodes it back. */
                    msg_id = (round_no << 20) | cycles_done;
                    edge_off_send_for_result(msg_id, msg, len, &res);
                    off_status = res.status;
                    sent = 1U;
                }
            }
            c6 = edge_cycles();
            BENCH_MARK_OFF_END();                               /* B6 */

            /* Untimed from here. The laptop's detections come first: they may
             * be waiting in the RX ring, and result_us counts from the reply.
             * They are final only if every step was good, the CRC of the frame
             * included; else the boxes may describe a damaged picture. */
            if (sent) {
                ++sent_n;
                edge_off_wait_result(&bench_edge);
                off_status |= bench_edge.status;
                if (edge_off_verify() < 0) {
                    off_status |= EDGE_OFF_STATUS_BAD_REPLY;
                }
                result_us = bench_edge.wait_us;
                infer_us = bench_edge.infer_us;
                if (off_status == 0U) {
                    edge_final = 1U;
                    ++edge_final_n;
                    n_edge = bench_edge.n;
                    edge_top = bench_top(bench_edge.det, (int)n_edge);
                }
            }
            if (disc_rc != 0) {
                TIKU_PRINTF("bench: trng failed at tick %u\n",
                            (unsigned)tick);
                error = BENCH_ERR_TRNG;
            }
            TIKU_PRINTF("bench: cycle=%u cap_ms=%lu prep_ms=%lu.%lu "
                        "npu_ms=%lu.%lu post_ms=%lu.%lu total_ms=%lu "
                        "dets=%d top=%d:%d last=%s z=%u r=0x%08lx sent=%u "
                        "msg_id=%lu off_status=0x%02x chunks=%u send_us=%lu "
                        "wait_us=%lu off_ms=%lu.%02lu disc_us=%lu.%02lu "
                        "late_ms=%lu result_us=%lu infer_us=%lu n_edge=%u "
                        "edge_top=%d:%d final=%s\n", (unsigned)cycles_done,
                        cap_ms,
                        prep_x10 / 10UL, prep_x10 % 10UL,
                        npu_x10 / 10UL, npu_x10 % 10UL,
                        post_x10 / 10UL, post_x10 % 10UL, total_ms,
                        edge_post_result.count,
                        top < 0 ? -1 : (int)edge_post_result.det[top].cls,
                        top < 0 ? 0 :
                        bench_pct(edge_post_result.det[top].score),
                        last_pipe == GOT_DISP ? "p2" : "nn",
                        (unsigned)z, bench_f32_bits(r), (unsigned)sent,
                        (unsigned long)msg_id, (unsigned)off_status,
                        (unsigned)res.chunks, (unsigned long)res.send_us,
                        (unsigned long)res.wait_us,
                        bench_cycles_to_ms100(c6 - c5) / 100UL,
                        bench_cycles_to_ms100(c6 - c5) % 100UL,
                        bench_cycles_to_us100(c_disc - c5) / 100UL,
                        bench_cycles_to_us100(c_disc - c5) % 100UL,
                        TICKS_TO_MS(late_ticks),
                        (unsigned long)result_us, (unsigned long)infer_us,
                        n_edge,
                        edge_top < 0 ? -1 : (int)bench_edge.det[edge_top].cls,
                        edge_top < 0 ? 0 :
                        bench_pct(bench_edge.det[edge_top].score),
                        edge_final ? "edge" : "n6");
            /* Link retry, then the frames that arrived meanwhile. */
            edge_off_idle();
        }

        if (error != BENCH_OK) {
            int err = error;

            error = BENCH_OK;
            if (bstate != BENCH_WAIT) {
                TIKU_PRINTF("bench: round=%u failed error=%d\n",
                            (unsigned)round_no, err);
            }
            if (bench_error_is_fatal(err)) {
                TIKU_PRINTF("bench: fatal error=%d\n", err);
                edge_fail_safe();
                camera_on = 0;
                while (1) {
                    TIKU_PROCESS_WAIT_EVENT_UNTIL(ev == TIKU_EVENT_TIMER);
                    tiku_common_led2_toggle();
                    tiku_timer_reset(&edge_timer);
                }
            }
            /* Recoverable: the camera is torn down even when it was meant
             * to keep streaming, so the next round restarts it. */
            bench_round_teardown(0);
            bstate = BENCH_WAIT;
            bench_csi_print();
        } else if (bstate == BENCH_ROUND && last_tick_seen &&
                   state == EDGE_STATE_IDLE) {
            bench_round_teardown(EDGE_BENCH_KEEP_STREAMING);
            bstate = BENCH_WAIT;
            TIKU_PRINTF("bench: round=%u done cycles=%u skipped=%u stray=%u "
                        "ignored_trig=%u npu_runs=%u npu_ms_min=%lu.%lu "
                        "npu_ms_max=%lu.%lu sent=%u overrun=%u "
                        "edge_final=%u\n",
                        (unsigned)round_no,
                        (unsigned)cycles_done, (unsigned)skipped,
                        (unsigned)stray, (unsigned)ignored_trig,
                        (unsigned)npu_runs,
                        npu_min_x10 / 10UL, npu_min_x10 % 10UL,
                        npu_max_x10 / 10UL, npu_max_x10 % 10UL,
                        (unsigned)sent_n, (unsigned)overrun,
                        (unsigned)edge_final_n);
            bench_csi_print();
        }
    }

    TIKU_PROCESS_END();
}

TIKU_AUTOSTART_PROCESSES(&edge_main_process, &edge_post_process);

#endif /* TIKU_APP_STM32N6570_DK_EDGE_BENCH_OFFLOAD */
