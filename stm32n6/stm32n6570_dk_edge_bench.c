/* STM32N6570-DK pipeline bench application (edge_bench_plan.md, steps 2-3).
 *
 * The edge_detect pipeline without the display, with stage markers on two GPIO
 * pins for an external logic analyser (Analog Discovery 2):
 *
 *   capture (IMX335 -> DCMIPP Pipe1) -> preprocessing -> NPU run -> postprocessing
 *
 * No Pipe2, no LTDC, no display buffers, no overlay; the LCD controller is
 * held in reset and the backlight stays off. The camera and NPU code is shared
 * with edge_detect (edge_pipeline.c).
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
 *   B0 cycle start          period timer tick, before the Pipe1 snapshot is armed
 *   B1 capture done         the DCMIPP Pipe1 frame-complete event
 *   B2 preprocessing done   edge_prepare_input() returned, before the NPU run
 *   B3 NPU done             TIKU_EVENT_NPU_DONE, before the cache invalidate
 *   B4 postprocessing done  EDGE_EV_POST_DONE
 * P1 is high from B0 to B4. P2 is low at B0 and toggles at B1, B2, B3 and B4,
 * so a valid cycle has exactly four P2 edges inside the P1 pulse.
 *
 * Build: make BOARD=stm32n6570_dk TIKU_STM32N6_DK_EDGE_BENCH_ENABLE=1
 * (the Makefile also turns on TIKU_NPU_ENABLE for this app). */
#include "tiku.h"

#if defined(TIKU_APP_STM32N6570_DK_EDGE_BENCH)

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
 * any capture, so the round fails with a cycle timeout (error -6) and the
 * recovery to WAIT can be checked. 0 never forces. */
#ifndef EDGE_BENCH_FORCE_TIMEOUT_ROUND
#define EDGE_BENCH_FORCE_TIMEOUT_ROUND 0U
#endif

#define SETTLE_TICKS        TIKU_CLOCK_SECOND
#define CYCLE_TIMEOUT_TICKS TIKU_CLOCK_SECOND
#define NPU_TIMEOUT_TICKS   ((3U * TIKU_CLOCK_SECOND) / 2U)
#define TICKS_TO_MS(t)      (((unsigned long)(t) * 1000UL) / TIKU_CLOCK_SECOND)
#define PERIOD_TICKS        ((uint32_t)(((unsigned long)EDGE_BENCH_PERIOD_MS * \
                                         TIKU_CLOCK_SECOND) / 1000UL))

/* Stage markers. P2 is low whenever a cycle starts, so BENCH_MARK_STAGE()
 * gives rise, fall, rise, fall at B1..B4 (B4 is BENCH_MARK_END()). The port
 * writes are single BSRR stores; the high speed setting keeps the edges clean. */
#define BENCH_MARK_INIT()    do { \
    tiku_stm32n6_gpio_init_output(TIKU_BOARD_BENCH_P1_PORT, \
                                  TIKU_BOARD_BENCH_P1_PIN); \
    tiku_stm32n6_gpio_init_output(TIKU_BOARD_BENCH_P2_PORT, \
                                  TIKU_BOARD_BENCH_P2_PIN); \
    tiku_stm32n6_gpio_set_speed(TIKU_BOARD_BENCH_P1_PORT, \
                                TIKU_BOARD_BENCH_P1_PIN, 2U); \
    tiku_stm32n6_gpio_set_speed(TIKU_BOARD_BENCH_P2_PORT, \
                                TIKU_BOARD_BENCH_P2_PIN, 2U); \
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
#define BENCH_MARK_IDLE()    BENCH_MARK_END()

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

TIKU_PROCESS(edge_main_process, "N657 edge bench");
TIKU_PROCESS(edge_post_process, "N657 edge bench post");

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
    edge_dcmipp_stop(0);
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
static uint32_t stray;
static uint32_t ignored_trig;           /* cumulative since boot */
static uint32_t csi_errors;
static int last_tick_seen;
static int camera_on;
static unsigned long npu_min_x10;
static unsigned long npu_max_x10;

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
}

/* Power the module, program the sensor, start the receiver and the stream.
 * 0, or the step code (-2 sensor, -3 DCMIPP setup, -4 sensor start). */
static int bench_camera_up(void) {
    int rc;

    if (edge_sensor_init() != 0) {
        return -2;
    }
    rc = edge_dcmipp_start(NULL);              /* Pipe1 only (D2) */
    if (rc != 0) {
        return rc == -2 ? -4 : -3;
    }
    camera_on = 1;
    return 0;
}

static void bench_camera_down(void) {
    edge_sensor_stop();
    edge_dcmipp_stop(0);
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

/* Recoverable: the round is lost but the NPU and model are in a known state.
 * An NPU timeout or run failure leaves the NPU unknown, and a failed camera
 * start leaves the sensor unknown: those need a reload. */
static int bench_error_is_fatal(int err) {
    return !(err == -5 || err == -6 || err == -7 || err == -12);
}

TIKU_PROCESS_THREAD(edge_main_process, ev, data) {
    static tiku_clock_time_t t_tick;
    static uint32_t cyc_npu;
    static unsigned long cap_ms;
    static unsigned long prep_x10;
    static unsigned long npu_x10;
    static unsigned long post_x10;
    static unsigned long total_ms;
    struct tiku_timer *expired;

    TIKU_PROCESS_BEGIN();

    bstate = BENCH_WAIT;
    state = EDGE_STATE_IDLE;
    error = 0;
    round_no = 0U;
    npu_runs = 0U;
    ignored_trig = 0U;
    csi_errors = 0U;
    camera_on = 0;
    bench_round_reset();
    round_no = 0U;

    BENCH_MARK_INIT();
    /* LCD controller held in reset, panel dark (D8): the pads must not float. */
    TIKU_BOARD_LCD_INIT();

    /* The NPU's exec RAM is in the PSRAM, which the boot brings up. */
    if (!tiku_hspi_ready()) {
        TIKU_PRINTF("bench: hspi not ready, boot_status=%d\n",
                    (int)tiku_hspi_boot_status());
        error = -13;
    } else if (tiku_hspi_mmap_enable() != TIKU_HSPI_OK) {
        TIKU_PRINTF("bench: hspi window would not open\n");
        error = -13;
    } else if ((error = edge_npu_setup()) != 0) {
        /* error holds the step code */
    } else {
        /* Prove the camera once so a wiring or sensor fault shows at boot. */
        error = bench_camera_up();
    }
    if (error != 0) {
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

    /* TRIG idles low through its pull-down (the EXTI backend leaves PUPDR
     * alone); a rising edge starts a round. */
    tiku_stm32n6_gpio_set_pull(TIKU_BOARD_BENCH_TRIG_PORT,
                               TIKU_BOARD_BENCH_TRIG_PIN, 2U);
    if (tiku_gpio_irq_arch_enable(TIKU_BOARD_BENCH_TRIG_PORT,
                                  TIKU_BOARD_BENCH_TRIG_PIN,
                                  TIKU_GPIO_EDGE_RISING) != TIKU_GPIO_IRQ_OK) {
        TIKU_PRINTF("bench: fatal error=-14\n");
        edge_fail_safe();
        while (1) {
            TIKU_PROCESS_WAIT_EVENT_UNTIL(ev == TIKU_EVENT_TIMER);
            tiku_common_led2_toggle();
            tiku_timer_reset(&edge_timer);
        }
    }

    TIKU_PRINTF("bench: ready build=%s %s nn=%u runs=%u period_ms=%u "
                "keep_stream=%u pipe2=0\n", __DATE__, __TIME__,
                (unsigned)edge_nn_size(), (unsigned)EDGE_BENCH_RUNS,
                (unsigned)EDGE_BENCH_PERIOD_MS,
                (unsigned)EDGE_BENCH_KEEP_STREAMING);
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
                    if (error == 0) {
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
                TIKU_PRINTF("bench: round=%u start\n", (unsigned)round_no);
                bstate = BENCH_ROUND;
                tiku_timer_set_event(&edge_timer, PERIOD_TICKS);
            } else if (ev == TIKU_DCMIPP_EVENT_ID) {
                int code = 0;

                if (edge_dcmipp_event(data, &csi_errors, &code) < 0) {
                    TIKU_PRINTF("bench: bus/overrun error %d\n", code);
                    error = -7;
                }
            }
        } else if (ev == TIKU_EVENT_TIMER) {
            expired = tiku_event_timer(ev, data);

            if (expired == &edge_timer) {
                t_tick = tiku_clock_time();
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
                    if (edge_arm_nn() != 0) {
                        TIKU_PRINTF("bench: arm failed at tick %u\n",
                                    (unsigned)tick);
                        error = -5;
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
                error = -6;
            } else if (expired == &edge_cycle_timer &&
                       state == EDGE_STATE_INFERRING) {
                TIKU_PRINTF("bench: NPU timeout at tick %u\n", (unsigned)tick);
                error = -9;
            } else if (expired == &edge_cycle_timer &&
                       state == EDGE_STATE_POSTPROCESSING) {
                TIKU_PRINTF("bench: post timeout at tick %u\n",
                            (unsigned)tick);
                error = -12;
            }
        } else if (ev == TIKU_DCMIPP_EVENT_ID) {
            int code = 0;
            int r = edge_dcmipp_event(data, &csi_errors, &code);

            if (r < 0) {
                TIKU_PRINTF("bench: bus/overrun error %d\n", code);
                error = -7;
            } else if (r > 0) {
                if (state != EDGE_STATE_CAPTURING || r != (int)GOT_NN ||
                    got != 0U) {
                    ++stray;
                } else {
                    uint32_t c0;
                    uint32_t c1;
                    int rc;

                    BENCH_MARK_STAGE();                         /* B1 */
                    got = GOT_NN;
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
                        error = -10;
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
                error = -11;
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
                    error = -15;
                }
            }
        } else if (ev == EDGE_EV_POST_DONE &&
                   state == EDGE_STATE_POSTPROCESSING) {
            int i;
            int top = -1;

            BENCH_MARK_END();                                   /* B4 */
            tiku_timer_stop(&edge_cycle_timer);
            total_ms = TICKS_TO_MS(tiku_clock_time() - t_tick);
            post_x10 = edge_cycles_to_ms10(edge_post_result.cycles);
            state = EDGE_STATE_IDLE;
            ++cycles_done;
            for (i = 0; i < edge_post_result.count; ++i) {
                if (top < 0 ||
                    edge_post_result.det[i].score >
                        edge_post_result.det[top].score) {
                    top = i;
                }
            }
            /* After B4: the UART time is outside the timed span. */
            TIKU_PRINTF("bench: cycle=%u cap_ms=%lu prep_ms=%lu.%lu "
                        "npu_ms=%lu.%lu post_ms=%lu.%lu total_ms=%lu "
                        "dets=%d top=%d:%d\n", (unsigned)cycles_done, cap_ms,
                        prep_x10 / 10UL, prep_x10 % 10UL,
                        npu_x10 / 10UL, npu_x10 % 10UL,
                        post_x10 / 10UL, post_x10 % 10UL, total_ms,
                        edge_post_result.count,
                        top < 0 ? -1 : (int)edge_post_result.det[top].cls,
                        top < 0 ? 0 :
                        (int)(edge_post_result.det[top].score * 100.0f +
                              0.5f));
        }

        if (error != 0) {
            int err = error;

            error = 0;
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
                        "npu_ms_max=%lu.%lu\n", (unsigned)round_no,
                        (unsigned)cycles_done, (unsigned)skipped,
                        (unsigned)stray, (unsigned)ignored_trig,
                        (unsigned)npu_runs,
                        npu_min_x10 / 10UL, npu_min_x10 % 10UL,
                        npu_max_x10 / 10UL, npu_max_x10 % 10UL);
            bench_csi_print();
        }
    }

    TIKU_PROCESS_END();
}

TIKU_AUTOSTART_PROCESSES(&edge_main_process, &edge_post_process);

#endif /* TIKU_APP_STM32N6570_DK_EDGE_BENCH */
