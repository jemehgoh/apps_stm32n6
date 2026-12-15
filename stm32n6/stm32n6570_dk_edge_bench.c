/* STM32N6570-DK pipeline bench application (edge_bench_plan.md, step 2).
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
 * A kernel timer fires every EDGE_BENCH_PERIOD_MS; each tick starts one cycle,
 * EDGE_BENCH_RUNS ticks in total, then the sensor and the NPU are shut down.
 * This step is one-shot: the trigger-driven WAIT/ROUND machine is step 3.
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

/* Step 3 experiment: run the stop / power-off / init / start / cycles
 * sequence this many times in one boot, to prove the sensor and DCMIPP can be
 * restarted. 1 is the normal one-shot run. Removed once the WAIT/ROUND
 * machine replaces it. */
#ifndef EDGE_BENCH_RESTART_PASSES
#define EDGE_BENCH_RESTART_PASSES 1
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

TIKU_PROCESS_THREAD(edge_main_process, ev, data) {
    static edge_state_t state;
    static int error;
    static uint32_t tick;
    static uint32_t cycles_done;
    static uint32_t npu_runs;
    static uint32_t skipped;
    static uint32_t got;
    static uint32_t stray;
    static uint32_t csi_errors;
    static int last_tick_seen;
    static int finished;
    static int pass;
    static tiku_clock_time_t t_tick;
    static uint32_t cyc_npu;
    static unsigned long cap_ms;
    static unsigned long prep_x10;
    static unsigned long npu_x10;
    static unsigned long post_x10;
    static unsigned long npu_min_x10;
    static unsigned long npu_max_x10;
    static unsigned long total_ms;
    struct tiku_timer *expired;

    TIKU_PROCESS_BEGIN();
    (void)data;

    state = EDGE_STATE_IDLE;
    error = 0;
    tick = 0U;
    cycles_done = 0U;
    npu_runs = 0U;
    skipped = 0U;
    got = 0U;
    stray = 0U;
    csi_errors = 0U;
    last_tick_seen = 0;
    finished = 0;
    npu_min_x10 = 0xFFFFFFFFUL;
    npu_max_x10 = 0UL;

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
    } else if (edge_sensor_init() != 0) {
        error = -2;
    } else {
        /* Pipe1 only: no Pipe2 hooks (plan decision D2). */
        error = edge_dcmipp_start(NULL);
        if (error != 0) {
            error = error == -2 ? -4 : -3;
        }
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

    TIKU_PRINTF("bench: ready build=%s %s nn=%u runs=%u period_ms=%u "
                "keep_stream=0 pipe2=0\n", __DATE__, __TIME__,
                (unsigned)NN_W, (unsigned)EDGE_BENCH_RUNS,
                (unsigned)EDGE_BENCH_PERIOD_MS);

    pass = 1;
    for (;;) {
    /* Let the stream settle with the events being consumed. */
    tiku_timer_set_event(&edge_timer, SETTLE_TICKS);
    do {
        TIKU_PROCESS_WAIT_EVENT();
    } while (ev != TIKU_EVENT_TIMER);
    TIKU_PRINTF("bench: round=%d start\n", pass);

    tiku_timer_set_event(&edge_timer, PERIOD_TICKS);

    while (!finished) {
        TIKU_PROCESS_WAIT_EVENT();

        if (ev == TIKU_EVENT_TIMER) {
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
                                             CYCLE_TIMEOUT_TICKS);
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
            TIKU_PRINTF("bench: round=%d failed error=%d\n", pass, error);
            edge_fail_safe();
            while (1) {
                TIKU_PROCESS_WAIT_EVENT_UNTIL(ev == TIKU_EVENT_TIMER);
                tiku_common_led2_toggle();
                tiku_timer_reset(&edge_timer);
            }
        }

        if (last_tick_seen && state == EDGE_STATE_IDLE) {
            finished = 1;
        }
    }

    if (pass >= EDGE_BENCH_RESTART_PASSES) {
        break;
    }
    /* Restart experiment: tear the camera down fully, bring it back up. */
    TIKU_PRINTF("bench: round=%d done cycles=%u skipped=%u stray=%u\n", pass,
                (unsigned)cycles_done, (unsigned)skipped, (unsigned)stray);
    BENCH_MARK_IDLE();
    tiku_timer_stop(&edge_timer);
    tiku_timer_stop(&edge_cycle_timer);
    edge_sensor_stop();
    edge_dcmipp_stop(0);
    edge_camera_power_off();
    ++pass;
    tick = 0U;
    cycles_done = 0U;
    skipped = 0U;
    stray = 0U;
    got = 0U;
    last_tick_seen = 0;
    finished = 0;
    state = EDGE_STATE_IDLE;
    if (edge_sensor_init() != 0) {
        error = -2;
    } else {
        error = edge_dcmipp_start(NULL);
        if (error != 0) {
            error = error == -2 ? -4 : -3;
        }
    }
    if (error != 0) {
        TIKU_PRINTF("bench: restart failed error=%d\n", error);
        edge_fail_safe();
        while (1) {
            TIKU_PROCESS_WAIT_EVENT_UNTIL(ev == TIKU_EVENT_TIMER);
            tiku_common_led2_toggle();
            tiku_timer_reset(&edge_timer);
        }
    }
    TIKU_PRINTF("bench: restart ok, pass=%d\n", pass);
    }

    /* One-shot run complete: markers low, stop the sensor and the capture
     * hardware, release the model and power the NPU down. */
    BENCH_MARK_IDLE();
    tiku_timer_stop(&edge_timer);
    tiku_timer_stop(&edge_cycle_timer);
    edge_sensor_stop();
    edge_dcmipp_stop(0);
    edge_camera_power_off();
    {
        int unload_rc = tiku_npu_model_unload(edge_pipeline_model());
        int shutdown_rc = tiku_npu_shutdown();

        TIKU_PRINTF("bench: round=%d done cycles=%u skipped=%u stray=%u "
                    "ignored_trig=0 npu_runs=%u npu_ms_min=%lu.%lu "
                    "npu_ms_max=%lu.%lu\n", pass, (unsigned)cycles_done,
                    (unsigned)skipped, (unsigned)stray, (unsigned)npu_runs,
                    npu_min_x10 / 10UL, npu_min_x10 % 10UL,
                    npu_max_x10 / 10UL, npu_max_x10 % 10UL);
        TIKU_PRINTF("edge: csi_err=%u unload=%d shutdown=%d\n",
                    (unsigned)csi_errors, unload_rc, shutdown_rc);
    }

    while (1) {
        TIKU_PROCESS_WAIT_EVENT();
    }

    TIKU_PROCESS_END();
}

TIKU_AUTOSTART_PROCESSES(&edge_main_process, &edge_post_process);

#endif /* TIKU_APP_STM32N6570_DK_EDGE_BENCH */
