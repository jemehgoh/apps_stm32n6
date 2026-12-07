/* STM32N6570-DK edge detection application, stage M3: timer-driven capture and
 * display (no inference yet).
 *
 * IMX335 (CSI-2) -> ISP demosaic -> two pipes captured together as snapshots:
 *   Pipe1: centre 1536x1536 crop, 8x downsize, 192x192 RGB888 -> nn_in (the
 *          future Neural-ART input);
 *   Pipe2: centre 1944x1944 crop, 3.04x downsize, 640x640 RGB565 -> a display
 *          buffer, shown on LTDC layer 1 as a 640x480 window of the frame.
 * A kernel timer fires every EDGE_PERIOD_S seconds; each tick starts one capture
 * cycle, EDGE_RUN_COUNT ticks in total. When the last cycle is done the sensor
 * and the DCMIPP are stopped and the last frame is left on the panel. The run is
 * one-shot.
 *
 * Stage M4 adds Neural-ART inference on the Pipe1 frame after every capture:
 * IDLE -> CAPTURING -> INFERRING -> IDLE. The model is the ST relocatable
 * network in the OSPI slot; its output tensors are logged (min/max/checksum),
 * not decoded yet.
 *
 * Stage M4b: the model is the 80-class COCO st_yolodv2milli, one int8 output
 * [1,756,85].  The person-model decoder in edge_postprocess.c does not apply
 * to it, so the post process reports no detections until M5 replaces it.
 *
 * Stage M4c: two 640x640 display buffers, A and B, in the XSPI1 PSRAM frame
 * slot (the boot brings the PSRAM up). Pipe2 always writes the back buffer;
 * after postprocessing the LTDC is switched to it at the next vertical blank,
 * so the panel never shows a frame while it is being written. The NN input
 * stays in AXISRAM1, outside the NPU's reserved AXI SRAM window.
 *
 * Stage M5: edge_post_process decodes the [1,756,85] output (YOLOX flat grid,
 * 80 COCO classes, per-class NMS at IoU 0.65, edge_postprocess.c) and the
 * cycle log lists each detection with its label, in model pixels and in the
 * 640x640 frame. EDGE_DUMP_RAW=1 dumps input, raw output and the detections
 * on two cycles for the offline check (tools/npu/edge_coco_check.py).
 *
 * The ISP also gets a black level and fixed white-balance gains (EDGE_ISP_WB,
 * see the comment at EDGE_WB_R_Q7).
 *
 * Sensor and DCMIPP bring-up follow the verified sequence of the dual-pipe test
 * (tests/tiku_stm32n6_dk_dcmipp_dual_pipe.c); the LTDC panel setup follows the
 * camera preview app.
 *
 * Build: make BOARD=stm32n6570_dk TIKU_STM32N6_DK_EDGE_DETECT_ENABLE=1
 * (the Makefile also turns on TIKU_NPU_ENABLE for this app). */
#include "tiku.h"

#if defined(TIKU_APP_STM32N6570_DK_EDGE_DETECT)

#include <string.h>

#include <drivers/stm32n6/imx335/tiku_stm32n6570_imx335.h>

#include <interfaces/npu/tiku_npu.h>

#include <arch/stm32n6/tiku_cache_arch.h>
#include <arch/stm32n6/tiku_cpu_common.h>
#include <arch/stm32n6/tiku_dcmipp_arch.h>
#include <arch/stm32n6/tiku_device_select.h>
#include <arch/stm32n6/tiku_gpio_arch.h>
#include <arch/stm32n6/tiku_hspi_arch.h>
#include <arch/stm32n6/tiku_i2c_arch.h>
#include <arch/stm32n6/tiku_ltdc_arch.h>
#include <arch/stm32n6/tiku_npu_arch.h>
#include <arch/stm32n6/tiku_stm32n6_regs.h>
#include "edge_postprocess.h"

#if !(TIKU_HAS_NPU + 0)
#error "The edge detection app needs TIKU_NPU_ENABLE=1"
#endif
#if !(TIKU_BOARD_HSPI_TIER + 0)
#error "The edge detection app needs TIKU_BOARD_HSPI_TIER=1 (boot-time PSRAM)"
#endif

#ifndef EDGE_RUN_COUNT
#define EDGE_RUN_COUNT      15U
#endif
#ifndef EDGE_PERIOD_S
#define EDGE_PERIOD_S       2U
#endif

/* IMX335 profile is 2592x1944. */
#define SENSOR_WIDTH        2592U
#define SENSOR_HEIGHT       1944U

/* Pipe2: display stream. */
#define DISP_CROP_SIZE      1944U
#define DISP_CROP_X         ((SENSOR_WIDTH - DISP_CROP_SIZE) / 2U)
#define DISP_CROP_Y         0U
#define DISP_W              640U
#define DISP_H              640U
#define DISP_PIXELS         (DISP_W * DISP_H)
#define DISP_PITCH          (DISP_W * 2U) /* RGB565 */
#define DISP_BYTES          (DISP_PITCH * DISP_H)
/* ratio = ceil(8192 * (src - 1) / dst), divider = ceil(1024 * dst / src). */
#define DISP_RATIO          ((8192U * (DISP_CROP_SIZE - 1U) + DISP_W - 1U) / \
                             DISP_W)
#define DISP_DIV            ((1024U * DISP_W + DISP_CROP_SIZE - 1U) / \
                             DISP_CROP_SIZE)

/* Pipe1: model input. 1536 is the largest centre crop whose downsize to 192
 * stays within the pipe's 8x limit. */
#define NN_CROP_SIZE        1536U
#define NN_CROP_X           ((SENSOR_WIDTH - NN_CROP_SIZE) / 2U)
#define NN_CROP_Y           ((SENSOR_HEIGHT - NN_CROP_SIZE) / 2U)
#define NN_W                192U
#define NN_H                192U
#define NN_PITCH            (NN_W * 3U) /* RGB888 */
#define NN_BYTES            (NN_PITCH * NN_H)
#define NN_RATIO            ((8192U * (NN_CROP_SIZE - 1U) + NN_W - 1U) / NN_W)
#define NN_DIV              ((1024U * NN_W + NN_CROP_SIZE - 1U) / NN_CROP_SIZE)

/* LTDC: RK050HR18 panel, 800x480, 4/4/4 porches, active-low syncs, inverted
 * pixel clock, 25 MHz typical (ST BSP stm32n6570_discovery_lcd.c, rk050hr18.h).
 * The layer shows a 640x480 window of the 640x640 frame: centred horizontally
 * on the panel, and vertically the middle 480 lines of the frame. */
#define PANEL_WIDTH         800U
#define PANEL_HEIGHT        480U
#define PANEL_PIXEL_CLOCK_HZ       25000000UL
#define PANEL_PIXEL_CLOCK_MIN_HZ   24000000UL
#define PANEL_PIXEL_CLOCK_MAX_HZ   26000000UL
#define WINDOW_TOP_LINE     ((DISP_H - PANEL_HEIGHT) / 2U)

#define SETTLE_TICKS        TIKU_CLOCK_SECOND
#define CYCLE_TIMEOUT_TICKS TIKU_CLOCK_SECOND
#define NPU_TIMEOUT_TICKS   ((3U * TIKU_CLOCK_SECOND) / 2U)
/* Channel order of the model input. Pipe1 writes the three bytes of a pixel in
 * one fixed order; set to 1 if the model expects the opposite one. */
#ifndef EDGE_NN_SWAP_RB
#define EDGE_NN_SWAP_RB     0
#endif
#define NN_CHANNELS         3U

/* ISP black level and white balance (shared ISP: both pipes, so the NN input
 * and the panel). Without them the frames are green (channel means R 38,
 * G 64, B 44) on a ~12 pedestal, and person scores drop. Fixed gains, no
 * auto white balance; in 1/128 (Q7), < 4.0.
 *
 * EDGE_WB_R/G/B are the gains for the R, G, B bytes of the NN input (the
 * order the model is fed and the dumps show). The ISP's own red gain lands in
 * the NN's B byte and its blue gain in the NN's R byte (measured 2026-12-06:
 * raising P1EXCR1 red made the dumped frame bluer), so the macros are written
 * crosswise below. The Pipe1 frame is in the order the model wants (step 5:
 * RGB beats swapped), so only the gain fields are swapped, not the data.
 * Values: a white wall in two dumps, unclipped pixels, pedestal removed
 * (NN-R x2.23 / x2.49, NN-B x1.68 / x1.63; the mean of the two is used).
 *
 * Register encoding (P1EXCRx): gain = MULT / 128 * 2^SHF, as ST's ISP
 * middleware uses it; P1BLCCR: 8-bit black value per channel + enable. */
#ifndef EDGE_ISP_WB
#define EDGE_ISP_WB         1
#endif
#ifndef EDGE_ISP_BLACK
#define EDGE_ISP_BLACK      12U
#endif
#ifndef EDGE_WB_R_Q7
#define EDGE_WB_R_Q7        302U    /* x2.36 */
#endif
#ifndef EDGE_WB_G_Q7
#define EDGE_WB_G_Q7        128U    /* x1.00 */
#endif
#ifndef EDGE_WB_B_Q7
#define EDGE_WB_B_Q7        212U    /* x1.66 */
#endif
#define EDGE_EXCR_SHF(g)    ((g) > 510U ? 2U : ((g) > 255U ? 1U : 0U))
#define EDGE_EXCR_MULT(g)   ((((g) + (1U << EDGE_EXCR_SHF(g)) / 2U) >> \
                              EDGE_EXCR_SHF(g)) > 255U ? 255U : \
                             (((g) + (1U << EDGE_EXCR_SHF(g)) / 2U) >> \
                              EDGE_EXCR_SHF(g)))
#define EDGE_EXCR_FIELD(g, shf_pos, mult_pos) \
    ((EDGE_EXCR_SHF(g) << (shf_pos)) | (EDGE_EXCR_MULT(g) << (mult_pos)))
_Static_assert(EDGE_WB_R_Q7 < 1020U && EDGE_WB_G_Q7 < 1020U &&
               EDGE_WB_B_Q7 < 1020U, "white-balance gains must be < 4.0");
_Static_assert(EDGE_ISP_BLACK <= 255U, "black level is 8 bits");
/* COCO model output: one row per grid cell (24x24 + 12x12 + 6x6), 85 channels
 * per row (tx, ty, tw, th, obj, 80 classes). */
#define EDGE_OUT_ROWS       756U
#define EDGE_OUT_COLS       85U
#define TICKS_TO_MS(t)      (((unsigned long)(t) * 1000UL) / TIKU_CLOCK_SECOND)

/* Corrected single-bit ECC errors are harmless; the other CSI errors are
 * counted and reported. */
#define CSI_FRAME_IT0       (STM32N6_CSI_IT_SOF0 | STM32N6_CSI_IT_EOF0)
#define CSI_ERROR_IT0       (STM32N6_CSI_IT_SYNCERR | STM32N6_CSI_IT_WDERR | \
                             STM32N6_CSI_IT_SPKTERR | STM32N6_CSI_IT_IDERR | \
                             STM32N6_CSI_IT_ECCERR | STM32N6_CSI_IT_CRCERR | \
                             STM32N6_CSI_IT_CCFIFOF)
#define CSI_BENIGN_IT0      STM32N6_CSI_IT_CECCERR
#define CSI_LANE_IT1        STM32N6_CSI_IER1_ALL
#define CSI_ALL_IT0         (CSI_FRAME_IT0 | CSI_ERROR_IT0 | CSI_BENIGN_IT0)

/* Display buffers A and B: addresses in the PSRAM frame slot, not statics (the
 * slot is outside the linker's view, like the XSPI2 NOR window). The window is
 * write-back cached: clean after CPU writes before the LTDC scans, invalidate
 * after a DCMIPP write before the CPU reads. The slot is not zeroed at boot.
 * The app never calls tiku_hspi_mmap_disable(): the LTDC keeps scanning the
 * slot after the run, and its reads would stall while the window is down. */
#define EDGE_PS_ADDR(off)   ((uintptr_t)TIKU_HSPI_MMAP_BASE + \
                             TIKU_HSPI_FRAME_ADDR + (off))
#define EDGE_DISP_A_OFF     0UL
#define EDGE_DISP_B_OFF     ((unsigned long)DISP_BYTES)
_Static_assert(2UL * DISP_BYTES <= TIKU_HSPI_FRAME_BYTES,
               "display A/B exceed the PSRAM frame slot");
_Static_assert((DISP_BYTES % 64UL) == 0UL,
               "display buffers must stay 64-byte aligned");

static uint16_t *const edge_disp_buf[2] = {
    (uint16_t *)EDGE_PS_ADDR(EDGE_DISP_A_OFF),
    (uint16_t *)EDGE_PS_ADDR(EDGE_DISP_B_OFF),
};
static uint8_t edge_front;              /* on screen; the back is edge_front ^ 1 */

/* AXISRAM1, outside the NPU's reserved AXI SRAM window (see the linker script):
 * the Pipe1 frame the CPU converts into the NN input. */
static uint8_t edge_nn_in[NN_BYTES]
    __attribute__((section(".axisram1"), aligned(64)));

typedef enum {
    EDGE_STATE_IDLE = 0,
    EDGE_STATE_CAPTURING,
    EDGE_STATE_INFERRING,
    EDGE_STATE_POSTPROCESSING,
} edge_state_t;

/* TIKU_EVENT_USER + 1 is the DCMIPP event id. */
#define EDGE_EV_INFER_DONE  ((tiku_event_t)(TIKU_EVENT_USER + 0x10U))
#define EDGE_EV_POST_DONE   ((tiku_event_t)(TIKU_EVENT_USER + 0x11U))

#define EDGE_MAX_DETS       EDGE_PP_MAX_OUT
/* Detections printed per cycle. */
#define EDGE_LOG_DETS       8
/* 0.50, above the decoder's 0.40 default: at 0.40 the M6 runs drew one-off
 * boxes on empty areas (a 0.48 "chair" on nothing) and low-confidence
 * near-class guesses (bins as "cup" at 0.42-0.53). */
#ifndef EDGE_SCORE_THR
#define EDGE_SCORE_THR      0.50f
#endif
#ifndef EDGE_NMS_IOU
#define EDGE_NMS_IOU        EDGE_PP_IOU_THR
#endif

#define GOT_NN              0x1U
#define GOT_DISP            0x2U

static tiku_ltdc_handle_t edge_ltdc;
static struct tiku_timer edge_timer;
static struct tiku_timer edge_cycle_timer;
static volatile tiku_ltdc_error_flags_t edge_ltdc_errors;
static volatile uint32_t edge_fuif;     /* LTDC FIFO underruns */
static volatile uint32_t edge_terr;     /* LTDC transfer errors */
static uint8_t edge_sensor_streaming;
static uint8_t edge_display_enabled;

TIKU_PROCESS(edge_main_process, "N657 edge detect");
TIKU_PROCESS(edge_post_process, "N657 edge post");

/* Hand-over between the two processes: edge_main posts EDGE_EV_INFER_DONE once
 * the output tensor is visible to the CPU; edge_post fills edge_post_result and
 * posts EDGE_EV_POST_DONE. It is static, so no data is copied in the event. */
static struct {
    int count;
    edge_det_t det[EDGE_MAX_DETS];
    uint32_t cycles;                    /* DWT cycles spent in edge_pp_run */
} edge_post_result;

/* Decoder input, filled once in edge_npu_setup(): the model-owned output
 * buffer with its quantisation. Posted with EDGE_EV_INFER_DONE. */
static edge_pp_input_t edge_pp_in;

static void edge_ltdc_error(tiku_ltdc_handle_t *handle,
                            tiku_ltdc_error_flags_t errors) {
    (void)handle;
    edge_ltdc_errors |= errors;
    if ((errors & TIKU_LTDC_ERROR_FIFO_UNDERRUN) != 0UL) {
        edge_fuif++;
    }
    if ((errors & TIKU_LTDC_ERROR_TRANSFER) != 0UL) {
        edge_terr++;
    }
}

/* The LTDC driver leaves its error interrupts masked in the NVIC; enable them
 * so every underrun and transfer error reaches edge_ltdc_error(). */
static void edge_ltdc_irqs_on(void) {
    TIKU_REG32(STM32N6_NVIC_ISER(STM32N6_IRQ_LTDC_LO_ERR / 32U)) =
        1UL << (STM32N6_IRQ_LTDC_LO_ERR % 32U);
    TIKU_REG32(STM32N6_NVIC_ISER(STM32N6_IRQ_LTDC_UP_ERR / 32U)) =
        1UL << (STM32N6_IRQ_LTDC_UP_ERR % 32U);
}

static void edge_ltdc_irqs_off(void) {
    TIKU_REG32(STM32N6_NVIC_ICER(STM32N6_IRQ_LTDC_LO_ERR / 32U)) =
        1UL << (STM32N6_IRQ_LTDC_LO_ERR % 32U);
    TIKU_REG32(STM32N6_NVIC_ICER(STM32N6_IRQ_LTDC_UP_ERR / 32U)) =
        1UL << (STM32N6_IRQ_LTDC_UP_ERR % 32U);
}

static void edge_lcd_enable(void) {
    TIKU_BOARD_LCD_RESET_RELEASE();
    tiku_cpu_stm32n6_delay_ms(20U);
    TIKU_BOARD_LCD_ENABLE();
    tiku_cpu_stm32n6_delay_ms(20U);
    TIKU_BOARD_LCD_BACKLIGHT_ON();
    edge_display_enabled = 1U;
}

static void edge_outputs_off(void) {
    TIKU_BOARD_LCD_BACKLIGHT_OFF();
    TIKU_BOARD_LCD_DISABLE();
    TIKU_BOARD_LCD_RESET_ASSERT();
    edge_display_enabled = 0U;
}

/* Stop the sensor and the capture hardware. The LTDC and the panel are left
 * alone: the last frame stays up. */
static void edge_capture_stop(void) {
    if (edge_sensor_streaming != 0U) {
        (void)tiku_stm32n6570_imx335_stop();
        edge_sensor_streaming = 0U;
    }
    (void)tiku_dcmipp_arch_disable_input();
    (void)tiku_dcmipp_arch_pipe_disable(PIPE1);
    (void)tiku_dcmipp_arch_pipe_disable(PIPE2);
    (void)tiku_dcmipp_arch_csi_interrupt_disable(CSI_ALL_IT0, CSI_LANE_IT1);
    TIKU_BOARD_CAMERA_RESET_ASSERT();
    TIKU_BOARD_CAMERA_DISABLE();
    tiku_i2c_close();
}

/* Error path: everything off, then blink the status LED. The LTDC layer stops
 * first so nothing keeps reading the PSRAM frame slot; the PSRAM window itself
 * is left open (see EDGE_PS_ADDR). */
static void edge_fail_safe(void) {
    edge_ltdc_irqs_off();
    (void)tiku_ltdc_stop(&edge_ltdc);
    edge_outputs_off();
    edge_capture_stop();
    tiku_timer_stop(&edge_timer);
    tiku_timer_stop(&edge_cycle_timer);
    tiku_common_led2_init();
    tiku_timer_set_event(&edge_timer, TIKU_CLOCK_SECOND / 2U);
}

/* Power the module and program the sensor, leaving it in standby. */
static int edge_sensor_init(void) {
    const tiku_i2c_config_t i2c = {
        .speed = TIKU_I2C_SPEED_STANDARD,
    };

    /* PC8 (camera reset) and the I2C pads sit in the VDDIO4 pad bank, which
     * reads 0 and drives nothing until its supply is declared valid. */
    TIKU_REG32(STM32N6_PWR_SVMCR1) |= STM32N6_PWR_SVMCR1_VDDIO4SV;
    tiku_cpu_stm32n6_delay_ms(1U);

    /* ST's BSP_CAMERA_HwReset edge order: PC8 low, PD2 low, PC8 high, PD2
     * high, 100 ms apart. PC8 must rise before PD2. */
    TIKU_BOARD_CAMERA_INIT();
    tiku_cpu_stm32n6_delay_ms(100U);
    TIKU_BOARD_CAMERA_RESET_RELEASE();      /* PC8 high */
    tiku_cpu_stm32n6_delay_ms(100U);
    TIKU_BOARD_CAMERA_ENABLE();             /* PD2 high */
    tiku_cpu_stm32n6_delay_ms(100U);

    if (tiku_i2c_init(&i2c) != TIKU_I2C_OK ||
        tiku_stm32n6570_imx335_init() != TIKU_IMX335_OK) {
        return -1;
    }
    return 0;
}

/* DK RGB, sync, and pixel-clock pins; AF14 selects LTDC. This is the AF14 set
 * from ST's BSP (stm32n6570_discovery_lcd.c, port index A=0). PG13 is the
 * panel's DE input, which the BSP drives high as a plain output. */
static void edge_ltdc_pins_init(void) {
    static const uint8_t pins[][2] = {
        {0U, 0U}, {0U, 1U}, {0U, 2U}, {0U, 7U}, {0U, 8U}, {0U, 15U},
        {1U, 2U}, {1U, 4U}, {1U, 11U}, {1U, 12U}, {1U, 13U}, {1U, 14U},
        {1U, 15U}, {3U, 8U}, {3U, 9U}, {3U, 15U}, {4U, 11U},
        {6U, 0U}, {6U, 1U}, {6U, 6U}, {6U, 8U}, {6U, 11U}, {6U, 12U},
        {7U, 3U}, {7U, 4U}, {7U, 6U},
    };
    uint32_t i;

    for (i = 0U; i < sizeof(pins) / sizeof(pins[0]); ++i) {
        tiku_stm32n6_gpio_init_alt(pins[i][0], pins[i][1], 14U);
    }
    tiku_stm32n6_gpio_init_output(STM32N6_GPIO_PORT_G, 13U);
    tiku_stm32n6_gpio_set(STM32N6_GPIO_PORT_G, 13U, 1U);
}

/* Address of the visible window inside a display buffer. */
static uintptr_t edge_window_address(const uint16_t *buffer) {
    return (uintptr_t)buffer + (uintptr_t)WINDOW_TOP_LINE * DISP_PITCH;
}

static int edge_ltdc_start(void) {
    const tiku_ltdc_clock_config_t clock = {
        .pixel_clock_hz = PANEL_PIXEL_CLOCK_HZ,
    };
    const tiku_ltdc_global_config_t global = {
        .active_width = PANEL_WIDTH,
        .active_height = PANEL_HEIGHT,
        .hsync_width = 4U,
        .h_back_porch = 4U,
        .h_front_porch = 4U,
        .vsync_height = 4U,
        .v_back_porch = 4U,
        .v_front_porch = 4U,
        .hsync_polarity = TIKU_LTDC_POLARITY_ACTIVE_LOW,
        .vsync_polarity = TIKU_LTDC_POLARITY_ACTIVE_LOW,
        .data_enable_polarity = TIKU_LTDC_POLARITY_ACTIVE_LOW,
        .pixel_clock_polarity = TIKU_LTDC_PIXEL_CLOCK_INVERTED,
        .background_rgb = 0x000000UL,
        .dithering_enabled = 0U,
    };
    const tiku_ltdc_layer_config_t layer = {
        .x_start = (PANEL_WIDTH - DISP_W) / 2U,
        .x_end = (PANEL_WIDTH + DISP_W) / 2U,
        .y_start = 0U,
        .y_end = PANEL_HEIGHT,
        .pixel_format = TIKU_LTDC_PIXEL_FORMAT_RGB565,
        .pitch_bytes = DISP_PITCH,
        .framebuffer_lines = PANEL_HEIGHT,
        .constant_alpha = 255U,
        .blending_factor1 = TIKU_LTDC_BLEND_CONSTANT_ALPHA,
        .blending_factor2 = TIKU_LTDC_BLEND_CONSTANT_ALPHA,
        .default_argb = 0xFF000000UL,
    };
    uint32_t actual_pixel_clock_hz;

    if (tiku_ltdc_clock_configure(&clock, &actual_pixel_clock_hz) !=
        TIKU_LTDC_OK || actual_pixel_clock_hz < PANEL_PIXEL_CLOCK_MIN_HZ ||
        actual_pixel_clock_hz > PANEL_PIXEL_CLOCK_MAX_HZ) {
        return -1;
    }

    edge_ltdc_pins_init();
    if (tiku_ltdc_init(&edge_ltdc) != TIKU_LTDC_OK ||
        tiku_ltdc_configure(&edge_ltdc, &global) != TIKU_LTDC_OK ||
        tiku_ltdc_configure_layer(&edge_ltdc, TIKU_LTDC_LAYER_1, &layer) !=
            TIKU_LTDC_OK ||
        tiku_ltdc_set_layer_framebuffer(
            &edge_ltdc, TIKU_LTDC_LAYER_1,
            edge_window_address(edge_disp_buf[edge_front])) != TIKU_LTDC_OK ||
        tiku_ltdc_register_error_callback(&edge_ltdc, edge_ltdc_error) !=
            TIKU_LTDC_OK ||
        tiku_ltdc_start(&edge_ltdc) != TIKU_LTDC_OK) {
        return -1;
    }
    edge_ltdc_irqs_on();
    return 0;
}

/* Configure the receiver, the ISP and both pipes, then start the sensor. The
 * snapshots are armed once per cycle (see edge_arm). */
static int edge_dcmipp_start(void) {
    const tiku_dcmipp_csi_config_t csi = {
        .lane_count = TIKU_DCMIPP_CSI_TWO_DATA_LANES,
        .lane_mapping = TIKU_DCMIPP_CSI_LANES_PHYSICAL,
        .phy_bitrate = TIKU_DCMIPP_CSI_PHY_BT_1600,
        .data_type = TIKU_DCMIPP_CSI_DT_RAW10,
        .virtual_channel = 0U,
    };
    const tiku_dcmipp_pipe_config_t pipe1 = {
        .DataTypeMode = 0U,
        .DataTypeIDA = 0x2BU,
        .DataTypeIDB = 0x2BU,
        .frame_rate = 0U,
        .pixel_packer = TIKU_DCMIPP_PIXEL_PACKER_RGB888,
    };
    const tiku_dcmipp_pipe_config_t pipe2 = {
        .frame_rate = 0U,
        .pixel_packer = TIKU_DCMIPP_PIXEL_PACKER_RGB565,
    };
    const tiku_dcmipp_isp_config_t isp = {
#if EDGE_ISP_WB
        .black_level = (EDGE_ISP_BLACK << 24) | (EDGE_ISP_BLACK << 16) |
                       (EDGE_ISP_BLACK << 8) | 1U,
        /* Crosswise: ISP red field = NN blue, ISP blue field = NN red. */
        .exposure1 = EDGE_EXCR_FIELD(EDGE_WB_B_Q7, 28, 20) | 1U,
        .exposure2 = EDGE_EXCR_FIELD(EDGE_WB_G_Q7, 28, 20) |
                     EDGE_EXCR_FIELD(EDGE_WB_R_Q7, 12, 4),
#endif
        .demosaic = 1U, /* RGGB, linear interpolation. */
    };
    const tiku_dcmipp_postproc_config_t pipe1_post = {
        .crop_start = NN_CROP_X | (NN_CROP_Y << 16),
        .crop_size = NN_CROP_SIZE | (NN_CROP_SIZE << 16),
        .downsize_control = NN_DIV | (NN_DIV << 16),
        .downsize_ratio = NN_RATIO | (NN_RATIO << 16),
        .downsize_destination_size = NN_W | (NN_H << 16),
        .pixel_packer = TIKU_DCMIPP_PIXEL_PACKER_RGB888,
        .pitch = {NN_PITCH, 0U, 0U},
    };
    const tiku_dcmipp_postproc_config_t pipe2_post = {
        .crop_start = DISP_CROP_X | (DISP_CROP_Y << 16),
        .crop_size = DISP_CROP_SIZE | (DISP_CROP_SIZE << 16),
        .downsize_control = DISP_DIV | (DISP_DIV << 16),
        .downsize_ratio = DISP_RATIO | (DISP_RATIO << 16),
        .downsize_destination_size = DISP_W | (DISP_H << 16),
        .pixel_packer = TIKU_DCMIPP_PIXEL_PACKER_RGB565,
        .pitch = {DISP_PITCH, 0U, 0U},
    };

    if (tiku_dcmipp_arch_enable() != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_config_csi(&csi) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_csi_interrupt_enable(CSI_ALL_IT0, CSI_LANE_IT1) !=
            TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_set_pipe_diff(DCMIPP_PIPEDIFF_COUPLED) !=
            TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_axi_plug_configure_pipe2() != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_isp_setup(&isp) != TIKU_DCMIPP_OK ||
        /* Pipe1 is also the ISP's front end for the coupled Pipe2. */
        tiku_dcmipp_arch_pipe_configure(PIPE1, &pipe1) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_postprocessing_configure(PIPE1, &pipe1_post) !=
            TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_pipe_enable(PIPE1) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_postprocessing_configure(PIPE2, &pipe2_post) !=
            TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_pipe_configure(PIPE2, &pipe2) != TIKU_DCMIPP_OK ||
        /* After pipe_configure, which rewrites the crop registers from its
         * config (zero): this call also sets the crop enable bit. */
        tiku_dcmipp_arch_pipe_crop_rect(PIPE2, DISP_CROP_X, DISP_CROP_Y,
                                        DISP_CROP_SIZE, DISP_CROP_SIZE) !=
            TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_isp_enable() != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_postprocessing_enable(PIPE1) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_postprocessing_enable(PIPE2) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_pipe_enable(PIPE2) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_pipe_interrupt_enable(
            PIPE1, STM32N6_DCMIPP_IT_PIPE1_FRAME |
                       STM32N6_DCMIPP_IT_PIPE1_OVR |
                       STM32N6_DCMIPP_IT_AXI_TRANSFER_ERR) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_pipe_interrupt_enable(
            PIPE2, STM32N6_DCMIPP_IT_PIPE2_FRAME |
                       STM32N6_DCMIPP_IT_PIPE2_OVR) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_enable_input() != TIKU_DCMIPP_OK) {
        return -1;
    }
    /* Read back: what the ISP actually runs with. */
    TIKU_PRINTF("edge: isp blc=0x%08lx excr1=0x%08lx excr2=0x%08lx\n",
                (unsigned long)TIKU_REG32(STM32N6_DCMIPP_P1BLCCR),
                (unsigned long)TIKU_REG32(STM32N6_DCMIPP_P1EXCR1),
                (unsigned long)TIKU_REG32(STM32N6_DCMIPP_P1EXCR2));
    if (tiku_stm32n6570_imx335_start() != TIKU_IMX335_OK) {
        return -2;
    }
    edge_sensor_streaming = 1U;
    return 0;
}

/* Arm both snapshots back to back: nothing between the two calls, so both
 * requests latch before the next frame start (verified by the dual-pipe test:
 * both pipes complete on the same sensor frame). Pipe2 writes the back buffer;
 * the one on screen is never a capture target. */
static int edge_arm(void) {
    uint16_t *const back = edge_disp_buf[edge_front ^ 1U];
    const tiku_dcmipp_plane_address_t out1 = {
        .plane = {(uintptr_t)edge_nn_in, 0U, 0U},
        .count = 1U,
    };
    const tiku_dcmipp_plane_address_t out2 = {
        .plane = {(uintptr_t)back, 0U, 0U},
        .count = 1U,
    };
    int rc1;
    int rc2;

    /* Drop any stale cache lines so they cannot be evicted over the frames the
     * DCMIPP writes. */
    tiku_stm32n6_dcache_invalidate(edge_nn_in, sizeof(edge_nn_in));
    tiku_stm32n6_dcache_invalidate(back, DISP_BYTES);
    rc1 = tiku_dcmipp_arch_pipe_start_capture(PIPE1, &out1, 0U,
                                              DCMIPP_CAPTURE_SNAPSHOT);
    rc2 = tiku_dcmipp_arch_pipe_start_capture(PIPE2, &out2, 0U,
                                              DCMIPP_CAPTURE_SNAPSHOT);
    return (rc1 == TIKU_DCMIPP_OK && rc2 == TIKU_DCMIPP_OK) ? 0 : -1;
}

/* Account for one DCMIPP event. Returns the GOT_* bit of a pipe that completed
 * a frame, -1 on a fatal bus or overrun error (code to *code), else 0. Lane
 * control and corrected-ECC errors are counted but never fatal. */
static int edge_dcmipp_event(tiku_event_data_t data, uint32_t *csi_errors,
                             int *code) {
    tiku_dcmipp_event_t event;

    if (tiku_dcmipp_arch_event_from_data(data, &event) != TIKU_DCMIPP_OK) {
        return 0;
    }
    if (event.type == DCMIPP_EVENT_FRAME_COMPLETE) {
        if (event.pipe == PIPE1) {
            return (int)GOT_NN;
        }
        if (event.pipe == PIPE2) {
            return (int)GOT_DISP;
        }
    } else if (event.type == DCMIPP_EVENT_ERROR) {
        if (event.error == DCMIPP_ERROR_AXI_TRANSFER ||
            event.error == DCMIPP_ERROR_PIPE_OVERRUN) {
            *code = (int)event.error;
            return -1;
        }
        ++*csi_errors;
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Neural-ART model                                                           */
/* ------------------------------------------------------------------------- */

TIKU_NPU_MODEL(edge_model);

static tiku_npu_model_io_t edge_io;
static const void *edge_run_in[TIKU_NPU_MODEL_MAX_IO];
static void *edge_run_out[TIKU_NPU_MODEL_MAX_IO];

static struct {
    uint8_t in_type;
    int32_t in_zero_point;
    uint8_t in_nchw;
    uint8_t *in_buf;
    size_t in_bytes;
    uint16_t out_count;
    uint8_t out_type[TIKU_NPU_MODEL_MAX_IO];
    const uint8_t *out_buf[TIKU_NPU_MODEL_MAX_IO];
    size_t out_bytes[TIKU_NPU_MODEL_MAX_IO];
} edge_nn;

static unsigned long edge_cycles_per_ms = 1UL;

static uint32_t edge_cycles(void) {
    return TIKU_REG32(STM32N6_DWT_CYCCNT);
}

/* Tenths of a millisecond. */
static unsigned long edge_cycles_to_ms10(uint32_t cycles) {
    return (unsigned long)(((unsigned long long)cycles * 10ULL) /
                           edge_cycles_per_ms);
}

static size_t edge_elem_size(uint8_t type) {
    switch (type) {
    case TIKU_NPU_TENSOR_INT8:
    case TIKU_NPU_TENSOR_UINT8:
        return 1U;
    case TIKU_NPU_TENSOR_INT16:
        return 2U;
    default:
        return 4U;
    }
}

static size_t edge_tensor_bytes(const tiku_npu_tensor_t *t) {
    size_t n = edge_elem_size(t->type);
    uint8_t i;

    for (i = 0U; i < t->rank && i < TIKU_NPU_MODEL_MAX_RANK; ++i) {
        n *= t->shape[i];
    }
    return n;
}

static void edge_print_tensor(const char *kind, unsigned index,
                              const tiku_npu_tensor_t *t) {
    TIKU_PRINTF("edge: %s%u type=%u rank=%u shape=[%u,%u,%u,%u] bytes=%u "
                "zp=%d scale_u=%d\n", kind, index, (unsigned)t->type,
                (unsigned)t->rank,
                (unsigned)t->shape[0], (unsigned)t->shape[1],
                (unsigned)t->shape[2], (unsigned)t->shape[3],
                (unsigned)edge_tensor_bytes(t), (int)t->zero_point,
                (int)(t->scale * 1000000.0f));
}

/* Initialise the NPU, install the model and check it takes a 192x192x3 uint8 or
 * int8 image. Returns 0, or a negative step code. The model I/O is printed
 * either way so a mismatch can be seen. */
static int edge_npu_setup(void) {
    unsigned i;
    int rc = tiku_npu_init();

    if (rc != TIKU_NPU_INIT_OK && rc != TIKU_NPU_INIT_ALREADY) {
        TIKU_PRINTF("edge: npu init rc=%d\n", rc);
        return -20;
    }
    rc = tiku_npu_model_bind(&edge_model, "/data/npu/network_rel.bin");
    if (rc != TIKU_NPU_OK) {
        TIKU_PRINTF("edge: model bind rc=%d\n", rc);
        return -21;
    }
    rc = tiku_npu_model_load(&edge_model);
    if (rc != TIKU_NPU_OK) {
        TIKU_PRINTF("edge: model load rc=%d\n", rc);
        return -22;
    }
    rc = tiku_npu_model_io(&edge_model, &edge_io);
    if (rc != TIKU_NPU_OK) {
        TIKU_PRINTF("edge: model io rc=%d\n", rc);
        return -23;
    }
    for (i = 0U; i < edge_io.input_count; ++i) {
        edge_print_tensor("in", i, &edge_io.inputs[i]);
    }
    for (i = 0U; i < edge_io.output_count; ++i) {
        edge_print_tensor("out", i, &edge_io.outputs[i]);
    }

    if (edge_io.input_count != 1U || edge_io.inputs[0].rank != 4U ||
        (edge_io.inputs[0].type != TIKU_NPU_TENSOR_INT8 &&
         edge_io.inputs[0].type != TIKU_NPU_TENSOR_UINT8)) {
        TIKU_PRINTF("edge: unsupported model input\n");
        return -24;
    }
    {
        const tiku_npu_tensor_t *t = &edge_io.inputs[0];

        if (t->shape[0] == 1U && t->shape[1] == NN_H && t->shape[2] == NN_W &&
            t->shape[3] == NN_CHANNELS) {
            edge_nn.in_nchw = 0U;
        } else if (t->shape[0] == 1U && t->shape[1] == NN_CHANNELS &&
                   t->shape[2] == NN_H && t->shape[3] == NN_W) {
            edge_nn.in_nchw = 1U;
        } else {
            TIKU_PRINTF("edge: model input is not 192x192x3\n");
            return -24;
        }
        /* edge_prepare_input() computes q = pixel + zero_point, which holds
         * only for an input scale of 1 (normalisation folded into the model). */
        if (t->scale < 0.999f || t->scale > 1.001f) {
            TIKU_PRINTF("edge: model input scale is not 1\n");
            return -24;
        }
        edge_nn.in_type = t->type;
        edge_nn.in_zero_point = t->zero_point;
        edge_nn.in_bytes = edge_tensor_bytes(t);
    }
    {
        const tiku_npu_tensor_t *t = &edge_io.outputs[0];

        if (edge_io.output_count != 1U || t->type != TIKU_NPU_TENSOR_INT8 ||
            t->rank != 3U || t->shape[0] != 1U ||
            t->shape[1] != EDGE_OUT_ROWS || t->shape[2] != EDGE_OUT_COLS) {
            TIKU_PRINTF("edge: model output is not one int8 [1,%u,%u]\n",
                        (unsigned)EDGE_OUT_ROWS, (unsigned)EDGE_OUT_COLS);
            return -26;
        }
    }
    edge_nn.in_buf = tiku_npu_model_io_buffer(&edge_model, 0, 0U);
    if (edge_nn.in_buf == NULL) {
        TIKU_PRINTF("edge: model input buffer unavailable\n");
        return -25;
    }
    edge_nn.out_count = edge_io.output_count;
    for (i = 0U; i < edge_io.output_count && i < TIKU_NPU_MODEL_MAX_IO; ++i) {
        edge_nn.out_type[i] = edge_io.outputs[i].type;
        edge_nn.out_bytes[i] = edge_tensor_bytes(&edge_io.outputs[i]);
        edge_nn.out_buf[i] = tiku_npu_model_io_buffer(&edge_model, 1,
                                                      (uint16_t)i);
        if (edge_nn.out_buf[i] == NULL) {
            TIKU_PRINTF("edge: model output %u buffer unavailable\n", i);
            return -25;
        }
    }
    if (!(edge_io.outputs[0].scale > 0.0f)) {
        TIKU_PRINTF("edge: model output has no scale\n");
        return -26;
    }
    edge_pp_in.data = (const int8_t *)edge_nn.out_buf[0];
    edge_pp_in.scale = edge_io.outputs[0].scale;
    edge_pp_in.zero_point = edge_io.outputs[0].zero_point;
    TIKU_PRINTF("edge: decode score_thr_pct=%d iou_pct=%d max_out=%d\n",
                (int)(EDGE_SCORE_THR * 100.0f + 0.5f),
                (int)(EDGE_NMS_IOU * 100.0f + 0.5f), (int)EDGE_MAX_DETS);
    TIKU_PRINTF("edge: model ready, input %s %s, %s order, buffer owned by "
                "the model\n", edge_nn.in_type == TIKU_NPU_TENSOR_INT8 ?
                "int8" : "uint8", edge_nn.in_nchw ? "NCHW" : "NHWC",
                EDGE_NN_SWAP_RB ? "BGR" : "RGB");
    return 0;
}

/* Convert Pipe1's RGB888 frame into the model's input tensor: channel order,
 * layout (NHWC or NCHW) and quantisation (q = pixel + zero_point, clamped; the
 * ST models take 0..255 pixels with the scale folded in). */
#if defined(EDGE_FOCUS_METRIC) && EDGE_FOCUS_METRIC
/* Focus aid (debug flag): mean squared difference between neighbouring green
 * values of the Pipe1 frame, horizontal plus vertical. Higher is sharper; it
 * also grows with brightness and scene texture, so compare readings of one
 * scene under the same light. Call after the frame was invalidated. */
static unsigned long edge_focus_metric(void) {
    unsigned long long acc = 0ULL;
    uint32_t y, x;

    for (y = 0U; y + 1U < NN_H; ++y) {
        for (x = 0U; x + 1U < NN_W; ++x) {
            const uint8_t *p = edge_nn_in + (y * NN_W + x) * NN_CHANNELS + 1U;
            int dx = (int)p[NN_CHANNELS] - (int)p[0];
            int dy = (int)p[NN_W * NN_CHANNELS] - (int)p[0];

            acc += (unsigned long long)(dx * dx + dy * dy);
        }
    }
    return (unsigned long)(acc / ((NN_H - 1U) * (NN_W - 1U)));
}
#endif

static void edge_prepare_input(void) {
    const uint8_t *src = edge_nn_in;
    const int lo = edge_nn.in_type == TIKU_NPU_TENSOR_INT8 ? -128 : 0;
    const int hi = edge_nn.in_type == TIKU_NPU_TENSOR_INT8 ? 127 : 255;
    uint8_t *dst = edge_nn.in_buf;
    uint32_t y;
    uint32_t x;
    uint32_t c;

    /* The DCMIPP wrote the frame behind the cache. */
    tiku_stm32n6_dcache_invalidate(edge_nn_in, sizeof(edge_nn_in));
    for (y = 0U; y < NN_H; ++y) {
        for (x = 0U; x < NN_W; ++x) {
            const uint8_t *px = src + (y * NN_W + x) * NN_CHANNELS;

            for (c = 0U; c < NN_CHANNELS; ++c) {
                int q = (int)px[EDGE_NN_SWAP_RB ? (NN_CHANNELS - 1U - c) : c] +
                        (int)edge_nn.in_zero_point;
                uint32_t di = edge_nn.in_nchw ?
                    (c * NN_H * NN_W + y * NN_W + x) :
                    ((y * NN_W + x) * NN_CHANNELS + c);

                if (q < lo) {
                    q = lo;
                } else if (q > hi) {
                    q = hi;
                }
                dst[di] = (uint8_t)q;
            }
        }
    }
    /* The NPU reads the tensor from memory. */
    tiku_stm32n6_dcache_clean(dst, edge_nn.in_bytes);
}

/* Min, max and a checksum of one output tensor (8-bit types: signed/unsigned
 * min and max; the checksum covers the raw bytes). */
static void edge_output_stats(unsigned o, int *mn, int *mx, uint32_t *crc) {
    const uint8_t *p = edge_nn.out_buf[o];
    size_t n = edge_nn.out_bytes[o];
    const int is_signed = edge_nn.out_type[o] == TIKU_NPU_TENSOR_INT8;
    uint32_t h = 2166136261UL;
    int lo = 255;
    int hi = -128;
    size_t i;

    tiku_stm32n6_dcache_invalidate(p, n);
    for (i = 0U; i < n; ++i) {
        int v = is_signed ? (int)(int8_t)p[i] : (int)p[i];

        if (v < lo) {
            lo = v;
        }
        if (v > hi) {
            hi = v;
        }
        h = (h ^ p[i]) * 16777619UL;
    }
    *mn = lo;
    *mx = hi;
    *crc = h;
}

/* Green (0..255) min, max and mean over a 40x40 grid of a display buffer, so
 * the UART log shows whether the picture is live and changing. The CPU reads
 * what the DCMIPP wrote behind the cache, so drop the lines first. */
#if defined(EDGE_DUMP_RAW) && EDGE_DUMP_RAW
/* Debug only: hex-dump a buffer as lines "D<tag>:<offset>:<64 hex chars>". */
static void edge_hex_dump(const char *tag, const uint8_t *p, size_t n) {
    static const char hx[] = "0123456789abcdef";
    char line[65];
    size_t off, i;

    for (off = 0U; off < n; off += 32U) {
        size_t m = (n - off) < 32U ? (n - off) : 32U;
        for (i = 0U; i < m; ++i) {
            line[2U * i] = hx[p[off + i] >> 4];
            line[2U * i + 1U] = hx[p[off + i] & 15U];
        }
        line[2U * m] = '\0';
        TIKU_PRINTF("D%s:%x:%s\n", tag, (unsigned)off, line);
    }
}

static void edge_dump_raw(unsigned cycle) {
    unsigned o;

    TIKU_PRINTF("DUMP_BEGIN cycle=%u\n", cycle);
    for (o = 0U; o < edge_nn.out_count; ++o) {
        char tag[4] = { 'O', (char)('0' + o), '\0', '\0' };
        edge_hex_dump(tag, edge_nn.out_buf[o], edge_nn.out_bytes[o]);
    }
    /* Raw Pipe1 RGB888 capture (R,G,B per pixel, 192x192) the NPU input was
     * converted from. */
    edge_hex_dump("I", edge_nn_in, NN_BYTES);
    /* The detections the device computed from these bytes: class, score in
     * 1/65536, box in 1/16 model pixel. */
    for (o = 0U; o < (unsigned)edge_post_result.count; ++o) {
        const edge_det_t *d = &edge_post_result.det[o];

        TIKU_PRINTF("DDET:%u:%ld:%ld:%ld:%ld:%ld\n", (unsigned)d->cls,
                    (long)(d->score * 65536.0f + 0.5f),
                    (long)(d->x1 * 16.0f + 0.5f), (long)(d->y1 * 16.0f + 0.5f),
                    (long)(d->x2 * 16.0f + 0.5f), (long)(d->y2 * 16.0f + 0.5f));
    }
    TIKU_PRINTF("DUMP_QUANT scale_n=%ld zp=%d\n",
                (long)(edge_pp_in.scale * 1e9f + 0.5f),
                (int)edge_pp_in.zero_point);
    TIKU_PRINTF("DUMP_END cycle=%u\n", cycle);
}
#endif

static void edge_sample_green(const uint16_t *buffer, unsigned *min,
                              unsigned *max, unsigned *mean) {
    const uint32_t step = DISP_W / 40U;
    unsigned long sum = 0UL;
    unsigned lo = 255U;
    unsigned hi = 0U;
    uint32_t n = 0U;
    uint32_t x;
    uint32_t y;

    tiku_stm32n6_dcache_invalidate(buffer, DISP_BYTES);
    for (y = step / 2U; y < DISP_H; y += step) {
        for (x = step / 2U; x < DISP_W; x += step) {
            unsigned g = ((unsigned)(buffer[y * DISP_W + x] >> 5) & 0x3FU) << 2;

            sum += g;
            if (g < lo) {
                lo = g;
            }
            if (g > hi) {
                hi = g;
            }
            ++n;
        }
    }
    *min = lo;
    *max = hi;
    *mean = (unsigned)(sum / n);
}

/* Second process: postprocessing. Cooperative, so it runs to completion
 * before edge_main gets the CPU back. DCMIPP and timer events are broadcast to
 * every process, so anything but its own event is ignored.
 * The event data is &edge_pp_in; edge_main invalidated the output tensor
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
            TIKU_PRINTF("edge: post-done event dropped\n");
        }
    }

    TIKU_PROCESS_END();
}

/* Model pixel (0..192) to the 640x640 display: Pipe1 sees the centre 1536
 * sensor pixels and Pipe2 the centre 1944, so u maps to 67.2 + 2.634 * u. */
static int edge_to640(float u) {
    return (int)(67.2f + 2.634f * u + 0.5f);
}

/* M6 box overlay. Boxes are drawn into the back display buffer before the
 * swap, so they go on screen together with the frame the NPU saw, and the next
 * Pipe2 capture into that buffer erases them (no stale overlay). Only the rows
 * the panel shows (WINDOW_TOP_LINE .. +PANEL_HEIGHT) are drawn; sides outside
 * them are skipped. EDGE_OVERLAY=0 turns the drawing off. */
#ifndef EDGE_OVERLAY
#define EDGE_OVERLAY        1
#endif
#define EDGE_BOX_THICK      3
#define EDGE_VIS_Y0         ((int)WINDOW_TOP_LINE)
#define EDGE_VIS_Y1         ((int)(WINDOW_TOP_LINE + PANEL_HEIGHT))
#define EDGE_PALETTE_N      8U

/* RGB565, indexed by cls % 8; class 0 (person) is red. */
static const uint16_t edge_palette[EDGE_PALETTE_N] = {
    0xF800U, 0x07E0U, 0x001FU, 0xFFE0U, 0x07FFU, 0xF81FU, 0xFD20U, 0xFFFFU,
};
static const char *const edge_palette_name[EDGE_PALETTE_N] = {
    "red", "green", "blue", "yellow", "cyan", "magenta", "orange", "white",
};

/* Boxes drawn this cycle, clamped, in draw order (for the read-back check). */
typedef struct {
    int x1, y1, x2, y2;                 /* half-open, 640-space */
    int tx, ty;                         /* outline thickness actually used */
    uint16_t colour;
} edge_box_t;

static edge_box_t edge_boxes[EDGE_MAX_DETS];
static int edge_box_count;

static int edge_clamp(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* Half-open rectangle, clipped to the buffer width and the visible rows. */
static void edge_fill_rect(uint16_t *buf, int x0, int y0, int x1, int y1,
                           uint16_t colour) {
    int x;
    int y;

    x0 = edge_clamp(x0, 0, (int)DISP_W);
    x1 = edge_clamp(x1, 0, (int)DISP_W);
    y0 = edge_clamp(y0, EDGE_VIS_Y0, EDGE_VIS_Y1);
    y1 = edge_clamp(y1, EDGE_VIS_Y0, EDGE_VIS_Y1);
    for (y = y0; y < y1; ++y) {
        uint16_t *row = buf + (uint32_t)y * DISP_W;

        for (x = x0; x < x1; ++x) {
            row[x] = colour;
        }
    }
}

/* Outline of EDGE_BOX_THICK px, drawn inside the box. Returns 1 if some of
 * it is on screen (and records it for edge_overlay_check), else 0. */
static int edge_draw_box(uint16_t *buf, int x1, int y1, int x2, int y2,
                         uint16_t colour) {
    edge_box_t *b;
    int t;

    if (x2 < x1) {
        t = x1; x1 = x2; x2 = t;
    }
    if (y2 < y1) {
        t = y1; y1 = y2; y2 = t;
    }
    x1 = edge_clamp(x1, 0, (int)DISP_W);
    x2 = edge_clamp(x2, 0, (int)DISP_W);
    y1 = edge_clamp(y1, 0, (int)DISP_H);
    y2 = edge_clamp(y2, 0, (int)DISP_H);
    if (x2 <= x1 || y2 <= y1 || y1 >= EDGE_VIS_Y1 || y2 <= EDGE_VIS_Y0 ||
        edge_box_count >= (int)EDGE_MAX_DETS) {
        return 0;
    }
    b = &edge_boxes[edge_box_count++];
    b->x1 = x1;
    b->y1 = y1;
    b->x2 = x2;
    b->y2 = y2;
    b->tx = (x2 - x1) < EDGE_BOX_THICK ? (x2 - x1) : EDGE_BOX_THICK;
    b->ty = (y2 - y1) < EDGE_BOX_THICK ? (y2 - y1) : EDGE_BOX_THICK;
    b->colour = colour;

    edge_fill_rect(buf, x1, y1, x2, y1 + b->ty, colour);            /* top */
    edge_fill_rect(buf, x1, y2 - b->ty, x2, y2, colour);            /* bottom */
    edge_fill_rect(buf, x1, y1, x1 + b->tx, y2, colour);            /* left */
    edge_fill_rect(buf, x2 - b->tx, y1, x2, y2, colour);            /* right */
    return 1;
}

static int edge_box_covers(const edge_box_t *b, int x, int y) {
    if (x < b->x1 || x >= b->x2 || y < b->y1 || y >= b->y2) {
        return 0;
    }
    return x < b->x1 + b->tx || x >= b->x2 - b->tx ||
           y < b->y1 + b->ty || y >= b->y2 - b->ty;
}

/* Expected colour at (x, y): that of the last box drawn over it. */
static int edge_expected(int x, int y, uint16_t *colour) {
    int k;

    for (k = edge_box_count - 1; k >= 0; --k) {
        if (edge_box_covers(&edge_boxes[k], x, y)) {
            *colour = edge_boxes[k].colour;
            return 1;
        }
    }
    return 0;
}

/* Read back the midpoint of every visible side from memory (the buffer was
 * cleaned, so dropping its lines loses nothing) and count the pixels that do
 * not hold the box colour: a missing clean shows up here as camera pixels.
 * *checked gets the number of pixels compared. */
static int edge_overlay_check(const uint16_t *buf, int *checked) {
    int mism = 0;
    int n = 0;
    int k;

    for (k = 0; k < edge_box_count; ++k) {
        const edge_box_t *b = &edge_boxes[k];
        int vy0 = b->y1 > EDGE_VIS_Y0 ? b->y1 : EDGE_VIS_Y0;
        int vy1 = b->y2 < EDGE_VIS_Y1 ? b->y2 : EDGE_VIS_Y1;
        int mx = (b->x1 + b->x2) / 2;
        int my = (vy0 + vy1) / 2;
        int px[4];
        int py[4];
        int s;

        px[0] = mx;            py[0] = b->y1;          /* top */
        px[1] = mx;            py[1] = b->y2 - 1;      /* bottom */
        px[2] = b->x1;         py[2] = my;             /* left */
        px[3] = b->x2 - 1;     py[3] = my;             /* right */
        for (s = 0; s < 4; ++s) {
            const volatile uint16_t *p;
            uint16_t want;

            if (py[s] < EDGE_VIS_Y0 || py[s] >= EDGE_VIS_Y1 ||
                !edge_expected(px[s], py[s], &want)) {
                continue;
            }
            p = buf + (uint32_t)py[s] * DISP_W + (uint32_t)px[s];
            tiku_stm32n6_dcache_invalidate((const void *)p, sizeof(*p));
            ++n;
            if (*p != want) {
                ++mism;
            }
        }
    }
    *checked = n;
    return mism;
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
    static tiku_clock_time_t t_prev;
    static tiku_clock_time_t t_tick;
    static tiku_clock_time_t t_cal;
    static uint32_t cyc_cal;
    static uint32_t cyc_npu;
    static unsigned long dt_ms;
    static unsigned long dt_min;
    static unsigned long dt_max;
    static unsigned long cap_min;
    static unsigned long cap_max;
    static unsigned long cap_ms;
    static unsigned long prep_x10;
    static unsigned long npu_x10;
    static unsigned long post_x10;
    static unsigned long npu_min_x10;
    static unsigned long npu_max_x10;
    static unsigned long total_ms;
    static unsigned g_min;
    static unsigned g_max;
    static unsigned g_mean;
    static uint32_t hspi_err0;
    static unsigned long draw_x10;
    static unsigned long draw_max_x10;
    static uint32_t boxes_drawn;
    static uint32_t overlay_mism;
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
    dt_min = 0xFFFFFFFFUL;
    dt_max = 0UL;
    cap_min = 0xFFFFFFFFUL;
    cap_max = 0UL;
    npu_min_x10 = 0xFFFFFFFFUL;
    npu_max_x10 = 0UL;
    draw_max_x10 = 0UL;
    boxes_drawn = 0U;
    overlay_mism = 0U;

    TIKU_BOARD_LCD_INIT();
    TIKU_BOARD_CAMERA_INIT();
    /* Release the LCD controller reset while keeping the panel dark. */
    tiku_cpu_stm32n6_delay_ms(10U);
    TIKU_BOARD_LCD_RESET_RELEASE();
    tiku_cpu_stm32n6_delay_ms(10U);

    /* The display buffers live in the PSRAM, which the boot brings up. Order:
     * hspi (boot) -> LTDC -> DCMIPP. */
    if (!tiku_hspi_ready()) {
        TIKU_PRINTF("edge: hspi not ready, boot_status=%d\n",
                    (int)tiku_hspi_boot_status());
        error = -13;
    } else if (tiku_hspi_mmap_enable() != TIKU_HSPI_OK) {
        TIKU_PRINTF("edge: hspi window would not open\n");
        error = -13;
    } else {
        hspi_err0 = tiku_hspi_errors();
        TIKU_PRINTF("edge: psram A=0x%lx B=0x%lx, hspi %lu Hz, errors %lu\n",
                    (unsigned long)(uintptr_t)edge_disp_buf[0],
                    (unsigned long)(uintptr_t)edge_disp_buf[1],
                    tiku_hspi_clock_hz(), (unsigned long)hspi_err0);

        /* The frame slot is not zeroed at boot: both buffers start black, A
         * on screen. */
        edge_front = 0U;
        memset(edge_disp_buf[0], 0, DISP_BYTES);
        memset(edge_disp_buf[1], 0, DISP_BYTES);
        tiku_stm32n6_dcache_clean(edge_disp_buf[0], 2UL * DISP_BYTES);
    }

    /* NPU and model before the camera streams: installing the model takes a
     * while. */
    if (error != 0) {
        /* error holds the step code */
    } else if (edge_ltdc_start() != 0) {
        error = -1;
    } else if ((error = edge_npu_setup()) != 0) {
        /* error holds the step code */
    } else if (edge_sensor_init() != 0) {
        error = -2;
    } else {
        error = edge_dcmipp_start();
        if (error != 0) {
            error = error == -2 ? -4 : -3;
        }
    }
    if (error != 0) {
        TIKU_PRINTF("edge: start failed, error=%d\n", error);
        edge_fail_safe();
        while (1) {
            TIKU_PROCESS_WAIT_EVENT_UNTIL(ev == TIKU_EVENT_TIMER);
            tiku_common_led2_toggle();
            tiku_timer_reset(&edge_timer);
        }
    }

    TIKU_PRINTF("edge: build %s %s, %u cycles every %us, sensor streaming\n",
                __DATE__, __TIME__, (unsigned)EDGE_RUN_COUNT,
                (unsigned)EDGE_PERIOD_S);

    /* Let the stream settle with the events being consumed. The settle time
     * also calibrates the cycle counter against the kernel clock. */
    t_cal = tiku_clock_time();
    cyc_cal = edge_cycles();
    tiku_timer_set_event(&edge_timer, SETTLE_TICKS);
    do {
        TIKU_PROCESS_WAIT_EVENT();
    } while (ev != TIKU_EVENT_TIMER);
    {
        unsigned long ms = TICKS_TO_MS(tiku_clock_time() - t_cal);

        if (ms != 0UL) {
            edge_cycles_per_ms = (unsigned long)(edge_cycles() - cyc_cal) / ms;
        }
        if (edge_cycles_per_ms == 0UL) {
            edge_cycles_per_ms = 1UL;
        }
        TIKU_PRINTF("edge: cpu cycles per ms=%lu\n", edge_cycles_per_ms);
    }

    t_prev = tiku_clock_time();
    tiku_timer_set_event(&edge_timer, EDGE_PERIOD_S * TIKU_CLOCK_SECOND);

    while (!finished) {
        TIKU_PROCESS_WAIT_EVENT();

        if (ev == TIKU_EVENT_TIMER) {
            expired = tiku_event_timer(ev, data);

            if (expired == &edge_timer) {
                t_tick = tiku_clock_time();
                dt_ms = TICKS_TO_MS(t_tick - t_prev);
                t_prev = t_tick;
                ++tick;
                if (tick < EDGE_RUN_COUNT) {
                    /* Re-arm from the previous expiry: no drift. */
                    tiku_timer_reset(&edge_timer);
                } else {
                    last_tick_seen = 1;
                }
                if (dt_ms < dt_min) {
                    dt_min = dt_ms;
                }
                if (dt_ms > dt_max) {
                    dt_max = dt_ms;
                }

                if (state != EDGE_STATE_IDLE) {
                    ++skipped;
                    TIKU_PRINTF("edge: tick=%u dt_ms=%lu skipped (cycle "
                                "still running)\n", (unsigned)tick, dt_ms);
                } else {
                    got = 0U;
                    if (edge_arm() != 0) {
                        TIKU_PRINTF("edge: arm failed at tick %u\n",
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
                TIKU_PRINTF("edge: cycle timeout at tick %u, got=0x%x\n",
                            (unsigned)tick, (unsigned)got);
                error = -6;
            } else if (expired == &edge_cycle_timer &&
                       state == EDGE_STATE_INFERRING) {
                TIKU_PRINTF("edge: NPU timeout at tick %u\n", (unsigned)tick);
                error = -9;
            } else if (expired == &edge_cycle_timer &&
                       state == EDGE_STATE_POSTPROCESSING) {
                TIKU_PRINTF("edge: post timeout at tick %u\n", (unsigned)tick);
                error = -12;
            }
        } else if (ev == TIKU_DCMIPP_EVENT_ID) {
            int code = 0;
            int r = edge_dcmipp_event(data, &csi_errors, &code);

            if (r < 0) {
                TIKU_PRINTF("edge: bus/overrun error %d\n", code);
                error = -7;
            } else if (r > 0) {
                if (state != EDGE_STATE_CAPTURING ||
                    (got & (uint32_t)r) != 0U) {
                    ++stray;
                } else {
                    got |= (uint32_t)r;
                }
                if (state == EDGE_STATE_CAPTURING &&
                    got == (GOT_NN | GOT_DISP)) {
                    tiku_ltdc_error_flags_t errors = 0U;
                    uint32_t c0;
                    int rc;

                    tiku_timer_stop(&edge_cycle_timer);
                    cap_ms = TICKS_TO_MS(tiku_clock_time() - t_tick);
                    if (cap_ms < cap_min) {
                        cap_min = cap_ms;
                    }
                    if (cap_ms > cap_max) {
                        cap_max = cap_ms;
                    }
                    if (!edge_display_enabled) {
                        edge_lcd_enable();
                    }
                    if (tiku_ltdc_get_error_flags(&edge_ltdc, &errors) ==
                        TIKU_LTDC_OK) {
                        edge_ltdc_errors |= errors;
                    }
                    /* Pipe2 wrote the back buffer; it goes on screen after
                     * postprocessing (EDGE_EV_POST_DONE). */
                    edge_sample_green(edge_disp_buf[edge_front ^ 1U], &g_min,
                                      &g_max, &g_mean);

                    /* Inference on the Pipe1 frame. */
                    c0 = edge_cycles();
                    edge_prepare_input();
                    prep_x10 = edge_cycles_to_ms10(edge_cycles() - c0);
#if defined(EDGE_FOCUS_METRIC) && EDGE_FOCUS_METRIC
                    TIKU_PRINTF("edge: focus=%lu tick=%u\n",
                                edge_focus_metric(), (unsigned)tick);
#endif
                    cyc_npu = edge_cycles();
                    rc = tiku_npu_run(&edge_model, edge_run_in, edge_run_out);
                    if (rc != TIKU_NPU_OK) {
                        TIKU_PRINTF("edge: npu run rc=%d at tick %u\n", rc,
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
                   tiku_event_npu_model(ev, data) == &edge_model) {
            int model_err = tiku_npu_model_last_error(&edge_model);

            npu_x10 = edge_cycles_to_ms10(edge_cycles() - cyc_npu);
            tiku_timer_stop(&edge_cycle_timer);
            ++npu_runs;
            if (model_err != TIKU_NPU_OK) {
                TIKU_PRINTF("edge: npu run failed, last_error=%d\n",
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
                tiku_stm32n6_dcache_invalidate(edge_nn.out_buf[0],
                                               edge_nn.out_bytes[0]);
                state = EDGE_STATE_POSTPROCESSING;
                tiku_timer_set_event(&edge_cycle_timer, CYCLE_TIMEOUT_TICKS);
                if (!tiku_process_post(&edge_post_process, EDGE_EV_INFER_DONE,
                                       &edge_pp_in)) {
                    TIKU_PRINTF("edge: infer-done event dropped\n");
                    error = -15;
                }
            }
        } else if (ev == EDGE_EV_POST_DONE &&
                   state == EDGE_STATE_POSTPROCESSING) {
            unsigned o;
            int i;
            int mism = 0;
            int checked = 0;
            uint32_t cd;

            uint8_t back = (uint8_t)(edge_front ^ 1U);

            tiku_timer_stop(&edge_cycle_timer);

            /* M6: boxes into the back buffer, before the clean below. */
            cd = edge_cycles();
            edge_box_count = 0;
#if EDGE_OVERLAY
            for (i = 0; i < edge_post_result.count; ++i) {
                const edge_det_t *d = &edge_post_result.det[i];

                (void)edge_draw_box(edge_disp_buf[back], edge_to640(d->x1),
                                    edge_to640(d->y1), edge_to640(d->x2),
                                    edge_to640(d->y2),
                                    edge_palette[d->cls % EDGE_PALETTE_N]);
            }
#endif
            draw_x10 = edge_cycles_to_ms10(edge_cycles() - cd);
            if (draw_x10 > draw_max_x10) {
                draw_max_x10 = draw_x10;
            }
            boxes_drawn += (uint32_t)edge_box_count;

            /* Present the back buffer: write back anything the CPU drew into
             * it (the M6 boxes), then switch the layer. The driver reloads at
             * the next vertical blank, so the swap never tears. */
            tiku_stm32n6_dcache_clean(edge_disp_buf[back], DISP_BYTES);
            if (tiku_ltdc_set_layer_framebuffer(
                    &edge_ltdc, TIKU_LTDC_LAYER_1,
                    edge_window_address(edge_disp_buf[back])) !=
                TIKU_LTDC_OK) {
                TIKU_PRINTF("edge: layer swap failed at tick %u\n",
                            (unsigned)tick);
                error = -14;
            }
            edge_front = back;
            if (edge_box_count > 0) {
                mism = edge_overlay_check(edge_disp_buf[back], &checked);
                overlay_mism += (uint32_t)mism;
            }

            total_ms = TICKS_TO_MS(tiku_clock_time() - t_tick);
            post_x10 = edge_cycles_to_ms10(edge_post_result.cycles);
            state = EDGE_STATE_IDLE;
            ++cycles_done;
            TIKU_PRINTF("edge: cycle=%u dt_ms=%lu cap_ms=%lu prep_ms=%lu."
                        "%lu npu_ms=%lu.%lu post_ms=%lu.%lu draw_ms=%lu.%lu "
                        "total_ms=%lu green=%u/%u/%u dets=%d drawn=%d "
                        "skipped=%u stray=%u "
                        "csi_err=%u ltdc_err=0x%x hspi_err=%lu fuif=%lu "
                        "front=%u\n",
                        (unsigned)cycles_done, dt_ms, cap_ms,
                        prep_x10 / 10UL, prep_x10 % 10UL,
                        npu_x10 / 10UL, npu_x10 % 10UL,
                        post_x10 / 10UL, post_x10 % 10UL,
                        draw_x10 / 10UL, draw_x10 % 10UL, total_ms,
                        g_min, g_max, g_mean, edge_post_result.count,
                        edge_box_count,
                        (unsigned)skipped, (unsigned)stray,
                        (unsigned)csi_errors, (unsigned)edge_ltdc_errors,
                        (unsigned long)(tiku_hspi_errors() - hspi_err0),
                        (unsigned long)edge_fuif, (unsigned)edge_front);
            if (edge_box_count > 0) {
                if (mism == 0) {
                    TIKU_PRINTF("edge: overlay ok checked=%d\n", checked);
                } else {
                    TIKU_PRINTF("edge: overlay mismatch n=%d of %d\n", mism,
                                checked);
                }
            }
            for (i = 0; i < edge_post_result.count && i < EDGE_LOG_DETS;
                 ++i) {
                const edge_det_t *d = &edge_post_result.det[i];

                TIKU_PRINTF("edge:   det %d %s(%u) score_pct=%d col=%s "
                            "box192=[%d,%d,%d,%d] box640=[%d,%d,%d,%d]\n", i,
                            edge_pp_label(d->cls), (unsigned)d->cls,
                            (int)(d->score * 100.0f + 0.5f),
                            edge_palette_name[d->cls % EDGE_PALETTE_N],
                            (int)(d->x1 + 0.5f), (int)(d->y1 + 0.5f),
                            (int)(d->x2 + 0.5f), (int)(d->y2 + 0.5f),
                            edge_to640(d->x1), edge_to640(d->y1),
                            edge_to640(d->x2), edge_to640(d->y2));
            }
            for (o = 0U; o < edge_nn.out_count; ++o) {
                int mn;
                int mx;
                uint32_t crc;

                edge_output_stats(o, &mn, &mx, &crc);
                TIKU_PRINTF("edge:   out%u min=%d max=%d crc=%x\n", o, mn,
                            mx, (unsigned)crc);
            }
#if defined(EDGE_DUMP_RAW) && EDGE_DUMP_RAW
            if (cycles_done == 4U || cycles_done == 14U) {
                edge_dump_raw((unsigned)cycles_done);
                /* The dump takes ~35 s of UART; restart the period from now
                 * so the late ticks are not replayed back-to-back as skipped
                 * cycles (debug build only). */
                if (!last_tick_seen) {
                    tiku_timer_restart(&edge_timer);
                }
            }
#endif
        }

        if (error != 0) {
            TIKU_PRINTF("edge: FAILED error=%d\n", error);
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

    /* One-shot run complete: stop the sensor and the capture hardware, leave
     * the last frame on the panel, release the model and power the NPU down. */
    tiku_timer_stop(&edge_timer);
    tiku_timer_stop(&edge_cycle_timer);
    edge_capture_stop();
    {
        int unload_rc = tiku_npu_model_unload(&edge_model);
        int shutdown_rc = tiku_npu_shutdown();

        TIKU_PRINTF("edge: done cycles=%u npu_runs=%u skipped=%u stray=%u "
                    "dt_ms min=%lu max=%lu cap_ms min=%lu max=%lu npu_ms "
                    "min=%lu.%lu max=%lu.%lu csi_err=%u ltdc_err=0x%x "
                    "hspi_err=%lu fuif=%lu terr=%lu "
                    "unload=%d shutdown=%d\n", (unsigned)cycles_done,
                    (unsigned)npu_runs, (unsigned)skipped, (unsigned)stray,
                    dt_min, dt_max, cap_min, cap_max, npu_min_x10 / 10UL,
                    npu_min_x10 % 10UL, npu_max_x10 / 10UL,
                    npu_max_x10 % 10UL, (unsigned)csi_errors,
                    (unsigned)edge_ltdc_errors,
                    (unsigned long)(tiku_hspi_errors() - hspi_err0),
                    (unsigned long)edge_fuif, (unsigned long)edge_terr,
                    unload_rc, shutdown_rc);
        TIKU_PRINTF("edge: overlay=%d boxes_drawn=%lu overlay_mismatch=%lu "
                    "draw_ms max=%lu.%lu\n", (int)EDGE_OVERLAY,
                    (unsigned long)boxes_drawn, (unsigned long)overlay_mism,
                    draw_max_x10 / 10UL, draw_max_x10 % 10UL);
    }

    while (1) {
        TIKU_PROCESS_WAIT_EVENT();
    }

    TIKU_PROCESS_END();
}

TIKU_AUTOSTART_PROCESSES(&edge_main_process, &edge_post_process);

#endif /* TIKU_APP_STM32N6570_DK_EDGE_DETECT */
