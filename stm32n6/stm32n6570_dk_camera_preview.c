/* Autostart live camera-to-LTDC preview for STM32N6570-DK.
 *
 * IMX335 (CSI-2) -> Pipe1 ISP demosaic and pixel pipe (centre 1944x1944 crop,
 * downsize to 480x480, RGB565) -> two AXISRAM buffers (double buffer mode)
 * -> LTDC layer 1.
 *
 * The sensor is powered with the sequence verified on the DK: the VDDIO4 pad
 * supply is declared valid first (the I2C pads and the camera reset sit in
 * that bank), then PC8 and PD2 rise in ST's BSP_CAMERA_HwReset order.
 * The capture runs on Pipe1 like ST's DCMIPP examples; the coupled Pipe2 path
 * was never verified. */
#include "tiku.h"

#if defined(TIKU_APP_STM32N6570_DK_CAMERA_PREVIEW)

#include <drivers/stm32n6/imx335/tiku_stm32n6570_imx335.h>

#include <arch/stm32n6/tiku_cache_arch.h>
#include <arch/stm32n6/tiku_cpu_common.h>
#include <arch/stm32n6/tiku_dcmipp_arch.h>
#include <arch/stm32n6/tiku_device_select.h>
#include <arch/stm32n6/tiku_gpio_arch.h>
#include <arch/stm32n6/tiku_i2c_arch.h>
#include <arch/stm32n6/tiku_ltdc_arch.h>
#include <arch/stm32n6/tiku_stm32n6_regs.h>

/* IMX335 profile is 2592x1944. The display pipe takes the centre square and
 * scales it to the panel height. */
#define SENSOR_WIDTH        2592U
#define SENSOR_HEIGHT       1944U
#define CROP_X              ((SENSOR_WIDTH - SENSOR_HEIGHT) / 2U)
#define CROP_Y              0U
#define PREVIEW_WIDTH       480U
#define PREVIEW_HEIGHT      480U
#define PREVIEW_PITCH       (PREVIEW_WIDTH * 2U) /* RGB565 */
#define PREVIEW_BYTES       (PREVIEW_PITCH * PREVIEW_HEIGHT)
/* Three buffers: the DCMIPP's double-buffer mode only has two address
 * registers, but with a third buffer the one on screen is never the next write
 * target. With two, the DCMIPP starts frame N+2 into the buffer the LTDC is
 * still scanning (the swap only takes effect at the next vertical blanking),
 * which tears the top of the picture 30 times a second. */
#define PREVIEW_BUFFERS     3U
/* Pipe1 downsize registers. For 1944 -> 480 lines these evaluate to 33161 and
 * 253, the values ST's N6570-DK BSP uses (stm32n6570_discovery_camera.c):
 * ratio = ceil(8192 * (src - 1) / dst), divider = ceil(1024 * dst / src).
 * The ratio must stay within 8192..65535 (1x..8x). */
#define DOWNSIZE_RATIO      ((8192U * (SENSOR_HEIGHT - 1U) + PREVIEW_HEIGHT - 1U) / \
                             PREVIEW_HEIGHT)
#define DOWNSIZE_DIV        ((1024U * PREVIEW_HEIGHT + SENSOR_HEIGHT - 1U) / \
                             SENSOR_HEIGHT)
#define PANEL_WIDTH         800U
#define PANEL_HEIGHT        480U
/* RK050HR18 panel: 800x480, 4/4/4 porches, active-low syncs, inverted pixel
 * clock, 25 MHz typical (ST BSP stm32n6570_discovery_lcd.c, rk050hr18.h). */
#define PANEL_PIXEL_CLOCK_HZ       25000000UL
#define PANEL_PIXEL_CLOCK_MIN_HZ   24000000UL
#define PANEL_PIXEL_CLOCK_MAX_HZ   26000000UL
#define PREVIEW_FIRST_FRAME_TIMEOUT_SECONDS 5U

/* AXI SRAM is visible to the DCMIPP and LTDC bus masters. Keep the range
 * cache-line aligned because DCMIPP owns writes and LTDC owns reads. */
static uint8_t preview_framebuffer[PREVIEW_BUFFERS][PREVIEW_BYTES]
    __attribute__((section(".axisram"), aligned(64)));

/* Buffer rotation. The DCMIPP alternates frames between its two address
 * registers: frame k goes to register (k % 2). preview_ar_buf[r] is the buffer
 * programmed into register r, preview_display_buf the one on screen; the three
 * are always distinct. When a frame completes, its buffer is shown and the
 * register it used is reprogrammed with the buffer that was just on screen,
 * which will not be written again until the following frame. */
static uint8_t preview_ar_buf[2];
static uint8_t preview_display_buf;

static tiku_ltdc_handle_t preview_ltdc;
static struct tiku_timer preview_status_timer;
static volatile uint32_t preview_frames;
static uint32_t preview_frames_last_tick;
static uint32_t preview_csi_errors;
static volatile int preview_error;
static volatile tiku_ltdc_error_flags_t preview_ltdc_errors;
static uint8_t preview_sensor_ready;
static uint8_t preview_sensor_streaming;
static uint8_t preview_display_enabled;
static uint8_t preview_first_frame_ticks;

TIKU_PROCESS(preview_process, "N657 camera preview");

static void preview_ltdc_error(tiku_ltdc_handle_t *handle,
                               tiku_ltdc_error_flags_t errors) {
    (void)handle;
    preview_ltdc_errors |= errors;
}

static void preview_lcd_enable(void) {
    TIKU_BOARD_LCD_RESET_RELEASE();
    tiku_cpu_stm32n6_delay_ms(20U);
    TIKU_BOARD_LCD_ENABLE();
    tiku_cpu_stm32n6_delay_ms(20U);
    TIKU_BOARD_LCD_BACKLIGHT_ON();
    preview_display_enabled = 1U;
}

static void preview_outputs_off(void) {
    TIKU_BOARD_LCD_BACKLIGHT_OFF();
    TIKU_BOARD_LCD_DISABLE();
    TIKU_BOARD_LCD_RESET_ASSERT();
    preview_display_enabled = 0U;
}

static void preview_fail_safe(void) {
    preview_outputs_off();
    if (preview_sensor_streaming != 0U) {
        (void)tiku_stm32n6570_imx335_stop();
        preview_sensor_streaming = 0U;
    }
    preview_sensor_ready = 0U;
    (void)tiku_dcmipp_arch_disable_input();
    TIKU_BOARD_CAMERA_RESET_ASSERT();
    TIKU_BOARD_CAMERA_DISABLE();
    tiku_i2c_close();
    tiku_common_led2_init();
    tiku_timer_set_event(&preview_status_timer, TIKU_CLOCK_SECOND / 2U);
}

/* Power the module and program the sensor, leaving it in standby. */
static int preview_camera_sensor_init(void) {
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
    preview_sensor_ready = 1U;
    return 0;
}

/* DK RGB, sync, and pixel-clock pins; AF14 selects LTDC. This is the AF14 set
 * from ST's BSP (stm32n6570_discovery_lcd.c, port index A=0). PG13 is the
 * panel's DE input, which the BSP drives high as a plain output. */
static void preview_ltdc_pins_init(void) {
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

static int preview_ltdc_start(void) {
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
        .x_start = (PANEL_WIDTH - PREVIEW_WIDTH) / 2U,
        .x_end = (PANEL_WIDTH + PREVIEW_WIDTH) / 2U,
        .y_start = (PANEL_HEIGHT - PREVIEW_HEIGHT) / 2U,
        .y_end = (PANEL_HEIGHT + PREVIEW_HEIGHT) / 2U,
        .pixel_format = TIKU_LTDC_PIXEL_FORMAT_RGB565,
        .pitch_bytes = PREVIEW_PITCH,
        .framebuffer_lines = PREVIEW_HEIGHT,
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

    preview_ltdc_pins_init();
    if (tiku_ltdc_init(&preview_ltdc) != TIKU_LTDC_OK ||
        tiku_ltdc_configure(&preview_ltdc, &global) != TIKU_LTDC_OK ||
        tiku_ltdc_configure_layer(&preview_ltdc, TIKU_LTDC_LAYER_1,
                                  &layer) != TIKU_LTDC_OK ||
        tiku_ltdc_set_layer_framebuffer(
            &preview_ltdc, TIKU_LTDC_LAYER_1,
            (uintptr_t)preview_framebuffer[PREVIEW_BUFFERS - 1U]) !=
            TIKU_LTDC_OK ||
        tiku_ltdc_register_error_callback(&preview_ltdc,
                                           preview_ltdc_error) !=
            TIKU_LTDC_OK) {
        return -1;
    }
    return tiku_ltdc_start(&preview_ltdc) == TIKU_LTDC_OK ? 0 : -1;
}

/* Configure the raw-input ISP and the Pipe1 pixel pipe, then start the
 * continuous double-buffered capture. */
static int preview_dcmipp_start(void) {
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
        .pixel_packer = TIKU_DCMIPP_PIXEL_PACKER_RGB565,
    };
    const tiku_dcmipp_isp_config_t isp = {
        .demosaic = 1U, /* RGGB, linear interpolation. */
    };
    const tiku_dcmipp_postproc_config_t pipe1_post = {
        .crop_start = CROP_X | (CROP_Y << 16),
        .crop_size = SENSOR_HEIGHT | (SENSOR_HEIGHT << 16),
        .downsize_control = DOWNSIZE_DIV | (DOWNSIZE_DIV << 16),
        .downsize_ratio = DOWNSIZE_RATIO | (DOWNSIZE_RATIO << 16),
        .downsize_destination_size = PREVIEW_WIDTH | (PREVIEW_HEIGHT << 16),
        .pixel_packer = TIKU_DCMIPP_PIXEL_PACKER_RGB565,
        .pitch = {PREVIEW_PITCH, 0U, 0U},
    };
    /* Double-buffer mode alternates frames between address 1 and address 2. */
    const tiku_dcmipp_plane_address_t output = {
        .plane = {(uintptr_t)preview_framebuffer[0], 0U, 0U},
        .count = 1U,
    };
    const tiku_dcmipp_plane_address_t output2 = {
        .plane = {(uintptr_t)preview_framebuffer[1], 0U, 0U},
        .count = 1U,
    };

    /* Registers start with buffers 0 and 1; buffer 2 is the spare the display
     * starts on (it is what the LTDC scans until the first frame arrives). */
    preview_ar_buf[0] = 0U;
    preview_ar_buf[1] = 1U;
    preview_display_buf = PREVIEW_BUFFERS - 1U;

    /* Drop any stale cache lines (e.g. from boot-time zeroing) so they cannot
     * be evicted over frames DCMIPP writes. */
    tiku_stm32n6_dcache_invalidate(preview_framebuffer,
                                   sizeof(preview_framebuffer));

    if (tiku_dcmipp_arch_enable() != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_config_csi(&csi) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_isp_setup(&isp) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_pipe_configure(PIPE1, &pipe1) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_postprocessing_configure(PIPE1, &pipe1_post) !=
            TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_double_buffer_enable(PIPE1) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_double_buffer_update_address(PIPE1, &output2) !=
            TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_pipe_enable(PIPE1) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_isp_enable() != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_postprocessing_enable(PIPE1) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_pipe_interrupt_enable(
            PIPE1, STM32N6_DCMIPP_IT_PIPE1_FRAME |
                       STM32N6_DCMIPP_IT_PIPE1_OVR |
                       STM32N6_DCMIPP_IT_AXI_TRANSFER_ERR) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_enable_input() != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_pipe_start_capture(PIPE1, &output, 0U,
                                            DCMIPP_CAPTURE_CONTINUOUS) !=
            TIKU_DCMIPP_OK) {
        return -1;
    }
    return 0;
}

TIKU_PROCESS_THREAD(preview_process, ev, data) {
    TIKU_PROCESS_BEGIN();
    (void)data;

    TIKU_BOARD_LCD_INIT();
    TIKU_BOARD_CAMERA_INIT();
    /* Release the LCD controller reset while keeping the panel dark. */
    tiku_cpu_stm32n6_delay_ms(10U);
    TIKU_BOARD_LCD_RESET_RELEASE();
    tiku_cpu_stm32n6_delay_ms(10U);

    preview_error = preview_ltdc_start();
    if (preview_error == 0 && preview_camera_sensor_init() != 0) {
        preview_error = -2;
    }
    if (preview_error == 0 && preview_dcmipp_start() != 0) {
        preview_error = -3;
    }
    if (preview_error == 0) {
        /* The pipeline is armed and listening; now let the sensor stream. */
        if (tiku_stm32n6570_imx335_start() != TIKU_IMX335_OK) {
            preview_error = -4;
        } else {
            preview_sensor_streaming = 1U;
        }
    }
    if (preview_error != 0) {
        TIKU_PRINTF("cam: start failed, error=%d\n", (int)preview_error);
        preview_fail_safe();
        while (1) {
            TIKU_PROCESS_WAIT_EVENT_UNTIL(ev == TIKU_EVENT_TIMER);
            tiku_common_led2_toggle();
            tiku_timer_reset(&preview_status_timer);
        }
    }

    TIKU_PRINTF("cam: streaming, waiting for the first frame\n");
    tiku_timer_set_event(&preview_status_timer, TIKU_CLOCK_SECOND);
    while (1) {
        TIKU_PROCESS_WAIT_EVENT();
        if (ev == TIKU_DCMIPP_EVENT_ID) {
            tiku_dcmipp_event_t event;

            if (tiku_dcmipp_arch_event_from_data((tiku_event_data_t)data,
                                                 &event) != TIKU_DCMIPP_OK) {
                continue;
            }
            if (event.type == DCMIPP_EVENT_FRAME_COMPLETE &&
                event.pipe == PIPE1) {
                /* DBM writes frame k to address register (k % 2), so the buffer
                 * that just completed is the one programmed into that register.
                 * LTDC picks it up at the next vertical blanking while the
                 * DCMIPP fills the buffer queued in the other register. */
                uint8_t reg = (uint8_t)(preview_frames % 2U);
                uint8_t completed = preview_ar_buf[reg];
                uint8_t *done = preview_framebuffer[completed];
                const tiku_dcmipp_plane_address_t freed = {
                    .plane = {(uintptr_t)preview_framebuffer[preview_display_buf],
                              0U, 0U},
                    .count = 1U,
                };

                tiku_stm32n6_dcache_invalidate(done, PREVIEW_BYTES);
#ifdef PREVIEW_DEBUG_BUFFERS
                /* Opt-in check of the buffer rotation: a signature of 128 words
                 * from the middle of every buffer for the first frames. The
                 * completed buffer's signature must change at every event and
                 * the other two must hold still. */
                if (preview_frames < 12U) {
                    uint32_t sig[PREVIEW_BUFFERS];
                    uint32_t b;
                    uint32_t k;

                    for (b = 0U; b < PREVIEW_BUFFERS; ++b) {
                        const uint32_t *w = (const uint32_t *)
                            (preview_framebuffer[b] + PREVIEW_BYTES / 2U);

                        tiku_stm32n6_dcache_invalidate(
                            preview_framebuffer[b], PREVIEW_BYTES);
                        sig[b] = 0U;
                        for (k = 0U; k < 128U; ++k) {
                            sig[b] = sig[b] * 31U + w[k];
                        }
                    }
                    TIKU_PRINTF("dbg: event#%u done=buf%u was_shown=buf%u "
                                "ar=[buf%u,buf%u] sig=%x/%x/%x\n",
                                (unsigned)preview_frames, (unsigned)completed,
                                (unsigned)preview_display_buf,
                                (unsigned)preview_ar_buf[0],
                                (unsigned)preview_ar_buf[1],
                                (unsigned)sig[0], (unsigned)sig[1],
                                (unsigned)sig[2]);
                }
#endif
                ++preview_frames;
                if (tiku_ltdc_set_layer_framebuffer(
                        &preview_ltdc, TIKU_LTDC_LAYER_1,
                        (uintptr_t)done) != TIKU_LTDC_OK) {
                    preview_error = -5;
                    preview_fail_safe();
                }
                /* Hand the buffer that was on screen to the register that just
                 * finished. It is next written after the other register's
                 * frame, about a frame period later, by which time the LTDC has
                 * long since moved to the new buffer. */
                if (preview_error == 0) {
                    if (tiku_dcmipp_arch_double_buffer_set_address(
                            PIPE1, reg, &freed) != TIKU_DCMIPP_OK) {
                        preview_error = -7;
                        preview_fail_safe();
                    } else {
                        preview_ar_buf[reg] = preview_display_buf;
                        preview_display_buf = completed;
                    }
                }
                if (preview_display_enabled == 0U && preview_error == 0) {
                    preview_lcd_enable();
                }
            } else if (event.type == DCMIPP_EVENT_ERROR) {
                if (event.error == DCMIPP_ERROR_AXI_TRANSFER ||
                    event.error == DCMIPP_ERROR_PIPE_OVERRUN) {
                    preview_error = (int)event.error;
                    preview_fail_safe();
                } else {
                    /* CSI lane/sync glitches (a couple at start-up are
                     * normal) are counted, not fatal. */
                    ++preview_csi_errors;
                }
            }
        } else if (ev == TIKU_EVENT_TIMER) {
            if (preview_error != 0) {
                TIKU_PRINTF("cam: failed, error=%d\n", (int)preview_error);
                tiku_common_led2_toggle();
            } else if (preview_display_enabled == 0U) {
                if (++preview_first_frame_ticks >=
                    PREVIEW_FIRST_FRAME_TIMEOUT_SECONDS) {
                    TIKU_PRINTF("cam: no frame within %us\n",
                                PREVIEW_FIRST_FRAME_TIMEOUT_SECONDS);
                    preview_error = -6;
                    preview_fail_safe();
                }
            } else {
                tiku_ltdc_error_flags_t errors = 0U;

                if (tiku_ltdc_get_error_flags(&preview_ltdc, &errors) ==
                    TIKU_LTDC_OK) {
                    preview_ltdc_errors |= errors;
                }
                TIKU_PRINTF("cam: fps=%u frames=%u csi_err=%u ltdc_err=0x%x\n",
                            (unsigned)(preview_frames -
                                       preview_frames_last_tick),
                            (unsigned)preview_frames,
                            (unsigned)preview_csi_errors,
                            (unsigned)preview_ltdc_errors);
                preview_frames_last_tick = preview_frames;
            }
            tiku_timer_reset(&preview_status_timer);
        }
    }
    TIKU_PROCESS_END();
}

TIKU_AUTOSTART_PROCESSES(&preview_process);

#endif /* TIKU_APP_STM32N6570_DK_CAMERA_PREVIEW */
