/**
 * @file edge_pipeline.c
 * @brief Camera (IMX335 -> DCMIPP Pipe1) and NPU code shared by the
 *        STM32N6570-DK edge apps. See edge_pipeline.h.
 *
 * Moved from stm32n6570_dk_edge_detect.c; since then the Pipe2 hooks in
 * edge_dcmipp_start(), the split of the old edge_capture_stop() into three
 * functions, and a model input side read from the model at run time (Pipe1
 * output, frame size and input conversion follow it).
 */

#include "tiku.h"

#if defined(TIKU_APP_STM32N6570_DK_EDGE_DETECT) || \
    defined(TIKU_APP_STM32N6570_DK_EDGE_BENCH) || \
    defined(TIKU_APP_STM32N6570_DK_EDGE_BENCH_OFFLOAD) || \
    (defined(TIKU_APP_STM32N6570_DK_HARNESS) && defined(HS_OFFLOAD) && HS_OFFLOAD)

#include <string.h>

#include <drivers/stm32n6/imx335/tiku_stm32n6570_imx335.h>

#include <interfaces/npu/tiku_npu.h>
#include <kernel/timers/tiku_cycles.h>

#include <arch/stm32n6/tiku_cache_arch.h>
#include <arch/stm32n6/tiku_cpu_common.h>
#include <arch/stm32n6/tiku_dcmipp_arch.h>
#include <arch/stm32n6/tiku_device_select.h>
#include <arch/stm32n6/tiku_i2c_arch.h>
#include <arch/stm32n6/tiku_npu_arch.h>
#include <arch/stm32n6/tiku_stm32n6_regs.h>
#include "edge_pipeline.h"

/* Channel order of the model input. Pipe1 writes the three bytes of a pixel in
 * one fixed order; set to 1 if the model expects the opposite one. */
#ifndef EDGE_NN_SWAP_RB
#define EDGE_NN_SWAP_RB     0
#endif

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

/* SR0 interrupts for each EDGE_CSI_IRQ_* selection. */
static uint32_t edge_csi_it0(uint32_t csi_irqs) {
    return csi_irqs == EDGE_CSI_IRQ_ERRORS ? CSI_ERROR_IT0 : CSI_ALL_IT0;
}

/* AXISRAM1, outside the NPU's reserved AXI SRAM window (see the linker script):
 * the Pipe1 frame the CPU converts into the NN input. Sized for the largest
 * supported side; the first edge_nn_frame_bytes() are used. */
static uint8_t edge_nn_in[EDGE_NN_MAX_SIZE * EDGE_NN_MAX_SIZE * NN_CHANNELS]
    __attribute__((section(".axisram1"), aligned(64)));

static uint8_t edge_sensor_streaming;

/* Decoder input, filled once in edge_npu_setup(): the model-owned output
 * buffer with its quantisation. */
static edge_pp_input_t edge_pp_in;

/* ------------------------------------------------------------------------- */
/* Sensor and DCMIPP                                                          */
/* ------------------------------------------------------------------------- */

/* Stop the sensor if it is streaming. */
void edge_sensor_stop(void) {
    if (edge_sensor_streaming != 0U) {
        (void)tiku_stm32n6570_imx335_stop();
        edge_sensor_streaming = 0U;
    }
}

void edge_dcmipp_stop(int pipe2) {
    (void)tiku_dcmipp_arch_disable_input();
    (void)tiku_dcmipp_arch_pipe_disable(PIPE1);
    if (pipe2) {
        (void)tiku_dcmipp_arch_pipe_disable(PIPE2);
    }
    (void)tiku_dcmipp_arch_csi_interrupt_disable(CSI_ALL_IT0, CSI_LANE_IT1);
}

void edge_camera_power_off(void) {
    TIKU_BOARD_CAMERA_RESET_ASSERT();
    TIKU_BOARD_CAMERA_DISABLE();
    tiku_i2c_close();
}

/* Power the module and program the sensor, leaving it in standby. */
int edge_sensor_init(void) {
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

/* A missing hook is a success. */
static int edge_hook(int (*fn)(void)) {
    return fn != NULL ? fn() : 0;
}

/* Configure the receiver, the ISP and Pipe1, then start the sensor. The
 * snapshots are armed once per cycle (see edge_arm_nn). The Pipe2 steps come
 * from the hooks, at the same places in the register write order as the
 * original single function. Prints nothing: the harness owns the console. */
int edge_dcmipp_start_side(uint32_t side, const edge_pipe2_hooks_t *hooks,
                           uint32_t csi_irqs) {
    static const edge_pipe2_hooks_t none;
    const edge_pipe2_hooks_t *h = hooks != NULL ? hooks : &none;
    const uint32_t nn = side;
    const uint32_t nn_ratio = nn != 0U ? EDGE_NN_RATIO(nn) : 0U;
    const uint32_t nn_div = EDGE_NN_DIV(nn);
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
        .downsize_control = nn_div | (nn_div << 16),
        .downsize_ratio = nn_ratio | (nn_ratio << 16),
        .downsize_destination_size = nn | (nn << 16),
        .pixel_packer = TIKU_DCMIPP_PIXEL_PACKER_RGB888,
        .pitch = {nn * NN_CHANNELS, 0U, 0U},
    };

    /* The pipe's 8x downsize limit and the frame buffer bound the side. */
    if (nn < NN_MIN_SIZE || nn > EDGE_NN_MAX_SIZE || (nn % 32U) != 0U) {
        return EDGE_DCMIPP_ERR_SETUP;
    }
    if (tiku_dcmipp_arch_enable() != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_config_csi(&csi) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_csi_interrupt_enable(edge_csi_it0(csi_irqs),
                                              CSI_LANE_IT1) !=
            TIKU_DCMIPP_OK ||
        edge_hook(h->pre_isp) != 0 ||
        tiku_dcmipp_arch_isp_setup(&isp) != TIKU_DCMIPP_OK ||
        /* Pipe1 is also the ISP's front end for a coupled Pipe2. */
        tiku_dcmipp_arch_pipe_configure(PIPE1, &pipe1) != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_postprocessing_configure(PIPE1, &pipe1_post) !=
            TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_pipe_enable(PIPE1) != TIKU_DCMIPP_OK ||
        edge_hook(h->configure) != 0 ||
        tiku_dcmipp_arch_isp_enable() != TIKU_DCMIPP_OK ||
        tiku_dcmipp_arch_postprocessing_enable(PIPE1) != TIKU_DCMIPP_OK ||
        edge_hook(h->enable) != 0 ||
        tiku_dcmipp_arch_pipe_interrupt_enable(
            PIPE1, STM32N6_DCMIPP_IT_PIPE1_FRAME |
                       STM32N6_DCMIPP_IT_PIPE1_OVR |
                       STM32N6_DCMIPP_IT_AXI_TRANSFER_ERR) != TIKU_DCMIPP_OK ||
        edge_hook(h->irq) != 0 ||
        tiku_dcmipp_arch_enable_input() != TIKU_DCMIPP_OK) {
        return EDGE_DCMIPP_ERR_SETUP;
    }
    if (tiku_stm32n6570_imx335_start() != TIKU_IMX335_OK) {
        return EDGE_DCMIPP_ERR_SENSOR_START;
    }
    edge_sensor_streaming = 1U;
    return 0;
}

/* The edge apps' start: Pipe1 at the model's side, every CSI interrupt, and
 * the set-up printed on the console. */
int edge_dcmipp_start(const edge_pipe2_hooks_t *hooks) {
    const uint32_t nn = edge_nn_size();
    int rc;

    /* The Pipe1 size comes from the model: no model, no pipe. */
    if (nn == 0U) {
        TIKU_PRINTF("edge: dcmipp start before the model was set up\n");
        return EDGE_DCMIPP_ERR_SETUP;
    }
    TIKU_PRINTF("edge: pipe1 crop=%u out=%ux%u ratio=%lu div=%lu pitch=%lu\n",
                (unsigned)NN_CROP_SIZE, (unsigned)nn, (unsigned)nn,
                (unsigned long)EDGE_NN_RATIO(nn), (unsigned long)EDGE_NN_DIV(nn),
                (unsigned long)(nn * NN_CHANNELS));
    rc = edge_dcmipp_start_side(nn, hooks, EDGE_CSI_IRQ_ALL);
    if (rc == 0) {
        /* Read back: what the ISP actually runs with. */
        TIKU_PRINTF("edge: isp blc=0x%08lx excr1=0x%08lx excr2=0x%08lx\n",
                    (unsigned long)TIKU_REG32(STM32N6_DCMIPP_P1BLCCR),
                    (unsigned long)TIKU_REG32(STM32N6_DCMIPP_P1EXCR1),
                    (unsigned long)TIKU_REG32(STM32N6_DCMIPP_P1EXCR2));
    }
    return rc;
}

/* Pipe2 (640x640 stream) steps of the DCMIPP setup, moved unchanged from
 * stm32n6570_dk_edge_detect.c. edge_dcmipp_start_side() calls them at the
 * same points in the register write order as when it was one function. */
static int edge_pipe2_pre_isp(void) {
    return (tiku_dcmipp_arch_set_pipe_diff(DCMIPP_PIPEDIFF_COUPLED) !=
                TIKU_DCMIPP_OK ||
            tiku_dcmipp_arch_axi_plug_configure_pipe2() != TIKU_DCMIPP_OK)
               ? -1 : 0;
}

static int edge_pipe2_configure(void) {
    const tiku_dcmipp_pipe_config_t pipe2 = {
        .frame_rate = 0U,
        .pixel_packer = TIKU_DCMIPP_PIXEL_PACKER_RGB565,
    };
    const tiku_dcmipp_postproc_config_t pipe2_post = {
        .crop_start = EDGE_P2_CROP_X | (EDGE_P2_CROP_Y << 16),
        .crop_size = EDGE_P2_CROP_SIZE | (EDGE_P2_CROP_SIZE << 16),
        .downsize_control = EDGE_P2_DIV | (EDGE_P2_DIV << 16),
        .downsize_ratio = EDGE_P2_RATIO | (EDGE_P2_RATIO << 16),
        .downsize_destination_size = EDGE_P2_W | (EDGE_P2_H << 16),
        .pixel_packer = TIKU_DCMIPP_PIXEL_PACKER_RGB565,
        .pitch = {EDGE_P2_PITCH, 0U, 0U},
    };

    return (tiku_dcmipp_arch_postprocessing_configure(PIPE2, &pipe2_post) !=
                TIKU_DCMIPP_OK ||
            tiku_dcmipp_arch_pipe_configure(PIPE2, &pipe2) != TIKU_DCMIPP_OK ||
            /* After pipe_configure, which rewrites the crop registers from its
             * config (zero): this call also sets the crop enable bit. */
            tiku_dcmipp_arch_pipe_crop_rect(PIPE2, EDGE_P2_CROP_X,
                                            EDGE_P2_CROP_Y, EDGE_P2_CROP_SIZE,
                                            EDGE_P2_CROP_SIZE) !=
                TIKU_DCMIPP_OK) ? -1 : 0;
}

static int edge_pipe2_enable(void) {
    return (tiku_dcmipp_arch_postprocessing_enable(PIPE2) != TIKU_DCMIPP_OK ||
            tiku_dcmipp_arch_pipe_enable(PIPE2) != TIKU_DCMIPP_OK) ? -1 : 0;
}

static int edge_pipe2_irq(void) {
    return tiku_dcmipp_arch_pipe_interrupt_enable(
               PIPE2, STM32N6_DCMIPP_IT_PIPE2_FRAME |
                          STM32N6_DCMIPP_IT_PIPE2_OVR) != TIKU_DCMIPP_OK
               ? -1 : 0;
}

const edge_pipe2_hooks_t edge_pipe2_640_hooks = {
    .pre_isp = edge_pipe2_pre_isp,
    .configure = edge_pipe2_configure,
    .enable = edge_pipe2_enable,
    .irq = edge_pipe2_irq,
};

/* Arm the Pipe1 snapshot into the NN input frame. */
int edge_arm_nn(void) {
    const tiku_dcmipp_plane_address_t out1 = {
        .plane = {(uintptr_t)edge_nn_in, 0U, 0U},
        .count = 1U,
    };

    /* Drop any stale cache lines so they cannot be evicted over the frame the
     * DCMIPP writes. */
    tiku_stm32n6_dcache_invalidate(edge_nn_in, edge_nn_frame_bytes());
    return tiku_dcmipp_arch_pipe_start_capture(PIPE1, &out1, 0U,
                                               DCMIPP_CAPTURE_SNAPSHOT) ==
           TIKU_DCMIPP_OK ? 0 : -1;
}

/* Account for one DCMIPP event. Returns the GOT_* bit of a pipe that completed
 * a frame, -1 on a fatal bus or overrun error (code to *code), else 0. Lane
 * control and corrected-ECC errors are counted but never fatal. */
int edge_dcmipp_event(tiku_event_data_t data, uint32_t *csi_errors,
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
static edge_nn_t edge_nn;

tiku_npu_model_t *edge_pipeline_model(void) {
    return &edge_model;
}

int edge_npu_run(void) {
    return tiku_npu_run(&edge_model, edge_run_in, edge_run_out);
}

const edge_nn_t *edge_nn_info(void) {
    return &edge_nn;
}

edge_pp_input_t *edge_pp_input(void) {
    return &edge_pp_in;
}

const uint8_t *edge_nn_frame(void) {
    return edge_nn_in;
}

uint32_t edge_nn_size(void) {
    return edge_nn.size;
}

size_t edge_nn_frame_bytes(void) {
    return (size_t)edge_nn.size * edge_nn.size * NN_CHANNELS;
}

uint32_t edge_cycles(void) {
    return tiku_cycles_now();
}

/* Tenths of a millisecond, at the kernel's measured cycle rate. */
unsigned long edge_cycles_to_ms10(uint32_t cycles) {
    uint32_t hz = tiku_cycles_hz();

    return hz != 0U ? (unsigned long)(((unsigned long long)cycles * 10000ULL) /
                                      hz)
                    : 0UL;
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

/* Initialise the NPU, install the model and check it takes a square uint8 or
 * int8 RGB image of a supported side (see edge_pipeline.h). Returns 0, or a
 * negative step code. The model I/O is printed either way so a mismatch can be
 * seen. edge_nn.size stays 0 unless every check passed. */
int edge_npu_setup(void) {
    unsigned i;
    uint32_t size;
    int rc;

    edge_nn.size = 0U;
    rc = tiku_npu_init();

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

        if (t->shape[0] == 1U && t->shape[1] == t->shape[2] &&
            t->shape[3] == NN_CHANNELS) {
            edge_nn.in_nchw = 0U;
            size = t->shape[2];
        } else if (t->shape[0] == 1U && t->shape[1] == NN_CHANNELS &&
                   t->shape[2] == t->shape[3]) {
            edge_nn.in_nchw = 1U;
            size = t->shape[3];
        } else {
            TIKU_PRINTF("edge: model input is not a square 3-channel image\n");
            return -24;
        }
        if (!EDGE_PP_SIZE_OK((int)size) || size < NN_MIN_SIZE ||
            size > EDGE_NN_MAX_SIZE) {
            TIKU_PRINTF("edge: model input side %lu unsupported (multiple of "
                        "32 in %u..%u)\n", (unsigned long)size,
                        (unsigned)NN_MIN_SIZE, (unsigned)EDGE_NN_MAX_SIZE);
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
        const uint32_t rows = (uint32_t)EDGE_PP_ROWS_FOR(size);

        if (edge_io.output_count != 1U || t->type != TIKU_NPU_TENSOR_INT8 ||
            t->rank != 3U || t->shape[0] != 1U ||
            t->shape[1] != rows || t->shape[2] != EDGE_OUT_COLS) {
            TIKU_PRINTF("edge: model output is not one int8 [1,%lu,%u]\n",
                        (unsigned long)rows, (unsigned)EDGE_OUT_COLS);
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
    edge_pp_in.input_size = (int)size;
    edge_nn.size = (uint16_t)size;
    TIKU_PRINTF("edge: decode score_thr_pct=%d iou_pct=%d max_out=%d\n",
                (int)(EDGE_SCORE_THR * 100.0f + 0.5f),
                (int)(EDGE_NMS_IOU * 100.0f + 0.5f), (int)EDGE_MAX_DETS);
    TIKU_PRINTF("edge: model ready, size=%lu rows=%lu, input %s %s, %s order, "
                "buffer owned by the model\n", (unsigned long)size,
                (unsigned long)EDGE_PP_ROWS_FOR(size),
                edge_nn.in_type == TIKU_NPU_TENSOR_INT8 ? "int8" : "uint8",
                edge_nn.in_nchw ? "NCHW" : "NHWC",
                EDGE_NN_SWAP_RB ? "BGR" : "RGB");
    return 0;
}

/* Convert Pipe1's RGB888 frame into the model's input tensor: channel order,
 * layout (NHWC or NCHW) and quantisation (q = pixel + zero_point, clamped; the
 * ST models take 0..255 pixels with the scale folded in). */
static inline uint8_t edge_quant(uint8_t v, int zp, int lo, int hi) {
    int q = (int)v + zp;

    return (uint8_t)(q < lo ? lo : (q > hi ? hi : q));
}

/* The model state is read into locals once: dst is a uint8_t pointer, so
 * every store through it may alias edge_nn and would force reloads. The frame
 * is walked by pointer, so the cost does not depend on the side being a
 * compile-time constant. */
void edge_prepare_input(void) {
    const uint8_t *px = edge_nn_in;
    const int lo = edge_nn.in_type == TIKU_NPU_TENSOR_INT8 ? -128 : 0;
    const int hi = edge_nn.in_type == TIKU_NPU_TENSOR_INT8 ? 127 : 255;
    const int zp = (int)edge_nn.in_zero_point;
    uint8_t *const dst = edge_nn.in_buf;
    const size_t in_bytes = edge_nn.in_bytes;
    const uint32_t plane = (uint32_t)edge_nn.size * edge_nn.size;
    /* Source byte of model channel 0, 1, 2 within a pixel. */
    const unsigned s0 = EDGE_NN_SWAP_RB ? 2U : 0U;
    const unsigned s2 = EDGE_NN_SWAP_RB ? 0U : 2U;
    uint32_t i;

    /* The DCMIPP wrote the frame behind the cache. */
    tiku_stm32n6_dcache_invalidate(edge_nn_in, edge_nn_frame_bytes());
    if (edge_nn.in_nchw) {
        uint8_t *d0 = dst;
        uint8_t *d1 = dst + plane;
        uint8_t *d2 = dst + 2U * plane;

        for (i = 0U; i < plane; ++i, px += NN_CHANNELS) {
            d0[i] = edge_quant(px[s0], zp, lo, hi);
            d1[i] = edge_quant(px[1], zp, lo, hi);
            d2[i] = edge_quant(px[s2], zp, lo, hi);
        }
    } else {
        uint8_t *d = dst;

        for (i = 0U; i < plane; ++i, px += NN_CHANNELS, d += NN_CHANNELS) {
            d[0] = edge_quant(px[s0], zp, lo, hi);
            d[1] = edge_quant(px[1], zp, lo, hi);
            d[2] = edge_quant(px[s2], zp, lo, hi);
        }
    }
    /* The NPU reads the tensor from memory. */
    tiku_stm32n6_dcache_clean(dst, in_bytes);
}

/* Min, max and a checksum of one output tensor (8-bit types: signed/unsigned
 * min and max; the checksum covers the raw bytes). */
void edge_output_stats(unsigned o, int *mn, int *mx, uint32_t *crc) {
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

#endif /* edge apps */
