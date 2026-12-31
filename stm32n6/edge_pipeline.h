/**
 * @file edge_pipeline.h
 * @brief Camera (IMX335 -> DCMIPP Pipe1) and NPU code shared by the
 *        STM32N6570-DK edge apps (edge_detect, edge_bench).
 *
 * Moved out of stm32n6570_dk_edge_detect.c with no change in behaviour. The
 * state (model, NN input frame, model I/O) is file-static in edge_pipeline.c;
 * apps reach it through the accessors below.
 *
 * edge_dcmipp_start() runs the sensor, CSI, ISP and Pipe1 setup and calls the
 * optional edge_pipe2_hooks_t at the points where edge_detect configures its
 * second pipe, so the register write order is the same as before the split.
 * edge_pipe2_640_hooks is that second pipe: the 640x640 RGB888 stream that
 * edge_detect shows on the panel and the harness's offload variant sends
 * (harness_offload_plan.md).  edge_dcmipp_start_side() is the silent core the
 * harness uses: no console output, Pipe1 size and CSI interrupts from the
 * caller.
 */

#ifndef EDGE_PIPELINE_H_
#define EDGE_PIPELINE_H_

#include <stddef.h>
#include <stdint.h>

#include "tiku.h"
#include <interfaces/npu/tiku_npu.h>
#include "edge_postprocess.h"

/* IMX335 profile is 2592x1944. */
#define SENSOR_WIDTH        2592U
#define SENSOR_HEIGHT       1944U

/* Pipe1: model input. The centre 1536x1536 crop is downsized to the model's
 * square input side, read from the model at run time (edge_npu_setup). The
 * crop is the same at every size, so the field of view is too. 1536 -> 192 is
 * the pipe's 8x downsize limit, so 192 is the smallest supported side. */
#define NN_CROP_SIZE        1536U
#define NN_CROP_X           ((SENSOR_WIDTH - NN_CROP_SIZE) / 2U)
#define NN_CROP_Y           ((SENSOR_HEIGHT - NN_CROP_SIZE) / 2U)
#define NN_CHANNELS         3U
#define NN_MIN_SIZE         192U

/* Largest model side the build supports: sizes the Pipe1 frame buffer in
 * AXISRAM1 (size * size * 3 bytes, 307,200 at 320). */
#ifndef EDGE_NN_MAX_SIZE
#define EDGE_NN_MAX_SIZE    320U
#endif
_Static_assert(EDGE_NN_MAX_SIZE % 32U == 0U &&
               EDGE_NN_MAX_SIZE >= NN_MIN_SIZE &&
               EDGE_NN_MAX_SIZE <= NN_CROP_SIZE,
               "EDGE_NN_MAX_SIZE must be a multiple of 32 in 192..1536");

/* Pipe1 downsize of the crop to a side of s pixels (s >= NN_MIN_SIZE):
 * ratio = ceil(8192 * (src - 1) / dst), divider = ceil(1024 * dst / src). */
#define EDGE_NN_RATIO(s)    ((8192U * (NN_CROP_SIZE - 1U) + (s) - 1U) / (s))
#define EDGE_NN_DIV(s)      ((1024U * (s) + NN_CROP_SIZE - 1U) / NN_CROP_SIZE)

/* Pipe2: centre 1944x1944 crop (the full sensor height), downsized 3.04x to
 * 640x640 RGB888, R, G, B in memory (as the harness's frame). */
#define EDGE_P2_CROP_SIZE   1944U
#define EDGE_P2_CROP_X      ((SENSOR_WIDTH - EDGE_P2_CROP_SIZE) / 2U)
#define EDGE_P2_CROP_Y      0U
#define EDGE_P2_W           640U
#define EDGE_P2_H           640U
#define EDGE_P2_PITCH       (EDGE_P2_W * 3U) /* RGB888 */
#define EDGE_P2_BYTES       (EDGE_P2_PITCH * EDGE_P2_H)
/* ratio = ceil(8192 * (src - 1) / dst), divider = ceil(1024 * dst / src). */
#define EDGE_P2_RATIO       ((8192U * (EDGE_P2_CROP_SIZE - 1U) + EDGE_P2_W - 1U) / \
                             EDGE_P2_W)
#define EDGE_P2_DIV         ((1024U * EDGE_P2_W + EDGE_P2_CROP_SIZE - 1U) / \
                             EDGE_P2_CROP_SIZE)

/* CSI interrupts for edge_dcmipp_start_side(). ALL: frame start/end and every
 * error (the edge apps). ERRORS: errors only, no per-frame interrupts and no
 * corrected-ECC ones, for a build that times a region while the sensor
 * streams (the harness counts every interrupt in REGION_NPU). The D-PHY lane
 * interrupts are on in both. */
#define EDGE_CSI_IRQ_ALL    0U
#define EDGE_CSI_IRQ_ERRORS 1U

/* COCO model output: one row per grid cell (EDGE_PP_ROWS_FOR(size) rows), 85
 * channels per row (tx, ty, tw, th, obj, 80 classes). */
#define EDGE_OUT_COLS       85U

#define EDGE_MAX_DETS       EDGE_PP_MAX_OUT
/* 0.50, above the decoder's 0.40 default: at 0.40 the M6 runs drew one-off
 * boxes on empty areas (a 0.48 "chair" on nothing) and low-confidence
 * near-class guesses (bins as "cup" at 0.42-0.53). */
#ifndef EDGE_SCORE_THR
#define EDGE_SCORE_THR      0.50f
#endif
#ifndef EDGE_NMS_IOU
#define EDGE_NMS_IOU        EDGE_PP_IOU_THR
#endif

/* Bits returned by edge_dcmipp_event(): the pipe that completed a frame. */
#define GOT_NN              0x1U
#define GOT_DISP            0x2U

/* Optional Pipe2 steps of edge_dcmipp_start(), called at the points where the
 * original single function configured Pipe2. Any member may be NULL; all
 * NULL (or a NULL table) gives a Pipe1-only setup. Each returns 0 on
 * success. In order of the register writes:
 *
 *   pre_isp    pipe coupling and Pipe2 AXI plug, before the ISP is set up
 *   configure  Pipe2 postprocessing, pipe config and crop; Pipe1 is already
 *              configured and enabled
 *   enable     Pipe2 postprocessing and pipe enable, after the ISP and the
 *              Pipe1 postprocessing are enabled
 *   irq        Pipe2 interrupts, after the Pipe1 ones
 */
typedef struct {
    int (*pre_isp)(void);
    int (*configure)(void);
    int (*enable)(void);
    int (*irq)(void);
} edge_pipe2_hooks_t;

/** The 640x640 R, G, B Pipe2 stream (EDGE_P2_*), coupled to Pipe1. Capture it
 *  with tiku_dcmipp_arch_pipe_start_capture(PIPE2, ...). */
extern const edge_pipe2_hooks_t edge_pipe2_640_hooks;

/* ---- sensor and DCMIPP --------------------------------------------------- */

/** Power the module and program the sensor, leaving it in standby. 0 or -1. */
int edge_sensor_init(void);

/** What edge_dcmipp_start() and edge_dcmipp_start_side() return on failure;
 *  0 is success. */
enum {
    EDGE_DCMIPP_ERR_SETUP        = -1,  /* DCMIPP setup, bad side or no model */
    EDGE_DCMIPP_ERR_SENSOR_START = -2,  /* the sensor did not start */
};

/** Configure the receiver, the ISP and Pipe1 (plus whatever the hooks add),
 *  enable the input and start the sensor. Pipe1's output size comes from the
 *  model, so edge_npu_setup() must have succeeded first. 0 or
 *  EDGE_DCMIPP_ERR_*. */
int edge_dcmipp_start(const edge_pipe2_hooks_t *hooks);

/** The same without console output: Pipe1 at side x side (a multiple of 32
 *  in NN_MIN_SIZE..EDGE_NN_MAX_SIZE; it also feeds the ISP of a coupled
 *  Pipe2, and need never be armed), CSI interrupts EDGE_CSI_IRQ_ALL or
 *  EDGE_CSI_IRQ_ERRORS. 0 or EDGE_DCMIPP_ERR_*. */
int edge_dcmipp_start_side(uint32_t side, const edge_pipe2_hooks_t *hooks,
                           uint32_t csi_irqs);

/** Stop the sensor if it is streaming. */
void edge_sensor_stop(void);

/** Disable the DCMIPP input, Pipe1 (and Pipe2 if @p pipe2) and the CSI
 *  interrupts. */
void edge_dcmipp_stop(int pipe2);

/** Camera module reset and power off, and close the I2C bus. */
void edge_camera_power_off(void);

/** Arm the Pipe1 snapshot into the NN input frame. 0 or -1. */
int edge_arm_nn(void);

/** Account for one DCMIPP event. Returns GOT_NN or GOT_DISP for a pipe that
 *  completed a frame, -1 on a fatal bus or overrun error (code to *code),
 *  else 0. CSI lane errors are counted into *csi_errors but never fatal. */
int edge_dcmipp_event(tiku_event_data_t data, uint32_t *csi_errors, int *code);

/* ---- NPU ----------------------------------------------------------------- */

/** What edge_npu_setup() learnt about the model. */
typedef struct {
    uint16_t size;                      /* square input side, 0 before setup */
    uint8_t in_type;
    int32_t in_zero_point;
    uint8_t in_nchw;
    uint8_t *in_buf;
    size_t in_bytes;
    uint16_t out_count;
    uint8_t out_type[TIKU_NPU_MODEL_MAX_IO];
    const uint8_t *out_buf[TIKU_NPU_MODEL_MAX_IO];
    size_t out_bytes[TIKU_NPU_MODEL_MAX_IO];
} edge_nn_t;

/** Initialise the NPU, install the model and check its input and output.
 *  The input must be square, 3 channels, a side that is a multiple of 32 in
 *  NN_MIN_SIZE..EDGE_NN_MAX_SIZE; the output [1, EDGE_PP_ROWS_FOR(side), 85].
 *  0, or a negative step code (-20 .. -26). */
int edge_npu_setup(void);

/** The model object (for unload, last_error and NPU_DONE matching). */
tiku_npu_model_t *edge_pipeline_model(void);

/** Start one inference on the model's own buffers. A TIKU_NPU_OK or error
 *  code from tiku_npu_run(). */
int edge_npu_run(void);

const edge_nn_t *edge_nn_info(void);
edge_pp_input_t *edge_pp_input(void);
/** The Pipe1 RGB888 frame: edge_nn_size()^2 pixels, row pitch size * 3. */
const uint8_t *edge_nn_frame(void);

/** The model's square input side (0 before edge_npu_setup succeeded). */
uint32_t edge_nn_size(void);

/** Bytes of the Pipe1 frame at the model's size. */
size_t edge_nn_frame_bytes(void);

/** Convert Pipe1's RGB888 frame into the model's input tensor. */
void edge_prepare_input(void);

/** Min, max and FNV checksum of one output tensor. */
void edge_output_stats(unsigned o, int *mn, int *mx, uint32_t *crc);

/* ---- timing -------------------------------------------------------------- */

uint32_t edge_cycles(void);
/** Tenths of a millisecond, at the kernel's measured cycle rate. */
unsigned long edge_cycles_to_ms10(uint32_t cycles);

#endif /* EDGE_PIPELINE_H_ */
