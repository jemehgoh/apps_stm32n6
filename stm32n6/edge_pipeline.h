/**
 * @file edge_pipeline.h
 * @brief Camera (IMX335 -> DCMIPP Pipe1) and NPU code shared by the
 *        STM32N6570-DK edge apps (edge_detect, edge_bench).
 *
 * Moved out of stm32n6570_dk_edge_detect.c with no change in behaviour. The
 * state (model, NN input frame, model I/O) is file-static in edge_pipeline.c;
 * apps reach it through the accessors below.
 *
 * Pipe2 (the display stream) is not part of this file. edge_dcmipp_start()
 * runs the sensor, CSI, ISP and Pipe1 setup and calls the optional
 * edge_pipe2_hooks_t at the points where edge_detect configures its second
 * pipe, so the register write order is the same as before the split.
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
#define NN_CHANNELS         3U

/* COCO model output: one row per grid cell (24x24 + 12x12 + 6x6), 85 channels
 * per row (tx, ty, tw, th, obj, 80 classes). */
#define EDGE_OUT_ROWS       756U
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

/* ---- sensor and DCMIPP --------------------------------------------------- */

/** Power the module and program the sensor, leaving it in standby. 0 or -1. */
int edge_sensor_init(void);

/** Configure the receiver, the ISP and Pipe1 (plus whatever the hooks add),
 *  enable the input and start the sensor. 0, -1 (DCMIPP setup) or -2 (sensor
 *  start). */
int edge_dcmipp_start(const edge_pipe2_hooks_t *hooks);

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
 *  0, or a negative step code (-20 .. -26). */
int edge_npu_setup(void);

/** The model object (for unload, last_error and NPU_DONE matching). */
tiku_npu_model_t *edge_pipeline_model(void);

/** Start one inference on the model's own buffers. A TIKU_NPU_OK or error
 *  code from tiku_npu_run(). */
int edge_npu_run(void);

const edge_nn_t *edge_nn_info(void);
edge_pp_input_t *edge_pp_input(void);
const uint8_t *edge_nn_frame(void);

/** Convert Pipe1's RGB888 frame into the model's input tensor. */
void edge_prepare_input(void);

/** Min, max and FNV checksum of one output tensor. */
void edge_output_stats(unsigned o, int *mn, int *mx, uint32_t *crc);

/* ---- timing -------------------------------------------------------------- */

uint32_t edge_cycles(void);
/** Tenths of a millisecond, at the kernel's measured cycle rate. */
unsigned long edge_cycles_to_ms10(uint32_t cycles);

#endif /* EDGE_PIPELINE_H_ */
