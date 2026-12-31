# Apps overlay for the STM32N6570-DK.
#
# An image holds either apps or firmware tests, never both: each registers
# autostart processes.  The main Makefile does not include this file when
# TIKU_TESTS_ENABLE=1, and the guard below repeats that for any other include.
ifneq ($(TIKU_TESTS_ENABLE),1)

# STM32N6570-DK camera preview smoke test. Select BOARD=stm32n6570_dk.
ifeq ($(TIKU_BOARD_DEFINE),$(BOARD_DEFINE_stm32n6570_dk))
ifneq ($(TIKU_STM32N6_DK_EDGE_DETECT_ENABLE),1)
ifneq ($(TIKU_STM32N6_DK_HARNESS_ENABLE),1)
ifneq ($(TIKU_STM32N6_DK_EDGE_BENCH_ENABLE),1)
ifneq ($(TIKU_STM32N6_DK_EDGE_BENCH_OFFLOAD_ENABLE),1)
# TIKU_STM32N6_DK_CAMERA_PREVIEW_DISABLE=1 builds without the preview app
# (e.g. when only flashing a model).
ifneq ($(TIKU_STM32N6_DK_CAMERA_PREVIEW_DISABLE),1)
APPL_SRCS += apps/stm32n6/stm32n6570_dk_camera_preview.c
APPL_SRCS += drivers/stm32n6/imx335/tiku_stm32n6570_imx335.c
APPL_CFLAGS += -DTIKU_APP_STM32N6570_DK_CAMERA_PREVIEW=1
endif
endif
endif
endif
endif
endif

# STM32N6570-DK edge detection app (IMX335 -> DCMIPP -> LTDC, stage M3: timed
# capture and display). Select BOARD=stm32n6570_dk TIKU_STM32N6_DK_EDGE_DETECT_ENABLE=1.
ifeq ($(TIKU_BOARD_DEFINE),$(BOARD_DEFINE_stm32n6570_dk))
ifeq ($(TIKU_STM32N6_DK_EDGE_DETECT_ENABLE),1)
APPL_SRCS += apps/stm32n6/stm32n6570_dk_edge_detect.c apps/stm32n6/edge_postprocess.c
APPL_SRCS += apps/stm32n6/edge_pipeline.c
APPL_SRCS += drivers/stm32n6/imx335/tiku_stm32n6570_imx335.c
APPL_CFLAGS += -DTIKU_APP_STM32N6570_DK_EDGE_DETECT=1
endif
endif

# STM32N6570-DK pipeline bench (edge_bench_plan.md): the edge pipeline without
# the display, with stage markers for an external logic analyser.  Select
# BOARD=stm32n6570_dk TIKU_STM32N6_DK_EDGE_BENCH_ENABLE=1.
ifeq ($(TIKU_BOARD_DEFINE),$(BOARD_DEFINE_stm32n6570_dk))
ifeq ($(TIKU_STM32N6_DK_EDGE_BENCH_ENABLE),1)
APPL_SRCS += apps/stm32n6/stm32n6570_dk_edge_bench.c apps/stm32n6/edge_postprocess.c
APPL_SRCS += apps/stm32n6/edge_pipeline.c
APPL_SRCS += drivers/stm32n6/imx335/tiku_stm32n6570_imx335.c
APPL_CFLAGS += -DTIKU_APP_STM32N6570_DK_EDGE_BENCH=1
endif
endif

# Its offload variant (edge_bench_offload_plan.md): Pipe2 640x640, the
# discriminator, UDP offload and a third marker, P3.  Select
# BOARD=stm32n6570_dk TIKU_STM32N6_DK_EDGE_BENCH_OFFLOAD_ENABLE=1.
ifeq ($(TIKU_BOARD_DEFINE),$(BOARD_DEFINE_stm32n6570_dk))
ifeq ($(TIKU_STM32N6_DK_EDGE_BENCH_OFFLOAD_ENABLE),1)
APPL_SRCS += apps/stm32n6/stm32n6570_dk_edge_bench_offload.c apps/stm32n6/edge_postprocess.c
APPL_SRCS += apps/stm32n6/edge_pipeline.c apps/stm32n6/edge_offload.c
APPL_SRCS += drivers/stm32n6/imx335/tiku_stm32n6570_imx335.c
APPL_CFLAGS += -DTIKU_APP_STM32N6570_DK_EDGE_BENCH_OFFLOAD=1
# Shorter than edge_offload.c's default of 1000 ms, so that a cycle whose
# results never come ends soon. At 320 it still takes about 1000 ms and may
# overrun its period; the bench counts that.
HS_OFF_RESULT_TIMEOUT_MS ?= 250
endif
endif

# STM32N6570-DK serial harness (harness_protocol.md): the edge pipeline fed
# with tensors from a host over the ST-LINK VCP.  Select BOARD=stm32n6570_dk
# TIKU_STM32N6_DK_HARNESS_ENABLE=1 TIKU_SHELL_ENABLE=0.
ifeq ($(TIKU_BOARD_DEFINE),$(BOARD_DEFINE_stm32n6570_dk))
ifeq ($(TIKU_STM32N6_DK_HARNESS_ENABLE),1)
APPL_SRCS += apps/stm32n6/stm32n6570_dk_harness.c apps/stm32n6/harness_hw.c
APPL_SRCS += apps/stm32n6/edge_postprocess.c
APPL_CFLAGS += -DTIKU_APP_STM32N6570_DK_HARNESS=1
APPL_CFLAGS += -DHS_GIT_SHA=\"$(shell git rev-parse HEAD 2>/dev/null)\"
# Offload variant (harness_offload_plan.md): TIKU_STM32N6_DK_HARNESS_OFFLOAD=1
# adds the 640x640 dataset frame (FRAME_HDR), its resize into the model input,
# the discriminator and the UDP offload.
ifeq ($(TIKU_STM32N6_DK_HARNESS_OFFLOAD),1)
APPL_SRCS += apps/stm32n6/harness_offload.c apps/stm32n6/edge_resize.c
APPL_SRCS += apps/stm32n6/edge_offload.c
APPL_CFLAGS += -DHS_OFFLOAD=1 -DHS_HAVE_DISC=1
edge_off_app := 1
endif
endif
ifeq ($(TIKU_STM32N6_DK_EDGE_BENCH_OFFLOAD_ENABLE),1)
edge_off_app := 1
endif

# The laptop end of the offload, for both offload variants (edge_offload.c):
# default 169.254.85.18:9000, device port 9100; the N6's own address is IP=.
# The make variables HS_OFF_* set the C macros EDGE_OFF_*.
ifeq ($(edge_off_app),1)
APPL_CFLAGS += -DEDGE_OFFLOAD=1
hs_comma := ,
ifdef HS_OFF_PEER_IP
APPL_CFLAGS += -DEDGE_OFF_PEER_IP="{$(subst .,$(hs_comma),$(HS_OFF_PEER_IP))}"
endif
ifdef HS_OFF_PEER_PORT
APPL_CFLAGS += -DEDGE_OFF_PEER_PORT=$(HS_OFF_PEER_PORT)U
endif
ifdef HS_OFF_LOCAL_PORT
APPL_CFLAGS += -DEDGE_OFF_LOCAL_PORT=$(HS_OFF_LOCAL_PORT)U
endif
ifdef HS_OFF_RESULT_TIMEOUT_MS
APPL_CFLAGS += -DEDGE_OFF_RESULT_TIMEOUT_MS=$(HS_OFF_RESULT_TIMEOUT_MS)U
endif
endif
endif

endif # TIKU_TESTS_ENABLE
