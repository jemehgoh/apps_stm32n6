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

# STM32N6570-DK serial harness (harness_protocol.md): the edge pipeline fed
# with tensors from a host over the ST-LINK VCP.  Select BOARD=stm32n6570_dk
# TIKU_STM32N6_DK_HARNESS_ENABLE=1 TIKU_SHELL_ENABLE=0.
ifeq ($(TIKU_BOARD_DEFINE),$(BOARD_DEFINE_stm32n6570_dk))
ifeq ($(TIKU_STM32N6_DK_HARNESS_ENABLE),1)
APPL_SRCS += apps/stm32n6/stm32n6570_dk_harness.c apps/stm32n6/harness_hw.c
APPL_SRCS += apps/stm32n6/edge_postprocess.c
APPL_CFLAGS += -DTIKU_APP_STM32N6570_DK_HARNESS=1
APPL_CFLAGS += -DHS_GIT_SHA=\"$(shell git rev-parse HEAD 2>/dev/null)\"
endif
endif

endif # TIKU_TESTS_ENABLE
