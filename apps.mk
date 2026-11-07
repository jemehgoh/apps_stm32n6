# STM32N6570-DK camera preview smoke test. Select BOARD=stm32n6570_dk.
ifeq ($(TIKU_BOARD_DEFINE),$(BOARD_DEFINE_stm32n6570_dk))
ifneq ($(TIKU_STM32N6_DK_TFT_TEST_ENABLE),1)
ifneq ($(TIKU_STM32N6_DK_TFT_COLORCYCLE_TEST_ENABLE),1)
ifneq ($(TIKU_STM32N6_DK_DCMIPP_CSI192_TEST_ENABLE),1)
ifneq ($(TIKU_STM32N6_DK_IMX335_TEST_ENABLE),1)
ifneq ($(TIKU_STM32N6_DK_DCMIPP_CAPTURE_TEST_ENABLE),1)
ifneq ($(TIKU_STM32N6_DK_DCMIPP_PIPE2_640_TEST_ENABLE),1)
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
endif
endif
