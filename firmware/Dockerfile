# P13 firmware toolchain. Extends the course image (Zephyr 4.4.2, west 1.5.0, Zephyr
# SDK, Nordic HAL) built by the course `./zephyr setup`, and adds
# TensorFlow Lite Micro, CMSIS-NN and its CMSIS-DSP dependency at the
# course manifest revisions.
FROM m202a-zephyr:4.4.2
WORKDIR /opt/workspace
RUN west config manifest.project-filter -- +tflite-micro,+cmsis-nn,+cmsis-dsp \
    && west update --narrow -o=--depth=1 tflite-micro cmsis-nn cmsis-dsp
WORKDIR /work
