cmake_minimum_required(VERSION 3.20.0)
set(probe ${CMAKE_CURRENT_SOURCE_DIR}/../tflm_probe)
set(CONF_FILE "${probe}/prj.conf;${probe}/pcm.conf;${probe}/usb.conf;${CMAKE_CURRENT_SOURCE_DIR}/batch.conf")
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(p13_batch)
target_sources(app PRIVATE batch.cpp ${probe}/src/main.cpp ${probe}/src/pcm_probe.cpp
  ${probe}/src/pcm_replay.cpp ../app/src/pcm_ring.c)
set_source_files_properties(${probe}/src/main.cpp PROPERTIES COMPILE_DEFINITIONS "main=p13_probe_main")
target_include_directories(app PRIVATE . /out ../app/src)
target_compile_definitions(app PRIVATE P13_PCM_PROBE P13_PACED_REPLAY P13_PCM_USB P13_PCM_STREAM
  P13_BLOCK_FRAMES=5 P13_ARENA_KB=80 P13_MODEL_HEADER="model_ds_w0125_window2_block5.h")
