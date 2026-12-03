# TFLM size probe: loads one int8 student (src/model_<P13_MODEL>.h, written by
# scripts/export_tflite.py), allocates its tensor arena and runs one inference.
cmake_minimum_required(VERSION 3.20.0)
if(P13_PCM_FIXTURE_DIR)
  list(APPEND EXTRA_CONF_FILE "${CMAKE_CURRENT_SOURCE_DIR}/pcm.conf")
endif()
if(P13_PCM_USB)
  list(APPEND EXTRA_CONF_FILE "${CMAKE_CURRENT_SOURCE_DIR}/usb.conf")
endif()
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(tflm_probe)

set(P13_MODEL ds_w025 CACHE STRING "student header src/model_<name>.h")
set(P13_ARENA_KB 200 CACHE STRING "reserved tensor arena, KB")
set(P13_BLOCK_FRAMES 1 CACHE STRING "number of interior feature frames to print")
target_compile_definitions(app PRIVATE
  "P13_MODEL_HEADER=\"model_${P13_MODEL}.h\"" P13_ARENA_KB=${P13_ARENA_KB} P13_BLOCK_FRAMES=${P13_BLOCK_FRAMES})
target_sources(app PRIVATE src/main.cpp)

if(P13_COURSE_COMMON)
  target_sources(app PRIVATE "${P13_COURSE_COMMON}/arduino_bootloader_touch.c")
endif()

if(P13_PCM_FIXTURE_DIR)
  target_compile_definitions(app PRIVATE P13_PCM_PROBE)
  target_include_directories(app PRIVATE "${P13_PCM_FIXTURE_DIR}")
  target_sources(app PRIVATE src/pcm_probe.cpp)
endif()

if(P13_PACED_REPLAY)
  target_compile_definitions(app PRIVATE P13_PACED_REPLAY)
  target_include_directories(app PRIVATE ../app/src)
  target_sources(app PRIVATE src/pcm_replay.cpp ../app/src/pcm_ring.c)
endif()

if(P13_PCM_USB)
  target_compile_definitions(app PRIVATE P13_PCM_USB)
endif()

if(P13_PCM_STREAM)
  target_compile_definitions(app PRIVATE P13_PCM_STREAM)
endif()
