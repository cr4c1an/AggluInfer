cmake_minimum_required(VERSION 3.16)
project(AggluInfer LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(aggluinfer_gate native/gate_cli.cpp)
target_include_directories(aggluinfer_gate PRIVATE include third_party/nlohmann)
if(MSVC)
    target_compile_options(aggluinfer_gate PRIVATE /utf-8)
endif()
if(UNIX)
    target_link_options(aggluinfer_gate PRIVATE -Wl,--build-id=none)
endif()

option(AGGLU_BUILD_TRANSLATOR "Build the Android MNN integration worker" OFF)
set(MNN_SOURCE_DIR "" CACHE PATH "MNN source tree with the AggluInfer overlay")
set(MNN_LIBRARY "" CACHE FILEPATH "Matching Android libMNN.so")
if(AGGLU_BUILD_TRANSLATOR)
    if(NOT EXISTS "${MNN_SOURCE_DIR}/source/core/KVMeta.hpp" OR NOT EXISTS "${MNN_LIBRARY}")
        message(FATAL_ERROR "Set MNN_SOURCE_DIR and MNN_LIBRARY; see docs/build.md")
    endif()
    add_executable(aggluinfer_translate native/translation_worker.cpp)
    target_include_directories(aggluinfer_translate PRIVATE include third_party/nlohmann
        "${MNN_SOURCE_DIR}/include" "${MNN_SOURCE_DIR}/source"
        "${MNN_SOURCE_DIR}/schema/current"
        "${MNN_SOURCE_DIR}/3rd_party" "${MNN_SOURCE_DIR}/3rd_party/half"
        "${MNN_SOURCE_DIR}/3rd_party/flatbuffers/include"
        "${MNN_SOURCE_DIR}/transformers/llm/engine/include"
        "${MNN_SOURCE_DIR}/transformers/llm/engine/src")
    target_compile_options(aggluinfer_translate PRIVATE -O3 -fno-rtti)
    target_link_libraries(aggluinfer_translate PRIVATE "${MNN_LIBRARY}" dl m)
    target_link_options(aggluinfer_translate PRIVATE -static-libstdc++ -Wl,--build-id=none)
endif()

option(AGGLU_BUILD_ANDROID_BRIDGE "Build the loopback adapter for the Android app" OFF)
if(AGGLU_BUILD_ANDROID_BRIDGE)
    add_executable(aggluinfer_bridge native/android_bridge.cpp)
    target_include_directories(aggluinfer_bridge PRIVATE include third_party/nlohmann
        third_party/mnn/transformers/llm/engine/src)
    find_package(Threads REQUIRED)
    target_link_libraries(aggluinfer_bridge PRIVATE Threads::Threads)
    if(UNIX)
        target_link_libraries(aggluinfer_bridge PRIVATE dl)
        target_link_options(aggluinfer_bridge PRIVATE -Wl,--build-id=none)
    endif()
endif()

include(CTest)
if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        add_test(NAME gate_behaviour COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gate.py" "$<TARGET_FILE:aggluinfer_gate>")
    endif()
endif()
