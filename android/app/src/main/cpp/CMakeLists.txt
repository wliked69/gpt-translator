cmake_minimum_required(VERSION 3.22)

project("longyu_jni" VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED LLAMA_SRC)
    message(FATAL_ERROR "请通过 -DLLAMA_SRC=<path> 指定 llama.cpp 源码路径")
endif()

if(DEFINED ANDROID_ABI)
    message(STATUS "Building Longyu Android JNI for ABI: ${ANDROID_ABI}")
    if(ANDROID_ABI STREQUAL "arm64-v8a")
        set(GGML_SYSTEM_ARCH "ARM" CACHE STRING "" FORCE)
    endif()
endif()

add_subdirectory(${LLAMA_SRC} build-llama)

add_library(longyu_jni SHARED
    longyu_jni.cpp
)

target_include_directories(longyu_jni PRIVATE
    ${LLAMA_SRC}
    ${LLAMA_SRC}/common
    ${LLAMA_SRC}/include
    ${LLAMA_SRC}/ggml/include
    ${LLAMA_SRC}/ggml/src
)

target_link_libraries(longyu_jni PRIVATE
    llama
    llama-common
    android
    log
)
