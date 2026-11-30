cmake_minimum_required(VERSION 3.16)
project(kernelorigins LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

add_library(kernelorigins SHARED
  kernels/add.cc
  kernels/matmul.cc
  kernels/register.cc)

target_include_directories(kernelorigins PRIVATE
  kernels
  third_party/onnxruntime/include)

if(MSVC)
  set_target_properties(kernelorigins PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()
