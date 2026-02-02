cmake_minimum_required(VERSION 3.14)
project(rtcore LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python3 REQUIRED COMPONENTS Development)
find_package(pybind11 REQUIRED)

add_library(rtcore MODULE rtcore.cpp py_rtcore.cpp)
target_link_libraries(rtcore PRIVATE pybind11::module)

if (MSVC)
    target_compile_options(rtcore PRIVATE /O2 /openmp)
else()
    target_compile_options(rtcore PRIVATE -O3 -march=native -ffast-math -fopenmp)
    target_link_libraries(rtcore PRIVATE gomp)
endif()

set_target_properties(rtcore PROPERTIES
    PREFIX ""
    OUTPUT_NAME "rtcore"
)

if (WIN32)
    set_target_properties(rtcore PROPERTIES SUFFIX ".pyd")
endif()
