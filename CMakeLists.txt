cmake_minimum_required(VERSION 3.20)
project(boostx LANGUAGES CXX)

# 1) Python before nanobind
find_package(Python COMPONENTS Interpreter Development REQUIRED)
find_package(nanobind CONFIG REQUIRED)
find_package(Boost REQUIRED COMPONENTS graph)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 2) Build the module with the package-qualified name
nanobind_add_module(boostx._core src/core.cpp)
target_link_libraries(boostx._core PRIVATE Boost::graph Boost::boost)

# 3) During editable builds, drop the .so right into the package folder
#    (this sidesteps path issues)
set_target_properties(boostx._core PROPERTIES
    OUTPUT_NAME "_core"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/boostx"
)
