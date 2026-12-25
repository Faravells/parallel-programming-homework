cmake_minimum_required(VERSION 3.9)
project(all_labs LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_executable(all_labs all_labs.cpp)
target_link_libraries(all_labs PRIVATE OpenMP::OpenMP_CXX)