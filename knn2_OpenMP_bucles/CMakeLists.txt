cmake_minimum_required(VERSION 3.15)
project(knn2 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)

add_executable(cv main.cc crossValidation.cc mnist.cc knn.cc sample.cc)
target_include_directories(cv PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(cv PRIVATE OpenMP::OpenMP_CXX)

include(CTest)
if(BUILD_TESTING)
  add_executable(knn2_tests tests.cc sample.cc knn.cc mnist.cc crossValidation.cc)
  target_link_libraries(knn2_tests PRIVATE OpenMP::OpenMP_CXX)
  add_test(NAME knn2_tests COMMAND knn2_tests)
endif()
