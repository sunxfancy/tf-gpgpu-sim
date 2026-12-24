cmake_minimum_required(VERSION 3.21)
project(tf_gpgpu_sim VERSION 0.1.0 LANGUAGES CXX)

set(TENSORFLOW_ROOT "" CACHE PATH "Extracted libtensorflow SDK; empty downloads the 2.10 CPU SDK")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/FetchTensorFlow.cmake")

find_path(TF_INCLUDE tensorflow/c/c_api.h HINTS "${TENSORFLOW_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
find_library(TF_LIBRARY tensorflow HINTS "${TENSORFLOW_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

add_executable(gpusim src/main.cpp src/graph.cpp src/model.cpp src/trace.cpp src/traceg.cpp)
target_compile_features(gpusim PRIVATE cxx_std_17)
target_include_directories(gpusim PRIVATE "${TF_INCLUDE}")
target_link_libraries(gpusim PRIVATE "${TF_LIBRARY}")

get_filename_component(TF_LIBRARY_DIR "${TF_LIBRARY}" DIRECTORY)
if(WIN32)
  find_file(TF_DLL tensorflow.dll HINTS "${TENSORFLOW_ROOT}/lib" "${TENSORFLOW_ROOT}/bin" "${TF_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
  add_custom_command(TARGET gpusim POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different "${TF_DLL}" "$<TARGET_FILE_DIR:gpusim>")
elseif(UNIX)
  set_target_properties(gpusim PROPERTIES
    BUILD_RPATH "${TF_LIBRARY_DIR}"
    INSTALL_RPATH "${TF_LIBRARY_DIR}")
endif()

enable_testing()
add_test(NAME contention COMMAND gpusim "${CMAKE_CURRENT_SOURCE_DIR}/examples/contention.trace" --verify)
set_tests_properties(contention PROPERTIES PASS_REGULAR_EXPRESSION "cycles=9 issued=5")
add_test(NAME grouped_trace COMMAND gpusim "${CMAKE_CURRENT_SOURCE_DIR}/examples/contention.traceg" --verify)
set_tests_properties(grouped_trace PROPERTIES PASS_REGULAR_EXPRESSION "cycles=9 issued=5 warps=2")
add_test(NAME grouped_dump COMMAND gpusim "${CMAKE_CURRENT_SOURCE_DIR}/examples/contention.traceg" --dump)
set_tests_properties(grouped_dump PROPERTIES PASS_REGULAR_EXPRESSION "order=MAM")
add_test(NAME scoreboard COMMAND gpusim "${CMAKE_CURRENT_SOURCE_DIR}/examples/scoreboard.traceg" --verify)
set_tests_properties(scoreboard PROPERTIES PASS_REGULAR_EXPRESSION "cycles=2 issued=2 warps=1")
add_test(NAME coalesce COMMAND gpusim "${CMAKE_CURRENT_SOURCE_DIR}/examples/coalesce.traceg" --verify)
set_tests_properties(coalesce PROPERTIES PASS_REGULAR_EXPRESSION "cycles=6 issued=1 warps=1")

if(UNIX)
  if(APPLE)
    set(TF_RUNTIME_ENV "DYLD_LIBRARY_PATH=${TF_LIBRARY_DIR}")
  else()
    set(TF_RUNTIME_ENV "LD_LIBRARY_PATH=${TF_LIBRARY_DIR}")
  endif()
  set_tests_properties(contention grouped_trace grouped_dump scoreboard coalesce PROPERTIES ENVIRONMENT "${TF_RUNTIME_ENV}")
endif()
