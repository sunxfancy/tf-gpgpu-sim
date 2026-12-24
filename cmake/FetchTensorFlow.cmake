# Resolve libtensorflow. An explicit TENSORFLOW_ROOT wins; otherwise download
# the official TensorFlow 2.10 CPU SDK for this host into .cache/.

set(TF_GPGPU_SIM_TF_VERSION "2.10.0")
option(TF_GPGPU_SIM_FETCH_TENSORFLOW
  "Download the TensorFlow 2.10 CPU SDK when TENSORFLOW_ROOT is empty" ON)
set(TF_GPGPU_SIM_SDK_CACHE "${CMAKE_CURRENT_SOURCE_DIR}/.cache/libtensorflow"
  CACHE PATH "Directory used to store the downloaded libtensorflow SDK")

function(tf_gpgpu_sim_host_sdk out_archive out_hash out_tag)
  string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" host_arch)
  if(WIN32 AND host_arch MATCHES "^(amd64|x86_64|x64)$")
    set(archive "libtensorflow-cpu-windows-x86_64-${TF_GPGPU_SIM_TF_VERSION}.zip")
    set(hash "4c5e6f9a7683583220716fecadea53ace233f31f59062e83585c4821f9968438")
    set(tag "windows-x86_64")
  elseif(UNIX AND NOT APPLE AND host_arch MATCHES "^(x86_64|amd64)$")
    set(archive "libtensorflow-cpu-linux-x86_64-${TF_GPGPU_SIM_TF_VERSION}.tar.gz")
    set(hash "141631c8bcebb469ba5fa7bc8032f0324df2a7dea469f842318bafe0322850ab")
    set(tag "linux-x86_64")
  else()
    message(FATAL_ERROR
      "Automatic TensorFlow SDK download supports Windows x64 and Linux x64. "
      "Set TENSORFLOW_ROOT to an extracted libtensorflow SDK for this platform.")
  endif()
  set(${out_archive} "${archive}" PARENT_SCOPE)
  set(${out_hash} "${hash}" PARENT_SCOPE)
  set(${out_tag} "${tag}" PARENT_SCOPE)
endfunction()

if(NOT TENSORFLOW_ROOT)
  if(NOT TF_GPGPU_SIM_FETCH_TENSORFLOW)
    message(FATAL_ERROR
      "TENSORFLOW_ROOT is empty and TF_GPGPU_SIM_FETCH_TENSORFLOW is OFF.")
  endif()

  tf_gpgpu_sim_host_sdk(tf_archive tf_hash tf_tag)
  set(tf_sdk_root "${TF_GPGPU_SIM_SDK_CACHE}/${TF_GPGPU_SIM_TF_VERSION}/${tf_tag}")
  set(tf_header "${tf_sdk_root}/include/tensorflow/c/c_api.h")
  set(tf_archive_path "${TF_GPGPU_SIM_SDK_CACHE}/${tf_archive}")
  set(tf_url "https://storage.googleapis.com/tensorflow/libtensorflow/${tf_archive}")

  if(NOT EXISTS "${tf_header}")
    file(MAKE_DIRECTORY "${TF_GPGPU_SIM_SDK_CACHE}")
    if(NOT EXISTS "${tf_archive_path}")
      message(STATUS "Downloading ${tf_url}")
      file(DOWNLOAD "${tf_url}" "${tf_archive_path}"
        SHOW_PROGRESS
        EXPECTED_HASH SHA256=${tf_hash}
        TLS_VERIFY ON
        STATUS tf_download_status)
      list(GET tf_download_status 0 tf_download_code)
      if(NOT tf_download_code EQUAL 0)
        file(REMOVE "${tf_archive_path}")
        list(GET tf_download_status 1 tf_download_message)
        message(FATAL_ERROR "Failed to download TensorFlow SDK: ${tf_download_message}")
      endif()
    else()
      file(SHA256 "${tf_archive_path}" tf_archive_hash)
      if(NOT tf_archive_hash STREQUAL tf_hash)
        message(FATAL_ERROR
          "Cached TensorFlow archive hash mismatch: ${tf_archive_path}")
      endif()
    endif()

    message(STATUS "Extracting ${tf_archive_path}")
    file(REMOVE_RECURSE "${tf_sdk_root}")
    file(MAKE_DIRECTORY "${tf_sdk_root}")
    file(ARCHIVE_EXTRACT INPUT "${tf_archive_path}" DESTINATION "${tf_sdk_root}")
    if(NOT EXISTS "${tf_header}")
      message(FATAL_ERROR
        "Extracted TensorFlow SDK is missing ${tf_header}")
    endif()
  endif()

  set(TENSORFLOW_ROOT "${tf_sdk_root}" CACHE PATH "Extracted libtensorflow SDK" FORCE)
  message(STATUS "Using TensorFlow SDK at ${TENSORFLOW_ROOT}")
endif()
