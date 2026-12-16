# cmake/metal.cmake - Apple Silicon Metal 4 shader compilation & runtime target for Sinter.

find_program(SINTER_XCRUN xcrun REQUIRED)

function(sinter_add_metallib target)
  cmake_parse_arguments(_ml "" "OUTPUT_NAME" "SOURCES;INCLUDE_DIRS;HEADERS" ${ARGN})
  if(NOT _ml_OUTPUT_NAME)
    set(_ml_OUTPUT_NAME "${target}.metallib")
  endif()
  set(_air_files "")
  set(_inc_flags "")
  foreach(_d IN LISTS _ml_INCLUDE_DIRS)
    list(APPEND _inc_flags "-I${_d}")
  endforeach()
  foreach(_src IN LISTS _ml_SOURCES)
    get_filename_component(_name "${_src}" NAME_WE)
    set(_air "${CMAKE_CURRENT_BINARY_DIR}/${target}_${_name}.air")
    add_custom_command(
      OUTPUT "${_air}"
      COMMAND ${SINTER_XCRUN} -sdk macosx metal
              -std=metal4.0 -O3 -ffast-math -mmacosx-version-min=26.0
              ${_inc_flags} -c "${_src}" -o "${_air}"
      DEPENDS "${_src}" ${_ml_HEADERS}
      COMMENT "Compiling Metal 4 shader ${_name}.metal"
      VERBATIM)
    list(APPEND _air_files "${_air}")
  endforeach()
  set(_metallib "${CMAKE_CURRENT_BINARY_DIR}/${_ml_OUTPUT_NAME}")
  add_custom_command(
    OUTPUT "${_metallib}"
    COMMAND ${SINTER_XCRUN} -sdk macosx metallib ${_air_files} -o "${_metallib}"
    DEPENDS ${_air_files}
    COMMENT "Linking Metal library ${_ml_OUTPUT_NAME}"
    VERBATIM)
  add_custom_target(${target} ALL DEPENDS "${_metallib}")
  set_target_properties(${target} PROPERTIES SINTER_METALLIB_PATH "${_metallib}")
endfunction()
