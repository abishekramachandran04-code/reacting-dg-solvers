# Direct Cantera C++ property backend. No Python runtime is used by the solver.
set(CANTERA_ROOT "" CACHE PATH "Optional Cantera C++ installation prefix")
find_path(CANTERA_INCLUDE_DIR cantera/core.h HINTS
  "${CANTERA_ROOT}/include"
  "${PROJECT_SOURCE_DIR}/../abishek-dg-code/verification/aswin/cantera-install/include"
  "${PROJECT_SOURCE_DIR}/verification/aswin/cantera-install/include"
  "${PROJECT_SOURCE_DIR}/abishek-dg-code/verification/aswin/cantera-install/include")
find_library(CANTERA_LIBRARY NAMES cantera_shared cantera HINTS
  "${CANTERA_ROOT}/lib" "${CANTERA_ROOT}/lib64"
  "${PROJECT_SOURCE_DIR}/../abishek-dg-code/verification/aswin/cantera-install/lib"
  "${PROJECT_SOURCE_DIR}/verification/aswin/cantera-install/lib"
  "${PROJECT_SOURCE_DIR}/abishek-dg-code/verification/aswin/cantera-install/lib")
if(NOT CANTERA_INCLUDE_DIR OR NOT CANTERA_LIBRARY)
  message(FATAL_ERROR "Cantera C++ is required. Set -DCANTERA_ROOT=/path/to/cantera-install")
endif()
add_library(reactive_cantera INTERFACE)
target_include_directories(reactive_cantera SYSTEM INTERFACE "${CANTERA_INCLUDE_DIR}")
target_link_libraries(reactive_cantera INTERFACE "${CANTERA_LIBRARY}")
message(STATUS "3D properties: direct Cantera (${CANTERA_LIBRARY})")

function(reactive_link_cantera_targets)
  get_property(targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS targets)
    get_target_property(kind ${target} TYPE)
    if(kind STREQUAL "EXECUTABLE" OR kind STREQUAL "STATIC_LIBRARY")
      target_link_libraries(${target} reactive_cantera)
    endif()
  endforeach()
endfunction()
