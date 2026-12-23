# tfcpp_add_registration(<target> <namespace> <sources>...)
#
# Adds <namespace>::register_builtin(Registry &) to the target. It calls the TFCPP_REGISTER of each of
# the sources (src/core/register.h), so a new file needs no change anywhere else.
function(tfcpp_add_registration target namespace)
    set(script "${PROJECT_SOURCE_DIR}/cmake/generate_registration.cmake")
    set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/${target}-registration.cpp")
    list(TRANSFORM ARGN PREPEND "${PROJECT_SOURCE_DIR}/" OUTPUT_VARIABLE sources)
    set(list "${CMAKE_CURRENT_BINARY_DIR}/generated/${target}-sources.txt")
    string(REPLACE ";" "\n" lines "${sources}")
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
    file(GENERATE OUTPUT "${list}" CONTENT "${lines}\n") # a command of Windows cannot be long enough for all of them
    add_custom_command(OUTPUT "${output}"
        COMMAND ${CMAKE_COMMAND} "-DOUTPUT=${output}" "-DNAMESPACE=${namespace}" -DFUNCTION=register_builtin "-DSOURCES=${list}" -P "${script}"
        DEPENDS ${sources} "${script}" "${list}"
        COMMENT "Collecting the built-in types of ${target}"
        VERBATIM)
    target_sources(${target} PRIVATE "${output}")
endfunction()
