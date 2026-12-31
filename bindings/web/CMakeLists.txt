# How C++ waits for JavaScript. JSPI is smaller and faster but needs a recent browser; Asyncify runs
# everywhere. transformers.mjs picks the one that the browser supports.
set(TFCPP_WEB_ASYNC "jspi" CACHE STRING "jspi or asyncify")
set_property(CACHE TFCPP_WEB_ASYNC PROPERTY STRINGS jspi asyncify)

if(TFCPP_WEB_ASYNC STREQUAL "jspi")
    set(eh -fwasm-exceptions)
    set(waiting tfcpp_open_gtuf,tfcpp_text,tfcpp_load,tfcpp_run)
    if(TFCPP_PIPELINES)
        string(APPEND waiting ",tfcpp_pipeline,tfcpp_pipeline_run,tfcpp_chat_text,tfcpp_stream,tfcpp_stream_push,tfcpp_cache_load,tfcpp_cache_save")
    endif()
    set(async -sJSPI "-sJSPI_EXPORTS=${waiting}")
elseif(TFCPP_WEB_ASYNC STREQUAL "asyncify")
    set(eh -fexceptions) # Asyncify does not support WebAssembly exceptions
    set(async -sASYNCIFY -sASYNCIFY_STACK_SIZE=262144)
else()
    message(FATAL_ERROR "TFCPP_WEB_ASYNC must be jspi or asyncify")
endif()

set(web ${PROJECT_SOURCE_DIR}/src/backend/web)
target_sources(transformers PRIVATE ${web}/js_objects.cpp ${web}/litert_js_backend.cpp ${web}/ort_web_backend.cpp)
target_compile_options(transformers PRIVATE ${eh})
if(TFCPP_PIPELINES)
    target_compile_options(tfcpp-jinja PRIVATE ${eh})
    target_compile_options(transformers-tokenizer PRIVATE ${eh})
    target_compile_options(transformers-pipelines PRIVATE ${eh})
endif()

add_executable(tfcpp-web exports.cpp)
set_target_properties(tfcpp-web PROPERTIES OUTPUT_NAME "tfcpp.${TFCPP_WEB_ASYNC}" SUFFIX ".mjs")
target_link_libraries(tfcpp-web PRIVATE transformers)
if(TFCPP_PIPELINES)
    target_sources(tfcpp-web PRIVATE pipelines.cpp ../common/pipelines.cpp)
    target_link_libraries(tfcpp-web PRIVATE transformers-pipelines)
endif()
target_include_directories(tfcpp-web PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_include_directories(tfcpp-web SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_compile_options(tfcpp-web PRIVATE ${eh})
target_link_options(tfcpp-web PRIVATE ${eh} ${async} -Oz
    -sMODULARIZE -sEXPORT_ES6 -sEXPORT_NAME=createModule -sENVIRONMENT=web,worker
    -sALLOW_MEMORY_GROWTH -sFILESYSTEM=0 -sSTACK_SIZE=1MB
    -sEXPORTED_RUNTIME_METHODS=ccall,UTF8ToString,stringToNewUTF8
    -sEXPORTED_FUNCTIONS=_malloc,_free)
