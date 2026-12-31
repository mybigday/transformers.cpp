#ifndef TFCPP_H
#define TFCPP_H

/** @file
 * transformers.cpp for other languages. Inputs, options and results are JSON, in the same form as in `transformers.mjs`; what is large
 * is outside of it, as bytes: {"$data": index, "size": bytes} in what is given, {"$data": index} in what is returned.
 *
 * A function that fails returns NULL or 0, and tfcpp_error() tells why. Functions of one object must not run at the same time, except
 * those of different streams.
 */

#include <stddef.h>

#if defined(_WIN32) && defined(TFCPP_SHARED)
#    define TFCPP_API __declspec(dllexport)
#elif defined(TFCPP_SHARED)
#    define TFCPP_API __attribute__((visibility("default")))
#else
#    define TFCPP_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define TFCPP_ABI_VERSION 2 /**< changes when a program that was compiled before would not work any more */

typedef struct tfcpp_runtime  tfcpp_runtime;
typedef struct tfcpp_model    tfcpp_model;
typedef struct tfcpp_pipeline tfcpp_pipeline;
typedef struct tfcpp_stream   tfcpp_stream;
typedef struct tfcpp_result   tfcpp_result;
typedef struct tfcpp_stop     tfcpp_stop;
typedef struct tfcpp_cache    tfcpp_cache;

typedef struct {
    const void * data;
    size_t       size;
} tfcpp_bytes;

/** Gets text as it is made, on the thread that runs the pipeline; 0 ends the output. Set "on_text": 1 in the options to have it called. */
typedef int (*tfcpp_on_text)(void * user, size_t input, const char * text);

TFCPP_API int          tfcpp_abi_version(void);
TFCPP_API const char * tfcpp_error(void); /**< of the last call on this thread */

/** `name` is "ort" or "litert"; `library` is its path, or NULL for the usual name. */
TFCPP_API tfcpp_runtime * tfcpp_runtime_open(const char * name, const char * library);
/** ONNX Runtime that is linked statically: what OrtGetApiBase() returns */
TFCPP_API tfcpp_runtime * tfcpp_runtime_of_ort(const void * ort_api_base);
TFCPP_API const char *    tfcpp_runtime_version(const tfcpp_runtime * runtime);
/** Loads a library with an execution provider, for the whole process. ONNX Runtime wants the name that the library uses, such as "QNNExecutionProvider". */
TFCPP_API int             tfcpp_runtime_register_provider(tfcpp_runtime * runtime, const char * name, const char * library);
TFCPP_API void            tfcpp_runtime_free(tfcpp_runtime * runtime);

/** `path` is a GTUF file or a repo directory, in UTF-8. The files must not change while the model is in use. */
TFCPP_API tfcpp_model *  tfcpp_model_open(const char * path);
TFCPP_API tfcpp_result * tfcpp_model_files(const tfcpp_model * model); /**< [{"name", "size"}] */
TFCPP_API tfcpp_result * tfcpp_model_text(const tfcpp_model * model, const char * file); /**< the contents of a file, not as JSON */
/** The text that the model gets for a chat: [message, ...] or {"messages", "tools", "add_generation_prompt", ...} */
TFCPP_API tfcpp_result * tfcpp_model_chat_text(const tfcpp_model * model, const char * chat);
TFCPP_API void           tfcpp_model_free(tfcpp_model * model); /**< pipelines keep what they need of it */

/** `options`: {"dtype", "subfolder", "graph_dtypes", "providers": [{"name", "options"}], "config", "intra_op_threads", "parts": {"<name>": path}} */
TFCPP_API tfcpp_pipeline * tfcpp_pipeline_new(tfcpp_runtime * runtime, const tfcpp_model * model, const char * task, const char * options);
/** Ends runs early. A request can come from any thread, before, during or after a run, and more than once. It stays requested: every run
 *  that has it ends, so use a new one for a run that must not. The pipeline can be used again.
 *  Who made it frees it, once, when no more requests can come. It does not have to wait for the run. */
TFCPP_API tfcpp_stop * tfcpp_stop_new(void);
TFCPP_API void         tfcpp_stop_request(tfcpp_stop * stop);
TFCPP_API void         tfcpp_stop_free(tfcpp_stop * stop);
/** What a model has computed for a text, so that a later run with the same beginning, such as the next turn of a chat, computes only what is
 *  new. `options`: {"implementation": "auto" | "dynamic" | "static", "max_cache_len"}. The graph of the model decides which ones work; "auto"
 *  always does. One run at a time can have it, of any pipeline, and others fail. It must not be freed before the run is done. */
TFCPP_API tfcpp_cache *  tfcpp_cache_new(const char * options);
/** One that was saved, from the file at `path`, or from `size` bytes when that is NULL. It works with the same model in the same dtype; else
 *  the first run with it fails. Until then the file must not change; the bytes are copied. */
TFCPP_API tfcpp_cache *  tfcpp_cache_load(const char * options, const char * path, const void * data, size_t size);
/** Writes it to `path`, or returns it as the only data of the result when that is NULL. The file has the text in it. */
TFCPP_API tfcpp_result * tfcpp_cache_save(tfcpp_cache * cache, const char * path);
/** {"implementation", "length", "reused"} after the last run: "reused" is how many tokens of its prompt the cache had. From any thread */
TFCPP_API tfcpp_result * tfcpp_cache_info(const tfcpp_cache * cache);
TFCPP_API int            tfcpp_cache_clear(tfcpp_cache * cache); /**< frees the memory; it can be used again */
TFCPP_API void           tfcpp_cache_free(tfcpp_cache * cache);
/** `inputs` is a JSON array, and so is the result. In both, {"$file": path} can stand for an image (JPEG, PNG) or an audio (WAV, MP3, FLAC).
 *  In text to audio, the option "voice" is the name of one that comes with the model, and "speaker" {"$data"} or {"$file"} one that was
 *  made before: with "create_speaker": true the inputs are recordings, the results are {"$data"}, and "path" is where to write it as well.
 *  `cache` can be NULL, and is for one input of the tasks that take chats. `stop` can be NULL. After its request, tasks that make text return what they have until then, and others fail. */
TFCPP_API tfcpp_result * tfcpp_pipeline_run(tfcpp_pipeline * pipeline, const char * inputs, const char * options, const tfcpp_bytes * data, size_t count, tfcpp_on_text on_text, void * user, tfcpp_cache * cache, tfcpp_stop * stop);
TFCPP_API void           tfcpp_pipeline_free(tfcpp_pipeline * pipeline);

/** Voice activity detection in audio that is still coming. A stream can outlive its pipeline. */
TFCPP_API tfcpp_stream * tfcpp_stream_new(tfcpp_pipeline * pipeline, int sampling_rate, const char * options);
/** {"events": [{"type": "start" | "speech" | "end", "probability", "samples", "segment"}], "speaking", "time", "probability"}. NULL ends the audio. */
TFCPP_API tfcpp_result * tfcpp_stream_push(tfcpp_stream * stream, const float * samples, size_t count);
TFCPP_API int            tfcpp_stream_reset(tfcpp_stream * stream);
TFCPP_API int            tfcpp_stream_set_options(tfcpp_stream * stream, const char * options);
TFCPP_API void           tfcpp_stream_free(tfcpp_stream * stream);

TFCPP_API const char * tfcpp_result_text(const tfcpp_result * result);
TFCPP_API size_t       tfcpp_result_count(const tfcpp_result * result);
TFCPP_API tfcpp_bytes  tfcpp_result_data(const tfcpp_result * result, size_t index);
TFCPP_API void         tfcpp_result_free(tfcpp_result * result);

#ifdef __cplusplus
}
#endif

#endif
