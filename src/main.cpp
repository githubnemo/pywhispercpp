/**
 ********************************************************************************
 * @file    main.cpp
 * @author  [absadiki](https://github.com/absadiki)
 * @date    2023
 * @brief   Python bindings for [whisper.cpp](https://github.com/ggerganov/whisper.cpp) using Pybind11
 *
 * @par
 * COPYRIGHT NOTICE: (c) 2023.  All rights reserved.
 ********************************************************************************
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>

#include "whisper.h"
#include "parakeet.h"


#define STRINGIFY(x) #x
#define MACRO_STRINGIFY(x) STRINGIFY(x)

#define DEF_RELEASE_GIL(name, fn, doc) \
    m.def(name, fn, doc, py::call_guard<py::gil_scoped_release>())


namespace py = pybind11;
using namespace pybind11::literals; // to bring in the `_a` literal


// the callback holders are deliberately heap-allocated and leaked:
// their destructors would otherwise run after the Python interpreter
// has been finalized and crash the process at shutdown
py::function * py_new_segment_callback = new py::function();
py::function * py_encoder_begin_callback = new py::function();
py::function * py_logits_filter_callback = new py::function();
py::function * py_parakeet_new_segment_callback = new py::function();
py::function * py_parakeet_new_token_callback = new py::function();


// whisper context wrapper, to solve the incomplete type issue
// Thanks to https://github.com/pybind/pybind11/issues/2770
struct whisper_context_wrapper {
    whisper_context* ptr;

};


// struct inside params
struct greedy{
    int best_of;
};

struct beam_search{
    int beam_size;
    float patience;
};


struct whisper_model_loader_wrapper {
    whisper_model_loader* ptr;

};


// parakeet context/state wrappers, same incomplete type workaround
struct parakeet_context_wrapper {
    parakeet_context* ptr;
};

struct parakeet_state_wrapper {
    parakeet_state* ptr;
};

struct whisper_context_wrapper whisper_init_from_file_wrapper(const char * path_model){
    struct whisper_context * ctx = whisper_init_from_file(path_model);
    struct whisper_context_wrapper ctw_w;
    ctw_w.ptr = ctx;
    return ctw_w;
}

struct whisper_context_wrapper whisper_init_from_buffer_wrapper(void * buffer, size_t buffer_size){
    struct whisper_context * ctx = whisper_init_from_buffer(buffer, buffer_size);
    struct whisper_context_wrapper ctw_w;
    ctw_w.ptr = ctx;
    return ctw_w;
}

struct whisper_context_wrapper whisper_init_wrapper(struct whisper_model_loader_wrapper * loader){
    struct whisper_context * ctx = whisper_init(loader->ptr);
    struct whisper_context_wrapper ctw_w;
    ctw_w.ptr = ctx;
    return ctw_w;
};

void whisper_free_wrapper(struct whisper_context_wrapper * ctx_w){
    whisper_free(ctx_w->ptr);
};

int whisper_pcm_to_mel_wrapper(
        struct whisper_context_wrapper * ctx,
        py::array_t<float> samples,
        int   n_samples,
        int   n_threads){
    py::buffer_info buf = samples.request();
    float *samples_ptr = static_cast<float *>(buf.ptr);
    return whisper_pcm_to_mel(ctx->ptr, samples_ptr, n_samples, n_threads);
};

int whisper_set_mel_wrapper(
        struct whisper_context_wrapper * ctx,
        py::array_t<float> data,
        int   n_len,
        int   n_mel){
    py::buffer_info buf = data.request();
    float *data_ptr = static_cast<float *>(buf.ptr);
    return whisper_set_mel(ctx->ptr, data_ptr, n_len, n_mel);

};

int whisper_n_len_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_n_len(ctx_w->ptr);
};

int whisper_n_vocab_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_n_vocab(ctx_w->ptr);
};

int whisper_n_text_ctx_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_n_text_ctx(ctx_w->ptr);
};

int whisper_n_audio_ctx_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_n_audio_ctx(ctx_w->ptr);
}

int whisper_is_multilingual_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_is_multilingual(ctx_w->ptr);
}


float * whisper_get_logits_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_get_logits(ctx_w->ptr);
};

const char * whisper_token_to_str_wrapper(struct whisper_context_wrapper * ctx_w, whisper_token token){
    return whisper_token_to_str(ctx_w->ptr, token);
};

py::bytes whisper_token_to_bytes_wrapper(struct whisper_context_wrapper * ctx_w, whisper_token token){
    const char* str = whisper_token_to_str(ctx_w->ptr, token);
    size_t l = strlen(str);
    return py::bytes(str, l);
}

whisper_token whisper_token_eot_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_token_eot(ctx_w->ptr);
}

whisper_token whisper_token_sot_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_token_sot(ctx_w->ptr);
}

whisper_token whisper_token_prev_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_token_prev(ctx_w->ptr);
}

whisper_token whisper_token_solm_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_token_solm(ctx_w->ptr);
}

whisper_token whisper_token_not_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_token_not(ctx_w->ptr);
}

whisper_token whisper_token_beg_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_token_beg(ctx_w->ptr);
}

whisper_token whisper_token_lang_wrapper(struct whisper_context_wrapper * ctx_w, int lang_id){
    return whisper_token_lang(ctx_w->ptr, lang_id);
}

whisper_token whisper_token_translate_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_token_translate(ctx_w->ptr);
}

whisper_token whisper_token_transcribe_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_token_transcribe(ctx_w->ptr);
}

void whisper_print_timings_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_print_timings(ctx_w->ptr);
}

void whisper_reset_timings_wrapper(struct whisper_context_wrapper * ctx_w){
    return whisper_reset_timings(ctx_w->ptr);
}

int whisper_encode_wrapper(
        struct whisper_context_wrapper * ctx,
        int   offset,
        int   n_threads){
    return whisper_encode(ctx->ptr, offset, n_threads);
}


int whisper_decode_wrapper(
        struct whisper_context_wrapper * ctx,
        const whisper_token * tokens,
        int   n_tokens,
        int   n_past,
        int   n_threads){
    return whisper_decode(ctx->ptr, tokens, n_tokens, n_past, n_threads);
};

int whisper_tokenize_wrapper(
        struct whisper_context_wrapper * ctx,
        const char * text,
        whisper_token * tokens,
        int   n_max_tokens){
    return whisper_tokenize(ctx->ptr, text, tokens, n_max_tokens);
};

int whisper_lang_auto_detect_wrapper(
        struct whisper_context_wrapper * ctx,
        int   offset_ms,
        int   n_threads,
        py::array_t<float> lang_probs){

    py::buffer_info buf = lang_probs.request();
    float *lang_probs_ptr = static_cast<float *>(buf.ptr);
    return whisper_lang_auto_detect(ctx->ptr, offset_ms, n_threads, lang_probs_ptr);

}

int whisper_full_wrapper(
        struct whisper_context_wrapper * ctx_w,
        struct whisper_full_params   params,
        py::array_t<float> samples,
        int   n_samples){
    py::buffer_info buf = samples.request();
    float *samples_ptr = static_cast<float *>(buf.ptr);

    py::gil_scoped_release release;
    return whisper_full(ctx_w->ptr, params, samples_ptr, n_samples);
}

int whisper_ctx_init_openvino_encoder_wrapper(struct whisper_context_wrapper * ctx_w) {
    whisper_ctx_init_openvino_encoder(ctx_w->ptr, nullptr, "CPU", nullptr);
    return 0;
}

int whisper_full_parallel_wrapper(
        struct whisper_context_wrapper * ctx_w,
        struct whisper_full_params   params,
        py::array_t<float> samples,
        int   n_samples,
        int n_processors){
    py::buffer_info buf = samples.request();
    float *samples_ptr = static_cast<float *>(buf.ptr);

    py::gil_scoped_release release;
    return whisper_full_parallel(ctx_w->ptr, params, samples_ptr, n_samples, n_processors);
}


int whisper_full_n_segments_wrapper(struct whisper_context_wrapper * ctx){
    py::gil_scoped_release release;
    return whisper_full_n_segments(ctx->ptr);
}

int whisper_full_lang_id_wrapper(struct whisper_context_wrapper * ctx){
    return whisper_full_lang_id(ctx->ptr);
}

int64_t whisper_full_get_segment_t0_wrapper(struct whisper_context_wrapper * ctx, int i_segment){
    return whisper_full_get_segment_t0(ctx->ptr, i_segment);
}

int64_t whisper_full_get_segment_t1_wrapper(struct whisper_context_wrapper * ctx, int i_segment){
    return whisper_full_get_segment_t1(ctx->ptr, i_segment);
}

// https://pybind11.readthedocs.io/en/stable/advanced/cast/strings.html
const py::bytes whisper_full_get_segment_text_wrapper(struct whisper_context_wrapper * ctx, int i_segment){
    const char * c_array = whisper_full_get_segment_text(ctx->ptr, i_segment);
    size_t length = strlen(c_array); // Determine the length of the array
    return py::bytes(c_array, length); // Return the data without transcoding
};

int whisper_full_n_tokens_wrapper(struct whisper_context_wrapper * ctx, int i_segment){
     return whisper_full_n_tokens(ctx->ptr, i_segment);
}

const char * whisper_full_get_token_text_wrapper(struct whisper_context_wrapper * ctx, int i_segment, int i_token){
    return whisper_full_get_token_text(ctx->ptr, i_segment, i_token);
}

whisper_token whisper_full_get_token_id_wrapper(struct whisper_context_wrapper * ctx, int i_segment, int i_token){
    return whisper_full_get_token_id(ctx->ptr, i_segment, i_token);
}

whisper_token_data whisper_full_get_token_data_wrapper(struct whisper_context_wrapper * ctx, int i_segment, int i_token){
    return whisper_full_get_token_data(ctx->ptr, i_segment, i_token);
}

float whisper_full_get_token_p_wrapper(struct whisper_context_wrapper * ctx, int i_segment, int i_token){
    return whisper_full_get_token_p(ctx->ptr, i_segment, i_token);
}

class WhisperFullParamsWrapper : public whisper_full_params {
    std::string initial_prompt_str;
    std::string suppress_regex_str;
public:
    py::function py_progress_callback;
    WhisperFullParamsWrapper(const whisper_full_params& params = whisper_full_params())
        : whisper_full_params(params),
        initial_prompt_str(params.initial_prompt ? params.initial_prompt : ""),
        suppress_regex_str(params.suppress_regex ? params.suppress_regex : "") {
        initial_prompt = initial_prompt_str.empty() ? nullptr : initial_prompt_str.c_str();
        suppress_regex = suppress_regex_str.empty() ? nullptr : suppress_regex_str.c_str();
        // progress callback
        progress_callback_user_data = this;
        progress_callback = [](struct whisper_context* ctx, struct whisper_state* state, int progress, void* user_data) {
            auto* self = static_cast<WhisperFullParamsWrapper*>(user_data);
            if(self && self->print_progress){
                if (self->py_progress_callback) {
                // call the python callback
                    py::gil_scoped_acquire gil;
                    self->py_progress_callback(progress);  // Call Python callback
                }
                else {
                    fprintf(stderr, "Progress: %3d%%\n", progress);
                } // Default message
            }
        } ;
    }

    WhisperFullParamsWrapper(const WhisperFullParamsWrapper& other)
        : WhisperFullParamsWrapper(static_cast<const whisper_full_params&>(other)) {}

    void set_initial_prompt(const std::string& prompt) {
        initial_prompt_str = prompt;
        initial_prompt = initial_prompt_str.c_str();
    }

    void set_suppress_regex(const std::string& regex) {
        suppress_regex_str = regex;
        suppress_regex = suppress_regex_str.c_str();
    }
};

WhisperFullParamsWrapper  whisper_full_default_params_wrapper(enum whisper_sampling_strategy strategy) {
    return WhisperFullParamsWrapper(whisper_full_default_params(strategy));
}

// callbacks mechanism

void _new_segment_callback(struct whisper_context * ctx, struct whisper_state * state, int n_new, void * user_data){
    struct whisper_context_wrapper ctx_w;
    ctx_w.ptr = ctx;
    // call the python callback
    py::gil_scoped_acquire gil;  // Acquire the GIL while in this scope.
    (*py_new_segment_callback)(ctx_w, n_new, user_data);
};

void assign_new_segment_callback(struct whisper_full_params *params, py::function f){
    params->new_segment_callback = _new_segment_callback;
    *py_new_segment_callback = f;
};

bool _encoder_begin_callback(struct whisper_context * ctx, struct whisper_state * state, void * user_data){
    struct whisper_context_wrapper ctx_w;
    ctx_w.ptr = ctx;
    // call the python callback
    py::object result_py = (*py_encoder_begin_callback)(ctx_w, user_data);
    bool res = result_py.cast<bool>();
    return res;
}

void assign_encoder_begin_callback(struct whisper_full_params *params, py::function f){
    params->encoder_begin_callback = _encoder_begin_callback;
    *py_encoder_begin_callback = f;
}

void _logits_filter_callback(
        struct whisper_context * ctx,
        struct whisper_state * state,
        const whisper_token_data * tokens,
        int   n_tokens,
        float * logits,
        void * user_data){
    struct whisper_context_wrapper ctx_w;
    ctx_w.ptr = ctx;
    // call the python callback
    (*py_logits_filter_callback)(ctx_w, n_tokens, logits, user_data);
}

void assign_logits_filter_callback(struct whisper_full_params *params, py::function f){
    params->logits_filter_callback = _logits_filter_callback;
    *py_logits_filter_callback = f;
}

//////////////////////////////////////////////////////////////////////////////
// Parakeet bindings

struct parakeet_context_wrapper parakeet_init_from_file_wrapper(const char * path_model, bool use_gpu, int gpu_device){
    struct parakeet_context_params params = parakeet_context_default_params();
    params.use_gpu    = use_gpu;
    params.gpu_device = gpu_device;
    struct parakeet_context * ctx = parakeet_init_from_file_with_params(path_model, params);
    struct parakeet_context_wrapper ctx_w;
    ctx_w.ptr = ctx;
    return ctx_w;
}

void parakeet_free_wrapper(struct parakeet_context_wrapper * ctx_w){
    parakeet_free(ctx_w->ptr);
};

struct parakeet_state_wrapper parakeet_init_state_wrapper(struct parakeet_context_wrapper * ctx_w){
    struct parakeet_state * state = parakeet_init_state(ctx_w->ptr);
    struct parakeet_state_wrapper state_w;
    state_w.ptr = state;
    return state_w;
}

void parakeet_free_state_wrapper(struct parakeet_state_wrapper * state_w){
    parakeet_free_state(state_w->ptr);
};

int parakeet_full_wrapper(
        struct parakeet_context_wrapper * ctx_w,
        struct parakeet_full_params   params,
        py::array_t<float> samples,
        int   n_samples){
    py::buffer_info buf = samples.request();
    float *samples_ptr = static_cast<float *>(buf.ptr);

    py::gil_scoped_release release;
    return parakeet_full(ctx_w->ptr, params, samples_ptr, n_samples);
}

int parakeet_full_with_state_wrapper(
        struct parakeet_context_wrapper * ctx_w,
        struct parakeet_state_wrapper * state_w,
        struct parakeet_full_params   params,
        py::array_t<float> samples,
        int   n_samples){
    py::buffer_info buf = samples.request();
    float *samples_ptr = static_cast<float *>(buf.ptr);

    py::gil_scoped_release release;
    return parakeet_full_with_state(ctx_w->ptr, state_w->ptr, params, samples_ptr, n_samples);
}

int parakeet_chunk_wrapper(
        struct parakeet_context_wrapper * ctx_w,
        struct parakeet_state_wrapper * state_w,
        struct parakeet_full_params   params,
        py::array_t<float> samples,
        int   n_samples){
    py::buffer_info buf = samples.request();
    float *samples_ptr = static_cast<float *>(buf.ptr);

    py::gil_scoped_release release;
    return parakeet_chunk(ctx_w->ptr, state_w->ptr, params, samples_ptr, n_samples);
}

struct parakeet_full_params parakeet_full_default_params_wrapper(enum parakeet_sampling_strategy strategy) {
    return parakeet_full_default_params(strategy);
}

int parakeet_n_len_wrapper(struct parakeet_context_wrapper * ctx_w){
    return parakeet_n_len(ctx_w->ptr);
}

int parakeet_n_vocab_wrapper(struct parakeet_context_wrapper * ctx_w){
    return parakeet_n_vocab(ctx_w->ptr);
}

int parakeet_n_audio_ctx_wrapper(struct parakeet_context_wrapper * ctx_w){
    return parakeet_n_audio_ctx(ctx_w->ptr);
}

const char * parakeet_token_to_str_wrapper(struct parakeet_context_wrapper * ctx_w, parakeet_token token){
    return parakeet_token_to_str(ctx_w->ptr, token);
}

py::bytes parakeet_token_to_bytes_wrapper(struct parakeet_context_wrapper * ctx_w, parakeet_token token){
    const char* str = parakeet_token_to_str(ctx_w->ptr, token);
    size_t l = strlen(str);
    return py::bytes(str, l);
}

int parakeet_full_n_segments_wrapper(struct parakeet_context_wrapper * ctx){
    py::gil_scoped_release release;
    return parakeet_full_n_segments(ctx->ptr);
}

int parakeet_full_n_segments_from_state_wrapper(struct parakeet_state_wrapper * state){
    py::gil_scoped_release release;
    return parakeet_full_n_segments_from_state(state->ptr);
}

int64_t parakeet_full_get_segment_t0_wrapper(struct parakeet_context_wrapper * ctx, int i_segment){
    return parakeet_full_get_segment_t0(ctx->ptr, i_segment);
}

int64_t parakeet_full_get_segment_t1_wrapper(struct parakeet_context_wrapper * ctx, int i_segment){
    return parakeet_full_get_segment_t1(ctx->ptr, i_segment);
}

int64_t parakeet_full_get_segment_t0_from_state_wrapper(struct parakeet_state_wrapper * state, int i_segment){
    return parakeet_full_get_segment_t0_from_state(state->ptr, i_segment);
}

int64_t parakeet_full_get_segment_t1_from_state_wrapper(struct parakeet_state_wrapper * state, int i_segment){
    return parakeet_full_get_segment_t1_from_state(state->ptr, i_segment);
}

const py::bytes parakeet_full_get_segment_text_wrapper(struct parakeet_context_wrapper * ctx, int i_segment){
    const char * c_array = parakeet_full_get_segment_text(ctx->ptr, i_segment);
    size_t length = strlen(c_array);
    return py::bytes(c_array, length);
}

const py::bytes parakeet_full_get_segment_text_from_state_wrapper(struct parakeet_state_wrapper * state, int i_segment){
    const char * c_array = parakeet_full_get_segment_text_from_state(state->ptr, i_segment);
    size_t length = strlen(c_array);
    return py::bytes(c_array, length);
}

int parakeet_full_n_tokens_wrapper(struct parakeet_context_wrapper * ctx, int i_segment){
     return parakeet_full_n_tokens(ctx->ptr, i_segment);
}

int parakeet_full_n_tokens_from_state_wrapper(struct parakeet_state_wrapper * state, int i_segment){
     return parakeet_full_n_tokens_from_state(state->ptr, i_segment);
}

const char * parakeet_full_get_token_text_wrapper(struct parakeet_context_wrapper * ctx, int i_segment, int i_token){
    return parakeet_full_get_token_text(ctx->ptr, i_segment, i_token);
}

const char * parakeet_full_get_token_text_from_state_wrapper(struct parakeet_context_wrapper * ctx, struct parakeet_state_wrapper * state, int i_segment, int i_token){
    return parakeet_full_get_token_text_from_state(ctx->ptr, state->ptr, i_segment, i_token);
}

parakeet_token parakeet_full_get_token_id_wrapper(struct parakeet_context_wrapper * ctx, int i_segment, int i_token){
    return parakeet_full_get_token_id(ctx->ptr, i_segment, i_token);
}

parakeet_token parakeet_full_get_token_id_from_state_wrapper(struct parakeet_state_wrapper * state, int i_segment, int i_token){
    return parakeet_full_get_token_id_from_state(state->ptr, i_segment, i_token);
}

parakeet_token_data parakeet_full_get_token_data_wrapper(struct parakeet_context_wrapper * ctx, int i_segment, int i_token){
    return parakeet_full_get_token_data(ctx->ptr, i_segment, i_token);
}

parakeet_token_data parakeet_full_get_token_data_from_state_wrapper(struct parakeet_state_wrapper * state, int i_segment, int i_token){
    return parakeet_full_get_token_data_from_state(state->ptr, i_segment, i_token);
}

float parakeet_full_get_token_p_wrapper(struct parakeet_context_wrapper * ctx, int i_segment, int i_token){
    return parakeet_full_get_token_p(ctx->ptr, i_segment, i_token);
}

float parakeet_full_get_token_p_from_state_wrapper(struct parakeet_state_wrapper * state, int i_segment, int i_token){
    return parakeet_full_get_token_p_from_state(state->ptr, i_segment, i_token);
}

void parakeet_print_timings_wrapper(struct parakeet_context_wrapper * ctx_w){
    return parakeet_print_timings(ctx_w->ptr);
}

void parakeet_reset_timings_wrapper(struct parakeet_context_wrapper * ctx_w){
    return parakeet_reset_timings(ctx_w->ptr);
}

// parakeet callbacks mechanism
// same Python-facing contract as the whisper one: the callback receives
// (ctx, n_new, user_data); the results are read back through the ctx-based
// parakeet_full_* accessors

void _parakeet_new_segment_callback(struct parakeet_context * ctx, struct parakeet_state * state, int n_new, void * user_data){
    struct parakeet_context_wrapper ctx_w;
    ctx_w.ptr = ctx;
    // call the python callback
    py::gil_scoped_acquire gil;  // Acquire the GIL while in this scope.
    (*py_parakeet_new_segment_callback)(ctx_w, n_new, user_data);
};

void assign_parakeet_new_segment_callback(struct parakeet_full_params *params, py::function f){
    params->new_segment_callback = _parakeet_new_segment_callback;
    *py_parakeet_new_segment_callback = f;
};

void _parakeet_new_token_callback(
        struct parakeet_context * ctx,
        struct parakeet_state * state,
  const parakeet_token_data * token_data,
                       void * user_data){
    struct parakeet_context_wrapper ctx_w;
    ctx_w.ptr = ctx;
    struct parakeet_state_wrapper state_w;
    state_w.ptr = state;
    // call the python callback
    py::gil_scoped_acquire gil;  // Acquire the GIL while in this scope.
    (*py_parakeet_new_token_callback)(ctx_w, state_w, *token_data, user_data);
};

void assign_parakeet_new_token_callback(struct parakeet_full_params *params, py::function f){
    params->new_token_callback = _parakeet_new_token_callback;
    *py_parakeet_new_token_callback = f;
};

py::dict get_greedy(whisper_full_params * params){
    py::dict d("best_of"_a=params->greedy.best_of);
    return d;
}

PYBIND11_MODULE(_pywhispercpp, m) {
    m.doc() = R"pbdoc(
        Pywhispercpp: Python binding to whisper.cpp
        -----------------------

        .. currentmodule:: _whispercpp

        .. autosummary::
           :toctree: _generate

    )pbdoc";

    m.attr("WHISPER_SAMPLE_RATE") = WHISPER_SAMPLE_RATE;
    m.attr("WHISPER_N_FFT") = WHISPER_N_FFT;
    m.attr("WHISPER_HOP_LENGTH") = WHISPER_HOP_LENGTH;
    m.attr("WHISPER_CHUNK_SIZE") = WHISPER_CHUNK_SIZE;

    py::class_<whisper_context_wrapper>(m, "whisper_context");
    py::class_<whisper_token>(m, "whisper_token")
            .def(py::init<>());
    py::class_<whisper_token_data>(m,"whisper_token_data")
            .def(py::init<>())
            .def_readwrite("id", &whisper_token_data::id)
            .def_readwrite("tid", &whisper_token_data::tid)
            .def_readwrite("p", &whisper_token_data::p)
            .def_readwrite("plog", &whisper_token_data::plog)
            .def_readwrite("pt", &whisper_token_data::pt)
            .def_readwrite("ptsum", &whisper_token_data::ptsum)
            .def_readwrite("t0", &whisper_token_data::t0)
            .def_readwrite("t1", &whisper_token_data::t1)
            .def_readwrite("vlen", &whisper_token_data::vlen);

    py::class_<whisper_model_loader_wrapper>(m,"whisper_model_loader")
            .def(py::init<>());

    DEF_RELEASE_GIL("whisper_init_from_file", &whisper_init_from_file_wrapper, "Various functions for loading a ggml whisper model.\n"
                                                                    "Allocate (almost) all memory needed for the model.\n"
                                                                    "Return NULL on failure");
    DEF_RELEASE_GIL("whisper_init_from_buffer", &whisper_init_from_buffer_wrapper, "Various functions for loading a ggml whisper model.\n"
                                                                        "Allocate (almost) all memory needed for the model.\n"
                                                                        "Return NULL on failure");
    DEF_RELEASE_GIL("whisper_init", &whisper_init_wrapper, "Various functions for loading a ggml whisper model.\n"
                                                "Allocate (almost) all memory needed for the model.\n"
                                                "Return NULL on failure");


    m.def("whisper_free", &whisper_free_wrapper, "Frees all memory allocated by the model.");

    m.def("whisper_pcm_to_mel", &whisper_pcm_to_mel_wrapper, "Convert RAW PCM audio to log mel spectrogram.\n"
                                                             "The resulting spectrogram is stored inside the provided whisper context.\n"
                                                             "Returns 0 on success");

    m.def("whisper_set_mel", &whisper_set_mel_wrapper, " This can be used to set a custom log mel spectrogram inside the provided whisper context.\n"
                                                        "Use this instead of whisper_pcm_to_mel() if you want to provide your own log mel spectrogram.\n"
                                                        "n_mel must be 80\n"
                                                        "Returns 0 on success");

    m.def("whisper_encode", &whisper_encode_wrapper, "Run the Whisper encoder on the log mel spectrogram stored inside the provided whisper context.\n"
                                                    "Make sure to call whisper_pcm_to_mel() or whisper_set_mel() first.\n"
                                                    "offset can be used to specify the offset of the first frame in the spectrogram.\n"
                                                    "Returns 0 on success");

    m.def("whisper_decode", &whisper_decode_wrapper, "Run the Whisper decoder to obtain the logits and probabilities for the next token.\n"
                                                    "Make sure to call whisper_encode() first.\n"
                                                    "tokens + n_tokens is the provided context for the decoder.\n"
                                                    "n_past is the number of tokens to use from previous decoder calls.\n"
                                                    "Returns 0 on success\n"
                                                    "TODO: add support for multiple decoders");

    m.def("whisper_tokenize", &whisper_tokenize_wrapper, "Convert the provided text into tokens.\n"
                                                        "The tokens pointer must be large enough to hold the resulting tokens.\n"
                                                        "Returns the number of tokens on success, no more than n_max_tokens\n"
                                                        "Returns -1 on failure\n"
                                                        "TODO: not sure if correct");

    m.def("whisper_lang_max_id", &whisper_lang_max_id, "Largest language id (i.e. number of available languages - 1)");
    m.def("whisper_lang_id", &whisper_lang_id, "Return the id of the specified language, returns -1 if not found\n"
                                                "Examples:\n"
                                                "\"de\" -> 2\n"
                                                "\"german\" -> 2");
    m.def("whisper_lang_str", &whisper_lang_str, "Return the short string of the specified language id (e.g. 2 -> \"de\"), returns nullptr if not found");







    m.def("whisper_lang_auto_detect", &whisper_lang_auto_detect_wrapper, "Use mel data at offset_ms to try and auto-detect the spoken language\n"
                                                                    "Make sure to call whisper_pcm_to_mel() or whisper_set_mel() first\n"
                                                                    "Returns the top language id or negative on failure\n"
                                                                    "If not null, fills the lang_probs array with the probabilities of all languages\n"
                                                                    "The array must be whispe_lang_max_id() + 1 in size\n"
                                                                    "ref: https://github.com/openai/whisper/blob/main/whisper/decoding.py#L18-L69\n");
    m.def("whisper_n_len", &whisper_n_len_wrapper, "whisper_n_len");
    m.def("whisper_n_vocab", &whisper_n_vocab_wrapper, "wrapper_whisper_n_vocab");
    m.def("whisper_n_text_ctx", &whisper_n_text_ctx_wrapper, "whisper_n_text_ctx");
    m.def("whisper_n_audio_ctx", &whisper_n_audio_ctx_wrapper, "whisper_n_audio_ctx");
    m.def("whisper_is_multilingual", &whisper_is_multilingual_wrapper, "whisper_is_multilingual");
    m.def("whisper_get_logits", &whisper_get_logits_wrapper, "Token logits obtained from the last call to whisper_decode()\n"
                                                            "The logits for the last token are stored in the last row\n"
                                                            "Rows: n_tokens\n"
                                                            "Cols: n_vocab");


    m.def("whisper_token_to_str", &whisper_token_to_str_wrapper, "whisper_token_to_str");
    m.def("whisper_token_to_bytes", &whisper_token_to_bytes_wrapper, "whisper_token_to_bytes");
    m.def("whisper_token_eot", &whisper_token_eot_wrapper, "whisper_token_eot");
    m.def("whisper_token_sot", &whisper_token_sot_wrapper, "whisper_token_sot");
    m.def("whisper_token_prev", &whisper_token_prev_wrapper);
    m.def("whisper_token_solm", &whisper_token_solm_wrapper);
    m.def("whisper_token_not", &whisper_token_not_wrapper);
    m.def("whisper_token_beg", &whisper_token_beg_wrapper);
    m.def("whisper_token_lang", &whisper_token_lang_wrapper);

    m.def("whisper_token_translate", &whisper_token_translate_wrapper);
    m.def("whisper_token_transcribe", &whisper_token_transcribe_wrapper);

    m.def("whisper_print_timings", &whisper_print_timings_wrapper);
    m.def("whisper_reset_timings", &whisper_reset_timings_wrapper);

    m.def("whisper_print_system_info", &whisper_print_system_info);



    //////////////////////

    py::enum_<whisper_sampling_strategy>(m, "whisper_sampling_strategy")
        .value("WHISPER_SAMPLING_GREEDY", whisper_sampling_strategy::WHISPER_SAMPLING_GREEDY)
        .value("WHISPER_SAMPLING_BEAM_SEARCH", whisper_sampling_strategy::WHISPER_SAMPLING_BEAM_SEARCH)
        .export_values();

    py::class_<whisper_full_params>(m, "__whisper_full_params__internal")
        .def(py::init<>())
        .def("__repr__", [](const whisper_full_params& self) {
            std::ostringstream oss;
            oss << "whisper_full_params("
                << "strategy=" << self.strategy << ", "
                << "n_threads=" << self.n_threads << ", "
                << "n_max_text_ctx=" << self.n_max_text_ctx << ", "
                << "offset_ms=" << self.offset_ms << ", "
                << "duration_ms=" << self.duration_ms << ", "
                << "translate=" << (self.translate ? "True" : "False") << ", "
                << "no_context=" << (self.no_context ? "True" : "False") << ", "
                << "no_timestamps=" << (self.no_timestamps ? "True" : "False") << ", "
                << "single_segment=" << (self.single_segment ? "True" : "False") << ", "
                << "print_special=" << (self.print_special ? "True" : "False") << ", "
                << "print_progress=" << (self.print_progress ? "True" : "False") << ", "
                << "print_realtime=" << (self.print_realtime ? "True" : "False") << ", "
                << "print_timestamps=" << (self.print_timestamps ? "True" : "False") << ", "
                << "token_timestamps=" << (self.token_timestamps ? "True" : "False") << ", "
                << "thold_pt=" << self.thold_pt << ", "
                << "thold_ptsum=" << self.thold_ptsum << ", "
                << "max_len=" << self.max_len << ", "
                << "split_on_word=" << (self.split_on_word ? "True" : "False") << ", "
                << "max_tokens=" << self.max_tokens << ", "
                << "debug_mode=" << (self.debug_mode ? "True" : "False") << ", "
                << "audio_ctx=" << self.audio_ctx << ", "
                << "tdrz_enable=" << (self.tdrz_enable ? "True" : "False") << ", "
                << "suppress_regex=" << (self.suppress_regex ? self.suppress_regex : "None") << ", "
                << "initial_prompt=" << (self.initial_prompt ? self.initial_prompt : "None") << ", "
                << "prompt_tokens=" << (self.prompt_tokens ? "(whisper_token *)" : "None") << ", "
                << "prompt_n_tokens=" << self.prompt_n_tokens << ", "
                << "language=" << (self.language ? self.language : "None") << ", "
                << "detect_language=" << (self.detect_language ? "True" : "False") << ", "
                << "suppress_blank=" << (self.suppress_blank ? "True" : "False") << ", "
                << "temperature=" << self.temperature << ", "
                << "max_initial_ts=" << self.max_initial_ts << ", "
                << "length_penalty=" << self.length_penalty << ", "
                << "temperature_inc=" << self.temperature_inc << ", "
                << "entropy_thold=" << self.entropy_thold << ", "
                << "logprob_thold=" << self.logprob_thold << ", "
                << "no_speech_thold=" << self.no_speech_thold << ", "
                << "greedy={best_of=" << self.greedy.best_of << "}, "
                << "beam_search={beam_size=" << self.beam_search.beam_size << ", patience=" << self.beam_search.patience << "}, "
                << "new_segment_callback=" << (self.new_segment_callback ? "(function pointer)" : "None") << ", "
                << "progress_callback=" << (self.progress_callback ? "(function pointer)" : "None") << ", "
                << "encoder_begin_callback=" << (self.encoder_begin_callback ? "(function pointer)" : "None") << ", "
                << "abort_callback=" << (self.abort_callback ? "(function pointer)" : "None") << ", "
                << "logits_filter_callback=" << (self.logits_filter_callback ? "(function pointer)" : "None") << ", "
                << "grammar_rules=" << (self.grammar_rules ? "(whisper_grammar_element **)" : "None") << ", "
                << "n_grammar_rules=" << self.n_grammar_rules << ", "
                << "i_start_rule=" << self.i_start_rule << ", "
                << "grammar_penalty=" << self.grammar_penalty
                << ")";
            return oss.str();
        });

    py::class_<WhisperFullParamsWrapper, whisper_full_params>(m, "whisper_full_params")
        .def(py::init<>())
        .def_readwrite("strategy", &WhisperFullParamsWrapper::strategy)
        .def_readwrite("n_threads", &WhisperFullParamsWrapper::n_threads)
        .def_readwrite("n_max_text_ctx", &WhisperFullParamsWrapper::n_max_text_ctx)
        .def_readwrite("offset_ms", &WhisperFullParamsWrapper::offset_ms)
        .def_readwrite("duration_ms", &WhisperFullParamsWrapper::duration_ms)
        .def_readwrite("translate", &WhisperFullParamsWrapper::translate)
        .def_readwrite("no_context", &WhisperFullParamsWrapper::no_context)
        .def_readwrite("single_segment", &WhisperFullParamsWrapper::single_segment)
        .def_readwrite("print_special", &WhisperFullParamsWrapper::print_special)
        .def_readwrite("print_progress", &WhisperFullParamsWrapper::print_progress)
        .def_readwrite("progress_callback", &WhisperFullParamsWrapper::py_progress_callback)
        .def_readwrite("print_realtime", &WhisperFullParamsWrapper::print_realtime)
        .def_readwrite("print_timestamps", &WhisperFullParamsWrapper::print_timestamps)
        .def_readwrite("token_timestamps", &WhisperFullParamsWrapper::token_timestamps)
        .def_readwrite("thold_pt", &WhisperFullParamsWrapper::thold_pt)
        .def_readwrite("thold_ptsum", &WhisperFullParamsWrapper::thold_ptsum)
        .def_readwrite("max_len", &WhisperFullParamsWrapper::max_len)
        .def_readwrite("split_on_word", &WhisperFullParamsWrapper::split_on_word)
        .def_readwrite("max_tokens", &WhisperFullParamsWrapper::max_tokens)
        .def_readwrite("audio_ctx", &WhisperFullParamsWrapper::audio_ctx)
        .def_property("suppress_regex",
            [](WhisperFullParamsWrapper &self) {
                return py::str(self.suppress_regex ? self.suppress_regex : "");
            },
            [](WhisperFullParamsWrapper &self, const std::string &new_c) {
                self.set_suppress_regex(new_c);
            })
        .def_property("initial_prompt",
        [](WhisperFullParamsWrapper &self) {
                return py::str(self.initial_prompt ? self.initial_prompt : "");
            },
            [](WhisperFullParamsWrapper &self, const std::string &initial_prompt) {
                self.set_initial_prompt(initial_prompt);
            }
        )
        .def_readwrite("prompt_tokens", &WhisperFullParamsWrapper::prompt_tokens)
        .def_readwrite("prompt_n_tokens", &WhisperFullParamsWrapper::prompt_n_tokens)
        .def_property("language",
            [](WhisperFullParamsWrapper &self) {
                return py::str(self.language);
            },
            [](WhisperFullParamsWrapper &self, const char *new_c) {// using lang_id let us avoid issues with memory management
                const int lang_id = (new_c && strlen(new_c) > 0) ? whisper_lang_id(new_c) : -1;
                if (lang_id != -1) {
                    self.language = whisper_lang_str(lang_id);
                } else {
                    self.language = ""; //defaults to auto-detect
                }
            })
        .def_readwrite("suppress_blank", &WhisperFullParamsWrapper::suppress_blank)
        .def_readwrite("temperature", &WhisperFullParamsWrapper::temperature)
        .def_readwrite("max_initial_ts", &WhisperFullParamsWrapper::max_initial_ts)
        .def_readwrite("length_penalty", &WhisperFullParamsWrapper::length_penalty)
        .def_readwrite("temperature_inc", &WhisperFullParamsWrapper::temperature_inc)
        .def_readwrite("entropy_thold", &WhisperFullParamsWrapper::entropy_thold)
        .def_readwrite("logprob_thold", &WhisperFullParamsWrapper::logprob_thold)
        .def_readwrite("no_speech_thold", &WhisperFullParamsWrapper::no_speech_thold)
        // little hack for the internal stuct <undefined type issue>
        .def_property("greedy", [](WhisperFullParamsWrapper &self) {return py::dict("best_of"_a=self.greedy.best_of);},
                                 [](WhisperFullParamsWrapper &self, py::dict dict) {self.greedy.best_of = dict["best_of"].cast<int>();})
        .def_property("beam_search", [](WhisperFullParamsWrapper &self) {return py::dict("beam_size"_a=self.beam_search.beam_size, "patience"_a=self.beam_search.patience);},
                                [](WhisperFullParamsWrapper &self, py::dict dict) {self.beam_search.beam_size = dict["beam_size"].cast<int>(); self.beam_search.patience = dict["patience"].cast<float>();})
        .def_readwrite("new_segment_callback_user_data", &WhisperFullParamsWrapper::new_segment_callback_user_data)
        .def_readwrite("encoder_begin_callback_user_data", &WhisperFullParamsWrapper::encoder_begin_callback_user_data)
        .def_readwrite("logits_filter_callback_user_data", &WhisperFullParamsWrapper::logits_filter_callback_user_data);


    py::implicitly_convertible<whisper_full_params, WhisperFullParamsWrapper>();

    m.def("whisper_full_default_params", &whisper_full_default_params_wrapper);

    m.def("whisper_full", &whisper_full_wrapper, "Run the entire model: PCM -> log mel spectrogram -> encoder -> decoder -> text\n"
                                                 "Uses the specified decoding strategy to obtain the text.\n");

    m.def("whisper_full_parallel", &whisper_full_parallel_wrapper, "Split the input audio in chunks and process each chunk separately using whisper_full()\n"
                                                                    "It seems this approach can offer some speedup in some cases.\n"
                                                                    "However, the transcription accuracy can be worse at the beginning and end of each chunk.");

    m.def("whisper_full_n_segments", &whisper_full_n_segments_wrapper, "Number of generated text segments.\n"
                                                                       "A segment can be a few words, a sentence, or even a paragraph.\n");

    m.def("whisper_full_lang_id", &whisper_full_lang_id_wrapper, "Language id associated with the current context");
    m.def("whisper_full_get_segment_t0", &whisper_full_get_segment_t0_wrapper, "Get the start time of the specified segment");
    m.def("whisper_full_get_segment_t1", &whisper_full_get_segment_t1_wrapper, "Get the end time of the specified segment");

    m.def("whisper_full_get_segment_text", &whisper_full_get_segment_text_wrapper, "Get the text of the specified segment");
    m.def("whisper_full_n_tokens", &whisper_full_n_tokens_wrapper, "Get number of tokens in the specified segment.");

    m.def("whisper_full_get_token_text", &whisper_full_get_token_text_wrapper, "Get the token text of the specified token in the specified segment.");
    m.def("whisper_full_get_token_id", &whisper_full_get_token_id_wrapper, "Get the token text of the specified token in the specified segment.");

    m.def("whisper_full_get_token_data", &whisper_full_get_token_data_wrapper, "Get token data for the specified token in the specified segment.\n"
                                                                                "This contains probabilities, timestamps, etc.");

    m.def("whisper_full_get_token_p", &whisper_full_get_token_p_wrapper, "Get the probability of the specified token in the specified segment.");

    ////////////////////////////////////////////////////////////////////////////

    m.def("whisper_ctx_init_openvino_encoder", &whisper_ctx_init_openvino_encoder_wrapper, "Initialize OpenVINO encoder.");

    ////////////////////////////////////////////////////////////////////////////

    m.def("whisper_bench_memcpy", &whisper_bench_memcpy, "Temporary helpers needed for exposing ggml interface");
    m.def("whisper_bench_ggml_mul_mat", &whisper_bench_ggml_mul_mat, "Temporary helpers needed for exposing ggml interface");

    ////////////////////////////////////////////////////////////////////////////
    // Helper mechanism to set callbacks from python
    // The only difference from the C-Style API

    m.def("assign_new_segment_callback", &assign_new_segment_callback, "Assigns a new_segment_callback, takes <whisper_full_params> instance and a callable function with the same parameters which are defined in the interface",
        py::arg("params"), py::arg("callback"));

    m.def("assign_encoder_begin_callback", &assign_encoder_begin_callback, "Assigns an encoder_begin_callback, takes <whisper_full_params> instance and a callable function with the same parameters which are defined in the interface",
            py::arg("params"), py::arg("callback"));

    m.def("assign_logits_filter_callback", &assign_logits_filter_callback, "Assigns a logits_filter_callback, takes <whisper_full_params> instance and a callable function with the same parameters which are defined in the interface",
            py::arg("params"), py::arg("callback"));


    ////////////////////////////////////////////////////////////////////////////
    // Parakeet bindings

    m.attr("PARAKEET_SAMPLE_RATE") = PARAKEET_SAMPLE_RATE;
    m.attr("PARAKEET_HOP_LENGTH") = PARAKEET_HOP_LENGTH;

    py::class_<parakeet_context_wrapper>(m, "parakeet_context");
    py::class_<parakeet_state_wrapper>(m, "parakeet_state");

    py::class_<parakeet_token_data>(m, "parakeet_token_data")
            .def(py::init<>())
            .def_readwrite("id", &parakeet_token_data::id)
            .def_readwrite("duration_idx", &parakeet_token_data::duration_idx)
            .def_readwrite("duration_value", &parakeet_token_data::duration_value)
            .def_readwrite("frame_index", &parakeet_token_data::frame_index)
            .def_readwrite("p", &parakeet_token_data::p)
            .def_readwrite("plog", &parakeet_token_data::plog)
            .def_readwrite("t0", &parakeet_token_data::t0)
            .def_readwrite("t1", &parakeet_token_data::t1)
            .def_readwrite("is_word_start", &parakeet_token_data::is_word_start);

    m.def("parakeet_init_from_file", &parakeet_init_from_file_wrapper, "Loads a ggml parakeet model from file.\n"
                                                                     "Allocate (almost) all memory needed for the model.\n"
                                                                     "Return NULL on failure",
            py::arg("path_model"), py::arg("use_gpu") = true, py::arg("gpu_device") = 0,
            py::call_guard<py::gil_scoped_release>());

    m.def("parakeet_free", &parakeet_free_wrapper, "Frees all memory allocated by the model.");

    m.def("parakeet_init_state", &parakeet_init_state_wrapper, "Allocates a new inference state for the provided parakeet context.");
    m.def("parakeet_free_state", &parakeet_free_state_wrapper, "Frees the provided parakeet state.");

    py::enum_<parakeet_sampling_strategy>(m, "parakeet_sampling_strategy")
        .value("PARAKEET_SAMPLING_GREEDY", parakeet_sampling_strategy::PARAKEET_SAMPLING_GREEDY)
        .export_values();

    py::class_<parakeet_full_params>(m, "parakeet_full_params")
        .def(py::init<>())
        .def_readwrite("strategy", &parakeet_full_params::strategy)
        .def_readwrite("n_threads", &parakeet_full_params::n_threads)
        .def_readwrite("offset_ms", &parakeet_full_params::offset_ms)
        .def_readwrite("duration_ms", &parakeet_full_params::duration_ms)
        .def_readwrite("no_context", &parakeet_full_params::no_context)
        .def_readwrite("audio_ctx", &parakeet_full_params::audio_ctx)
        .def_readwrite("new_segment_callback_user_data", &parakeet_full_params::new_segment_callback_user_data)
        .def_readwrite("new_token_callback_user_data", &parakeet_full_params::new_token_callback_user_data);

    m.def("parakeet_full_default_params", &parakeet_full_default_params_wrapper, "Returns the default parameters for parakeet_full()");

    m.def("parakeet_full", &parakeet_full_wrapper, "Run the entire model: PCM -> log mel spectrogram -> encoder -> decoder -> text\n"
                                                   "If the audio fits within the model audio context window, the more efficient\n"
                                                   "fixed-size graph is used, otherwise a dynamic one is allocated.");

    m.def("parakeet_full_with_state", &parakeet_full_with_state_wrapper, "Same as parakeet_full(), but runs on the provided state");

    m.def("parakeet_chunk", &parakeet_chunk_wrapper, "Process a single chunk of audio data that fits within the model's audio context window.\n"
                                                     "This is more efficient than parakeet_full() for short audio clips.\n"
                                                     "The caller has to make sure the audio fits within the model audio context window.");

    m.def("parakeet_n_len", &parakeet_n_len_wrapper, "parakeet_n_len");
    m.def("parakeet_n_vocab", &parakeet_n_vocab_wrapper, "parakeet_n_vocab");
    m.def("parakeet_n_audio_ctx", &parakeet_n_audio_ctx_wrapper, "parakeet_n_audio_ctx");

    m.def("parakeet_token_to_str", &parakeet_token_to_str_wrapper, "parakeet_token_to_str");
    m.def("parakeet_token_to_bytes", &parakeet_token_to_bytes_wrapper, "parakeet_token_to_bytes");

    m.def("parakeet_full_n_segments", &parakeet_full_n_segments_wrapper, "Number of generated text segments.\n"
                                                                         "A segment can be a few words, a sentence, or even a paragraph.");
    m.def("parakeet_full_n_segments_from_state", &parakeet_full_n_segments_from_state_wrapper, "Number of generated text segments on the provided state.");

    m.def("parakeet_full_get_segment_t0", &parakeet_full_get_segment_t0_wrapper, "Get the start time of the specified segment");
    m.def("parakeet_full_get_segment_t1", &parakeet_full_get_segment_t1_wrapper, "Get the end time of the specified segment");
    m.def("parakeet_full_get_segment_t0_from_state", &parakeet_full_get_segment_t0_from_state_wrapper, "Get the start time of the specified segment on the provided state");
    m.def("parakeet_full_get_segment_t1_from_state", &parakeet_full_get_segment_t1_from_state_wrapper, "Get the end time of the specified segment on the provided state");

    m.def("parakeet_full_get_segment_text", &parakeet_full_get_segment_text_wrapper, "Get the text of the specified segment");
    m.def("parakeet_full_get_segment_text_from_state", &parakeet_full_get_segment_text_from_state_wrapper, "Get the text of the specified segment on the provided state");

    m.def("parakeet_full_n_tokens", &parakeet_full_n_tokens_wrapper, "Get number of tokens in the specified segment.");
    m.def("parakeet_full_n_tokens_from_state", &parakeet_full_n_tokens_from_state_wrapper, "Get number of tokens in the specified segment on the provided state.");

    m.def("parakeet_full_get_token_text", &parakeet_full_get_token_text_wrapper, "Get the token text of the specified token in the specified segment.");
    m.def("parakeet_full_get_token_text_from_state", &parakeet_full_get_token_text_from_state_wrapper, "Get the token text of the specified token in the specified segment on the provided state.");

    m.def("parakeet_full_get_token_id", &parakeet_full_get_token_id_wrapper, "Get the token id of the specified token in the specified segment.");
    m.def("parakeet_full_get_token_id_from_state", &parakeet_full_get_token_id_from_state_wrapper, "Get the token id of the specified token in the specified segment on the provided state.");

    m.def("parakeet_full_get_token_data", &parakeet_full_get_token_data_wrapper, "Get token data for the specified token in the specified segment.\n"
                                                                                 "This contains probabilities, timestamps, etc.");

    m.def("parakeet_full_get_token_data_from_state", &parakeet_full_get_token_data_from_state_wrapper, "Get token data for the specified token in the specified segment on the provided state.");

    m.def("parakeet_full_get_token_p", &parakeet_full_get_token_p_wrapper, "Get the probability of the specified token in the specified segment.");
    m.def("parakeet_full_get_token_p_from_state", &parakeet_full_get_token_p_from_state_wrapper, "Get the probability of the specified token in the specified segment on the provided state.");

    m.def("parakeet_print_timings", &parakeet_print_timings_wrapper, "parakeet_print_timings");
    m.def("parakeet_reset_timings", &parakeet_reset_timings_wrapper, "parakeet_reset_timings");

    m.def("parakeet_print_system_info", &parakeet_print_system_info, "parakeet_print_system_info");
    m.def("parakeet_version", &parakeet_version, "parakeet_version");

    m.def("assign_parakeet_new_segment_callback", &assign_parakeet_new_segment_callback, "Assigns a new_segment_callback, takes <parakeet_full_params> instance and a callable function with the same parameters which are defined in the interface",
            py::arg("params"), py::arg("callback"));

    m.def("assign_parakeet_new_token_callback", &assign_parakeet_new_token_callback, "Assigns a new_token_callback, takes <parakeet_full_params> instance and a callable function called for each newly predicted token, receiving (ctx, state, token_data, user_data)",
            py::arg("params"), py::arg("callback"));


#ifdef VERSION_INFO
    m.attr("__version__") = MACRO_STRINGIFY(VERSION_INFO);
#else
    m.attr("__version__") = "dev";
#endif
}
