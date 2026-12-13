

import _pywhispercpp as pw

import unittest
from unittest import TestCase

import numpy as np


class TestCAPI(TestCase):

    model_file = './whisper.cpp/models/for-tests-ggml-tiny.en.bin'

    def test_whisper_init_from_file(self):
        ctx = pw.whisper_init_from_file(self.model_file)
        self.assertIsInstance(ctx, pw.whisper_context)

    def test_whisper_lang_str(self):
        return self.assertEqual(pw.whisper_lang_str(0), 'en')

    def test_whisper_lang_id(self):
        return self.assertEqual(pw.whisper_lang_id('en'), 0)

    def test_whisper_full_params_language_set_to_de(self):
        params = pw.whisper_full_params()
        params.language = 'de'
        return self.assertEqual(params.language, 'de')
    
    def test_whisper_full_params_language_set_to_german(self):
        params = pw.whisper_full_params()
        params.language = 'german'
        return self.assertEqual(params.language, 'de')
    
    def test_whisper_full_params_context(self):    
    
        params = pw.whisper_full_params()
        # to ensure that the string is not cached
        prompt = str(10120923) + "A" + " test"
        params.initial_prompt = prompt
        print("Params Prompt: ", params.initial_prompt)
        del prompt
        import gc
        gc.collect()
        return self.assertEqual(params.initial_prompt, str(10120923) + "A test")
    
    def test_whisper_full_params_regex(self):    
        params = pw.whisper_full_params()
        val = str(10120923) + "A" + " test"
        params.suppress_regex = val
        print("Params Prompt: ", params.suppress_regex)
        del val
        import gc
        gc.collect()
        return self.assertEqual(params.suppress_regex, str(10120923) + "A" + " test") 

    def test_whisper_full_params_default(self):
        params = pw.whisper_full_default_params(pw.whisper_sampling_strategy.WHISPER_SAMPLING_GREEDY)
        self.assertIsInstance(params, pw.whisper_full_params)
        self.assertEqual(params.suppress_regex, "")
    
    def test_whisper_lang_id(self):
        return self.assertEqual(pw.whisper_lang_id('en'), 0)
    
    def test_whisper_full_params(self):
        params = pw.whisper_full_params()
        return self.assertIsInstance(params.n_threads, int)


class TestParakeetCAPI(TestCase):

    model_file = './whisper.cpp/models/for-tests-ggml-parakeet-tdt.bin'

    def test_parakeet_init_from_file(self):
        ctx = pw.parakeet_init_from_file(self.model_file, use_gpu=False)
        self.assertIsInstance(ctx, pw.parakeet_context)
        pw.parakeet_free(ctx)

    def test_parakeet_init_state(self):
        ctx = pw.parakeet_init_from_file(self.model_file, use_gpu=False)
        state = pw.parakeet_init_state(ctx)
        self.assertIsInstance(state, pw.parakeet_state)
        pw.parakeet_free_state(state)
        pw.parakeet_free(ctx)

    def test_parakeet_constants(self):
        self.assertEqual(pw.PARAKEET_SAMPLE_RATE, 16000)
        self.assertEqual(pw.PARAKEET_HOP_LENGTH, 160)

    def test_parakeet_full_params_default(self):
        params = pw.parakeet_full_default_params(pw.parakeet_sampling_strategy.PARAKEET_SAMPLING_GREEDY)
        self.assertIsInstance(params, pw.parakeet_full_params)
        self.assertIsInstance(params.n_threads, int)
        self.assertTrue(params.no_context)
        self.assertEqual(params.audio_ctx, 0)

    def test_parakeet_full_params_set(self):
        params = pw.parakeet_full_default_params(pw.parakeet_sampling_strategy.PARAKEET_SAMPLING_GREEDY)
        params.n_threads = 2
        params.no_context = False
        params.audio_ctx = 128
        self.assertEqual(params.n_threads, 2)
        self.assertFalse(params.no_context)
        self.assertEqual(params.audio_ctx, 128)

    def test_parakeet_n_audio_ctx(self):
        ctx = pw.parakeet_init_from_file(self.model_file, use_gpu=False)
        self.assertGreater(pw.parakeet_n_audio_ctx(ctx), 0)
        pw.parakeet_free(ctx)

    def test_parakeet_full_silence(self):
        ctx = pw.parakeet_init_from_file(self.model_file, use_gpu=False)
        audio = np.zeros(pw.PARAKEET_SAMPLE_RATE, dtype=np.float32)
        ret = pw.parakeet_full(ctx, pw.parakeet_full_default_params(pw.parakeet_sampling_strategy.PARAKEET_SAMPLING_GREEDY), audio, audio.size)
        self.assertEqual(ret, 0)
        pw.parakeet_free(ctx)


if __name__ == '__main__':
    
    unittest.main()
