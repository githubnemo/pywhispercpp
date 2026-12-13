#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
This module contains a simple Python API on-top of the C-style
[whisper.cpp](https://github.com/ggerganov/whisper.cpp) API.
"""
import importlib.metadata
import logging
import shutil
import sys
from pathlib import Path
from time import time
from typing import Union, Callable, List, TextIO, Tuple, Optional
import _pywhispercpp as pw
import numpy as np
import pywhispercpp.utils as utils
import pywhispercpp.constants as constants
import subprocess
import os
import tempfile
import wave

__author__ = "absadiki"
__copyright__ = "Copyright 2023, "
__license__ = "MIT"
__version__ = importlib.metadata.version('pywhispercpp')

logger = logging.getLogger(__name__)


class Segment:
    """
    A small class representing a transcription segment
    """

    def __init__(self, t0: int, t1: int, text: str, probability: float = np.nan):
        """
        :param t0: start time
        :param t1: end time
        :param text: text
        :param probability: Confidence score for the segment, computed as the geometric mean of
            the token probabilities for the segment (NaN if not calculated).
            This makes it interpretable as a probability in [0, 1].
        """
        self.t0 = t0
        self.t1 = t1
        self.text = text
        self.probability = probability

    def __str__(self):
        return f"t0={self.t0}, t1={self.t1}, text={self.text}, probability={self.probability}"

    def __repr__(self):
        return str(self)




class _BaseModel:
    """
    Base class holding the plumbing shared between ::: WhisperModel and ::: ParakeetModel,
    not intended to be used directly.
    """

    _new_segment_callback = None

    def __init__(self,
                 model_path: str,
                 params_sampling_strategy: int,
                 redirect_whispercpp_logs_to: Union[bool, TextIO, str, None] = False,
                 **params):
        self.model_path = model_path
        self._ctx = None
        self._params = self._create_params(params_sampling_strategy)
        # assign params
        self._set_params(params)
        self.redirect_whispercpp_logs_to = redirect_whispercpp_logs_to
        # init the model
        self._init_model()

    # hooks to be implemented by the subclasses

    def _create_params(self, params_sampling_strategy: int):
        raise NotImplementedError

    def _init_model(self) -> None:
        raise NotImplementedError

    def _free(self) -> None:
        raise NotImplementedError

    def _assign_new_segment_callback(self) -> None:
        raise NotImplementedError

    def _transcribe(self, audio: np.ndarray, n_processors: int = None):
        raise NotImplementedError

    def print_timings(self) -> None:
        raise NotImplementedError

    @staticmethod
    def get_params_schema() -> dict:
        raise NotImplementedError

    @staticmethod
    def system_info() -> None:
        raise NotImplementedError

    def transcribe(self,
                   media: Union[str, np.ndarray],
                   n_processors: int = None,
                   new_segment_callback: Callable[[Segment], None] = None,
                   **params) -> List[Segment]:
        """
        Transcribes the media provided as input and returns list of `Segment` objects.
        Accepts a media_file path (audio/video) or a raw numpy array.

        :param media: Media file path or a numpy array
        :param n_processors: if not None, it will run the transcription on multiple processes
        :param new_segment_callback: callback function that will be called when a new segment is generated
        :param params: keyword arguments for different whisper.cpp parameters, see ::: get_params_schema
        :return: List of transcription segments
        """
        if type(media) is np.ndarray:
            audio = media
        else:
            if not Path(media).exists():
                raise FileNotFoundError(media)
            audio = self._load_audio(media)

        # Handle extract_probability parameter
        self.extract_probability = params.pop('extract_probability', False)

        # update params if any
        self._set_params(params)

        # setting up callback
        if new_segment_callback:
            type(self)._new_segment_callback = new_segment_callback
            self._assign_new_segment_callback()

        # run inference
        start_time = time()
        logger.info("Transcribing ...")
        res = self._transcribe(audio, n_processors=n_processors)
        end_time = time()
        logger.info(f"Inference time: {end_time - start_time:.3f} s")
        return res

    @classmethod
    def _get_segments(cls, ctx, start: int, end: int, extract_probability: bool = False) -> List[Segment]:
        """
        Helper function to get generated segments between `start` and `end`,
        using the segment accessor bindings defined on the concrete class
        (`_seg_n_segments`, `_seg_get_segment_t0`, ...).

        :param ctx: model context
        :param start: start index
        :param end: end index
        :param extract_probability: whether to calculate token probabilities

        :return: list of segments
        """
        n = cls._seg_n_segments(ctx)
        assert end <= n, f"{end} > {n}: `End` index must be less or equal than the total number of segments"
        res = []
        for i in range(start, end):
            t0 = cls._seg_get_segment_t0(ctx, i)
            t1 = cls._seg_get_segment_t1(ctx, i)
            bytes = cls._seg_get_segment_text(ctx, i)
            text = bytes.decode('utf-8', errors='replace')

            avg_prob = np.nan

            # Only calculate probabilities if requested
            if extract_probability:
                n_tokens = cls._seg_n_tokens(ctx, i)
                if n_tokens == 1:
                    avg_prob = cls._seg_get_token_p(ctx, i, 0)
                elif n_tokens > 1:
                    total_logprob = 0.0
                    for j in range(n_tokens):
                        total_logprob += np.log(cls._seg_get_token_p(ctx, i, j))
                    avg_prob = np.exp(total_logprob / n_tokens)
                else:
                    avg_prob = np.nan

            res.append(Segment(t0, t1, text.strip(), probability=np.float32(avg_prob)))
        return res

    @classmethod
    def _call_new_segment_callback(cls, ctx, n_new, user_data) -> None:
        """
        Internal new_segment_callback, it just calls the user's callback with the `Segment` object
        :param ctx: whisper.cpp ctx param
        :param n_new: whisper.cpp n_new param
        :param user_data: whisper.cpp user_data param
        :return: None
        """
        n = cls._seg_n_segments(ctx)
        start = n - n_new
        res = cls._get_segments(ctx, start, n, False)
        for segment in res:
            cls._new_segment_callback(segment)

    def get_params(self) -> dict:
        """
        Returns a `dict` representation of the actual params

        :return: params dict
        """
        res = {}
        for param in dir(self._params):
            if param.startswith('__'):
                continue
            try:
                res[param] = getattr(self._params, param)
            except Exception:
                # ignore callback functions
                continue
        return res

    def _set_params(self, kwargs: dict) -> None:
        """
        Private method to set the kwargs params to the `Params` class
        :param kwargs: dict like object for the different params
        :return: None
        """
        for param in kwargs:
            setattr(self._params, param, kwargs[param])

    def _load_audio(self, media_file_path: str) -> np.array:
        """
         Helper method to return a `np.array` object from a media file
         If the media file is not a WAV file, it will try to convert it using ffmpeg

        :param media_file_path: Path of the media file
        :return: Numpy array
        """

        def wav_to_np(file_path):
            with wave.open(file_path, 'rb') as wf:
                num_channels = wf.getnchannels()
                sample_width = wf.getsampwidth()
                sample_rate = wf.getframerate()
                num_frames = wf.getnframes()

                if num_channels not in (1, 2):
                    raise Exception(f"WAV file must be mono or stereo")

                if sample_rate != self.MODEL_SAMPLE_RATE:
                    raise Exception(f"WAV file must be {self.MODEL_SAMPLE_RATE} Hz")

                if sample_width != 2:
                    raise Exception(f"WAV file must be 16-bit")

                raw = wf.readframes(num_frames)
                wf.close()
                audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                n = num_frames
                if num_channels == 1:
                    pcmf32 = audio / 32768.0
                else:
                    audio = audio.reshape(-1, 2)
                    # Averaging the two channels
                    pcmf32 = (audio[:, 0] + audio[:, 1]) / 65536.0
                return pcmf32

        if media_file_path.endswith('.wav'):
            return wav_to_np(media_file_path)
        else:
            if shutil.which('ffmpeg') is None:
                raise Exception(
                    "FFMPEG is not installed or not in PATH. Please install it, or provide a WAV file or a NumPy array instead!")

            temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            temp_file_path = temp_file.name
            temp_file.close()
            try:
                subprocess.run([
                    'ffmpeg', '-i', media_file_path, '-ac', '1', '-ar', str(self.MODEL_SAMPLE_RATE),
                    temp_file_path, '-y'
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return wav_to_np(temp_file_path)
            finally:
                os.remove(temp_file_path)


class WhisperModel(_BaseModel):
    """
    This class defines a Whisper.cpp model.

    Example usage.
    ```python
    model = WhisperModel('base.en', n_threads=6)
    segments = model.transcribe('file.mp3')
    for segment in segments:
        print(segment.text)
    ```
    """

    MODEL_SAMPLE_RATE = pw.WHISPER_SAMPLE_RATE

    # segment accessor bindings, used by ::: _BaseModel._get_segments
    _seg_n_segments       = staticmethod(pw.whisper_full_n_segments)
    _seg_get_segment_t0   = staticmethod(pw.whisper_full_get_segment_t0)
    _seg_get_segment_t1   = staticmethod(pw.whisper_full_get_segment_t1)
    _seg_get_segment_text = staticmethod(pw.whisper_full_get_segment_text)
    _seg_n_tokens         = staticmethod(pw.whisper_full_n_tokens)
    _seg_get_token_p      = staticmethod(pw.whisper_full_get_token_p)

    def __init__(self,
                 model: str = 'tiny',
                 models_dir: str = None,
                 params_sampling_strategy: int = 0,
                 redirect_whispercpp_logs_to: Union[bool, TextIO, str, None] = False,
                 **params):
        """
        :param model: The name of the model, one of the [AVAILABLE_MODELS](/pywhispercpp/#pywhispercpp.constants.AVAILABLE_MODELS),
                        (default to `tiny`), or a direct path to a `ggml` model.
        :param models_dir: The directory where the models are stored, or where they will be downloaded if they don't
                            exist, default to [MODELS_DIR](/pywhispercpp/#pywhispercpp.constants.MODELS_DIR) <user_data_dir/pywhsipercpp/models>
        :param params_sampling_strategy: 0 -> GREEDY, else BEAM_SEARCH
        :param redirect_whispercpp_logs_to: where to redirect the whisper.cpp logs, default to False (no redirection), accepts str file path, sys.stdout, sys.stderr, or use None to redirect to devnull
        :param params: keyword arguments for different whisper.cpp parameters,
                        see [WHISPER_PARAMS_SCHEMA](/pywhispercpp/#pywhispercpp.constants.WHISPER_PARAMS_SCHEMA)
        """
        if Path(model).is_file():
            model_path = model
        else:
            model_path = utils.download_model(model, models_dir)
        self._sampling_strategy = pw.whisper_sampling_strategy.WHISPER_SAMPLING_GREEDY if params_sampling_strategy == 0 else \
            pw.whisper_sampling_strategy.WHISPER_SAMPLING_BEAM_SEARCH
        super().__init__(model_path, params_sampling_strategy, redirect_whispercpp_logs_to, **params)

    def _create_params(self, params_sampling_strategy: int):
        return pw.whisper_full_default_params(self._sampling_strategy)

    def _init_model(self) -> None:
        """
        Private method to initialize the method from the bindings, it will be called automatically from the __init__
        :return:
        """
        logger.info("Initializing the model ...")

        with utils.redirect_stderr(to=self.redirect_whispercpp_logs_to):
            self._ctx = pw.whisper_init_from_file(self.model_path)
            pw.whisper_ctx_init_openvino_encoder(self._ctx)

    def _free(self) -> None:
        pw.whisper_free(self._ctx)

    def _assign_new_segment_callback(self) -> None:
        pw.assign_new_segment_callback(self._params, WhisperModel._call_new_segment_callback)

    def _transcribe(self, audio: np.ndarray, n_processors: int = None):
        """
        Private method to call the whisper.cpp/whisper_full function

        :param audio: numpy array of audio data
        :param n_processors: if not None, it will run whisper.cpp/whisper_full_parallel with n_processors
        :return:
        """

        if n_processors:
            pw.whisper_full_parallel(self._ctx, self._params, audio, audio.size, n_processors)
        else:
            pw.whisper_full(self._ctx, self._params, audio, audio.size)
        n = pw.whisper_full_n_segments(self._ctx)
        res = self._get_segments(self._ctx, 0, n, self.extract_probability)
        return res

    @staticmethod
    def get_params_schema() -> dict:
        """
        A simple link to ::: constants.WHISPER_PARAMS_SCHEMA
        :return: dict of params schema
        """
        return constants.WHISPER_PARAMS_SCHEMA

    @staticmethod
    def lang_max_id() -> int:
        """
        Returns number of supported languages.
        Direct binding to whisper.cpp/lang_max_id
        :return:
        """
        return pw.whisper_lang_max_id()

    def print_timings(self) -> None:
        """
        Direct binding to whisper.cpp/whisper_print_timings

        :return: None
        """
        pw.whisper_print_timings(self._ctx)

    @staticmethod
    def system_info() -> None:
        """
        Direct binding to whisper.cpp/whisper_print_system_info

        :return: None
        """
        return pw.whisper_print_system_info()

    @staticmethod
    def available_languages() -> list[str]:
        """
        Returns a list of supported language codes

        :return: list of supported language codes
        """
        n = pw.whisper_lang_max_id()
        res = []
        for i in range(n+1):
            res.append(pw.whisper_lang_str(i))
        return res

    def auto_detect_language(self,  media: Union[str, np.ndarray], offset_ms: int = 0, n_threads: int = 4) -> Tuple[Tuple[str, np.float32], dict[str, np.float32]]:
        """
        Automatic language detection using whisper.cpp/whisper_pcm_to_mel and whisper.cpp/whisper_lang_auto_detect

        :param media: Media file path or a numpy array
        :param offset_ms: offset in milliseconds
        :param n_threads: number of threads to use
        :return: ((detected_language, probability), probabilities for all languages)
        """
        if type(media) is np.ndarray:
            audio = media
        else:
            if not Path(media).exists():
                raise FileNotFoundError(media)
            audio = self._load_audio(media)

        pw.whisper_pcm_to_mel(self._ctx, audio, len(audio), n_threads)
        lang_max_id = self.lang_max_id()
        probs = np.zeros(lang_max_id, dtype=np.float32)
        auto_detect = pw.whisper_lang_auto_detect(self._ctx, offset_ms, n_threads, probs)
        langs = self.available_languages()
        lang_probs = {langs[i]: probs[i] for i in range(lang_max_id)}
        return (langs[auto_detect], probs[auto_detect]), lang_probs

    def __del__(self):
        """
        Free up resources
        :return: None
        """
        if getattr(self, '_ctx', None) is not None:
            self._free()


class ParakeetModel(_BaseModel):
    """
    This class defines a Parakeet model from the parakeet support in whisper.cpp.

    Example usage.
    ```python
    model = ParakeetModel('models/ggml-parakeet-tdt-0.6b-v3-f16.bin', n_threads=6)
    segments = model.transcribe('file.mp3')
    for segment in segments:
        print(segment.text)
    ```
    """

    MODEL_SAMPLE_RATE = pw.PARAKEET_SAMPLE_RATE

    # segment accessor bindings, used by ::: _BaseModel._get_segments
    _seg_n_segments       = staticmethod(pw.parakeet_full_n_segments)
    _seg_get_segment_t0   = staticmethod(pw.parakeet_full_get_segment_t0)
    _seg_get_segment_t1   = staticmethod(pw.parakeet_full_get_segment_t1)
    _seg_get_segment_text = staticmethod(pw.parakeet_full_get_segment_text)
    _seg_n_tokens         = staticmethod(pw.parakeet_full_n_tokens)
    _seg_get_token_p      = staticmethod(pw.parakeet_full_get_token_p)

    def __init__(self,
                 model: str,
                 use_gpu: bool = True,
                 gpu_device: int = 0,
                 redirect_whispercpp_logs_to: Union[bool, TextIO, str, None] = False,
                 **params):
        """
        :param model: Direct path to a `ggml` parakeet model file, e.g. `ggml-parakeet-tdt-0.6b-v3-f16.bin`
                        from https://huggingface.co/ggml-org/parakeet-GGUF
        :param use_gpu: whether to use GPU inference
        :param gpu_device: GPU device to use
        :param redirect_whispercpp_logs_to: where to redirect the whisper.cpp logs, default to False (no redirection), accepts str file path, sys.stdout, sys.stderr, or use None to redirect to devnull
        :param params: keyword arguments for different parakeet.cpp parameters,
                        see [PARAKEET_PARAMS_SCHEMA](/pywhispercpp/#pywhispercpp.constants.PARAKEET_PARAMS_SCHEMA)
        """
        if not Path(model).is_file():
            raise FileNotFoundError(
                f"Parakeet model file not found: {model}, "
                f"ParakeetModel only accepts a direct path to a `ggml` model file"
            )
        self.use_gpu = use_gpu
        self.gpu_device = gpu_device
        super().__init__(model, 0, redirect_whispercpp_logs_to, **params)

    def _create_params(self, params_sampling_strategy: int):
        return pw.parakeet_full_default_params(pw.parakeet_sampling_strategy.PARAKEET_SAMPLING_GREEDY)

    def _init_model(self) -> None:
        """
        Private method to initialize the method from the bindings, it will be called automatically from the __init__
        :return:
        """
        logger.info("Initializing the model ...")

        with utils.redirect_stderr(to=self.redirect_whispercpp_logs_to):
            self._ctx = pw.parakeet_init_from_file(self.model_path,
                                                   use_gpu=self.use_gpu,
                                                   gpu_device=self.gpu_device)

    def _free(self) -> None:
        pw.parakeet_free(self._ctx)

    def _assign_new_segment_callback(self) -> None:
        pw.assign_parakeet_new_segment_callback(self._params, ParakeetModel._call_new_segment_callback)

    def _transcribe(self, audio: np.ndarray, n_processors: int = None):
        """
        Private method to call the parakeet.cpp/parakeet_full function

        :param audio: numpy array of audio data
        :param n_processors: not supported by ParakeetModel
        :return:
        """

        if n_processors:
            raise NotImplementedError("n_processors is not supported by ParakeetModel")

        pw.parakeet_full(self._ctx, self._params, audio, audio.size)
        n = pw.parakeet_full_n_segments(self._ctx)
        res = self._get_segments(self._ctx, 0, n, self.extract_probability)
        return res

    @staticmethod
    def get_params_schema() -> dict:
        """
        A simple link to ::: constants.PARAKEET_PARAMS_SCHEMA
        :return: dict of params schema
        """
        return constants.PARAKEET_PARAMS_SCHEMA

    def print_timings(self) -> None:
        """
        Direct binding to parakeet.cpp/parakeet_print_timings

        :return: None
        """
        pw.parakeet_print_timings(self._ctx)

    @staticmethod
    def system_info() -> None:
        """
        Direct binding to parakeet.cpp/parakeet_print_system_info

        :return: None
        """
        return pw.parakeet_print_system_info()

    def __del__(self):
        """
        Free up resources
        :return: None
        """
        if getattr(self, '_ctx', None) is not None:
            self._free()
