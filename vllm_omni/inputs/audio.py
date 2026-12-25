# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Preserve Omni's audio waveforms across upstream decoder default changes."""

from io import BytesIO
from pathlib import Path

import numpy as np
import numpy.typing as npt
from vllm.multimodal.media import audio as audio_io

_UPSTREAM_LOAD_AUDIO = audio_io.load_audio


def _flac_length_unknown(path: BytesIO | Path | str) -> bool:
    if isinstance(path, BytesIO):
        header = path.read(26)
        path.seek(0)
    else:
        with open(path, "rb") as stream:
            header = stream.read(26)
    # STREAMINFO starts with a 34-byte block. Its 36-bit sample count is zero for unknown length.
    return (
        len(header) == 26
        and header[:4] == b"fLaC"
        and header[4] & 0x7F == 0
        and header[5:8] == b"\x00\x00\x22"
        and int.from_bytes(header[21:26], "big") & ((1 << 36) - 1) == 0
    )


def _decode_streaming_flac(
    path: BytesIO | Path | str,
    sr: float | None,
    mono: bool,
    max_duration_s: float | None,
    max_decode_bytes: int | None,
) -> tuple[npt.NDArray[np.float32], float]:
    class SequentialFlac(audio_io.soundfile.SoundFile):
        def seekable(self) -> bool:
            # SoundFile otherwise seeks after each read, which fails at an unspecified end of stream.
            return False

    chunks = []
    frames = 0
    with SequentialFlac(path) as stream:
        rate = stream.samplerate
        frame_bytes = stream.channels * np.dtype(np.float32).itemsize
        while True:
            block = stream.read(16384, dtype="float32")
            if not len(block):
                break
            frames += len(block)
            if max_duration_s is not None and frames > int(max_duration_s * rate):
                raise ValueError(
                    f"Audio exceeds maximum allowed duration of {max_duration_s}s (decoded {frames} frames)."
                )
            if max_decode_bytes is not None and frames * frame_bytes > max_decode_bytes:
                raise ValueError("Audio decode exceeded the PCM memory limit.")
            chunks.append(block.mean(axis=1) if mono and block.ndim == 2 else block)
    if not chunks:
        raise ValueError("No audio found in the input.")
    samples = np.concatenate(chunks).T
    if sr is not None and sr != rate:
        return audio_io.resample_audio_pyav(samples, orig_sr=rate, target_sr=sr), int(sr)
    return samples, rate


def load_audio_soundfile_first(
    path: BytesIO | Path | str,
    *,
    sr: float | None = 22050,
    mono: bool = True,
    max_duration_s: float | None = None,
    max_decode_bytes: int | None = None,
    backend: str | None = None,
) -> tuple[npt.NDArray[np.float32], float]:
    """Keep the pre-0.32 auto preference without restricting input formats.

    vLLM 0.32 prefers torchcodec, whose different decoded samples change
    Qwen2.5-Omni's BF16 audio features and mixed-media answers on L4.
    Explicit backend choices retain upstream behavior. Unsupported soundfile
    formats and missing dependencies use upstream's remaining decoder chain;
    recognized corrupt streams and decode-limit errors must still fail.
    """
    if backend in (None, "auto"):
        if isinstance(path, BytesIO):
            path.seek(0)
        try:
            if _flac_length_unknown(path):
                return _decode_streaming_flac(path, sr, mono, max_duration_s, max_decode_bytes)
            return audio_io.load_audio_soundfile(
                path,
                sr=sr,
                mono=mono,
                max_duration_s=max_duration_s,
                max_decode_bytes=max_decode_bytes,
            )
        except ImportError:
            pass
        except audio_io.soundfile.LibsndfileError as error:
            if error.code not in audio_io._BAD_SF_CODES:
                raise

    return _UPSTREAM_LOAD_AUDIO(
        path,
        sr=sr,
        mono=mono,
        max_duration_s=max_duration_s,
        max_decode_bytes=max_decode_bytes,
        backend=backend,
    )


def apply_soundfile_first_audio_decode_patch() -> None:
    # The original loader is captured once in this module; repeated patch
    # installation (including reloading vllm_omni.patch) never nests wrappers.
    audio_io.load_audio = load_audio_soundfile_first
