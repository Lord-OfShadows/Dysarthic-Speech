"""Audio loading and preprocessing.

Mirrors ``preprocess_audio`` from the training notebooks (with augmentation
off): load mono at 16 kHz, drop clips shorter than 400 samples, keep the first
``max_samples`` samples and peak-normalise.
"""

from __future__ import annotations

import os
from typing import List, Optional, Union

import numpy as np

SAMPLE_RATE = 16_000
MIN_SAMPLES = 400  # same cut-off the notebooks use

AudioInput = Union[str, os.PathLike, np.ndarray]


class AudioTooShortError(ValueError):
    """Raised when a clip has fewer than ``MIN_SAMPLES`` samples at 16 kHz."""


def load_audio(source: AudioInput, sample_rate: Optional[int] = None) -> np.ndarray:
    """Return a mono float32 waveform at 16 kHz.

    ``source`` is a file path, or a NumPy array. Arrays must come with their
    ``sample_rate`` (they are resampled to 16 kHz if needed); stereo arrays
    shaped ``(n, channels)`` or ``(channels, n)`` are averaged to mono.
    """
    import librosa

    if isinstance(source, (str, os.PathLike)):
        audio, _ = librosa.load(os.fspath(source), sr=SAMPLE_RATE, mono=True)
        return audio.astype(np.float32)

    audio = np.asarray(source, dtype=np.float32)
    if sample_rate is None:
        raise ValueError("sample_rate is required when passing a raw array")
    if audio.ndim == 2:
        # Treat the smaller axis as channels.
        audio = audio.mean(axis=0 if audio.shape[0] < audio.shape[1] else 1)
    elif audio.ndim != 1:
        raise ValueError(f"expected 1-D or 2-D audio, got shape {audio.shape}")
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32)


def _normalise(audio: np.ndarray) -> np.ndarray:
    audio = audio / (np.max(np.abs(audio)) + 1e-8)
    if np.isnan(audio).any():
        raise ValueError("audio contains NaN values")
    return audio.astype(np.float32)


def preprocess(audio: np.ndarray, max_samples: int) -> np.ndarray:
    """Notebook-equivalent preprocessing: truncate to ``max_samples``, peak-normalise."""
    if len(audio) < MIN_SAMPLES:
        raise AudioTooShortError(
            f"clip is {len(audio)} samples at 16 kHz; at least {MIN_SAMPLES} are needed"
        )
    return _normalise(audio[:max_samples])


def windows(audio: np.ndarray, max_samples: int) -> List[np.ndarray]:
    """Split a long clip into back-to-back windows of ``max_samples``.

    Each window is normalised on its own, exactly like a training clip.
    A trailing window shorter than ``MIN_SAMPLES`` is dropped (unless it is
    the only one, in which case ``preprocess`` raises).
    """
    if len(audio) <= max_samples:
        return [preprocess(audio, max_samples)]
    out = []
    for start in range(0, len(audio), max_samples):
        chunk = audio[start : start + max_samples]
        if len(chunk) < MIN_SAMPLES:
            continue
        out.append(_normalise(chunk))
    return out
