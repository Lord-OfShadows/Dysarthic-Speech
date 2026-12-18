"""Fixtures: a tiny random HuBERT saved to disk stands in for facebook/hubert-base-ls960,
so the tests run offline and fast while exercising the real loading code."""

import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import HubertConfig, HubertModel, Wav2Vec2FeatureExtractor

SR = 16000


@pytest.fixture(scope="session")
def tiny_backbone(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_hubert")
    torch.manual_seed(0)
    cfg = HubertConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        conv_dim=(16,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
    )
    HubertModel(cfg).save_pretrained(d)
    Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=SR, padding_value=0.0,
                             do_normalize=True, return_attention_mask=False).save_pretrained(d)
    return str(d)


def _tone(seconds, freq=220.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * freq * t) + 0.02 * rng.standard_normal(t.size)).astype(np.float32)


@pytest.fixture(scope="session")
def wav_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("wavs")
    files = {}
    for name, secs, f in [("short", 2.0, 180), ("long", 7.5, 260), ("tiny", 0.01, 200)]:
        p = d / f"{name}.wav"
        sf.write(p, _tone(secs, f), SR)
        files[name] = str(p)
    # A 44.1 kHz stereo file, to check resampling + downmix.
    p = d / "stereo44k.wav"
    x = np.stack([_tone(3, 300)] * 2, axis=1)
    import librosa
    sf.write(p, librosa.resample(x.T, orig_sr=SR, target_sr=44100).T, 44100)
    files["stereo44k"] = str(p)
    return files
