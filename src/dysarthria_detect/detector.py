"""High-level inference API."""

from __future__ import annotations

import json
import logging
import os
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import torch

from . import audio as audio_utils
from .model import (
    DysarthriaClassifier,
    build_backbone,
    infer_head_shape,
    infer_lora_rank,
    load_head_weights,
    load_lora_weights,
    lora_only,
)

log = logging.getLogger(__name__)

CONFIG_NAME = "config.json"
LORA_NAME = "adapter.safetensors"
HEAD_NAME = "head.safetensors"
LABELS = ("control", "dysarthric")

# Clip length each notebook trained on. Neither notebook writes it to
# model_meta.json, so it is recognised from the head shape when missing.
_KNOWN_VARIANTS = {
    (256, 64): 3.0,  # dysarthria_hubert_lora_fixed / antioverfitting.ipynb (r=4)
    (128, 32): 5.0,  # dysarthria_hubert_lora_antioverfitting (1).ipynb (r=8)
}


@dataclass
class DetectorConfig:
    backbone: str = "facebook/hubert-base-ls960"
    lora_rank: int = 4
    lora_alpha: float = 8.0
    lora_targets: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    hidden_size: int = 768
    head_dims: List[int] = field(default_factory=lambda: [256, 64])
    max_seconds: float = 3.0
    threshold: float = 0.5
    sample_rate: int = audio_utils.SAMPLE_RATE

    @property
    def max_samples(self) -> int:
        return int(round(self.max_seconds * self.sample_rate))

    @classmethod
    def from_dict(cls, d: dict) -> "DetectorConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class Prediction:
    probability: float  # P(dysarthric), averaged over windows when windowing
    label: int  # 1 = dysarthric, 0 = control
    label_name: str
    threshold: float
    duration_seconds: float
    seconds_analysed: float
    window_probabilities: List[float]

    def to_dict(self) -> dict:
        return asdict(self)


def _load_tensor_file(path: Union[str, os.PathLike]) -> dict:
    path = os.fspath(path)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(sd, dict):
        raise ValueError(f"{path} does not contain a state dict")
    return sd


class DysarthriaDetector:
    """Binary control-vs-dysarthric classifier for short speech clips.

    Research use only. This is not a diagnostic tool.
    """

    def __init__(self, model: DysarthriaClassifier, feature_extractor, config: DetectorConfig,
                 device: Union[str, torch.device] = "cpu"):
        self.model = model.to(device).eval()
        self.feature_extractor = feature_extractor
        self.config = config
        self.device = torch.device(device)

    # ── construction ─────────────────────────────────────────────────────────

    @classmethod
    def _assemble(cls, config: DetectorConfig, lora_sd: dict, head_sd: dict, device) -> "DysarthriaDetector":
        from transformers import Wav2Vec2FeatureExtractor

        backbone = build_backbone(config.backbone, config.lora_rank, config.lora_alpha, config.lora_targets)
        hidden = backbone.config.hidden_size
        if hidden != config.hidden_size:
            raise ValueError(f"backbone hidden size {hidden} != head input {config.hidden_size}")
        load_lora_weights(backbone, lora_sd)
        model = DysarthriaClassifier(backbone, config.head_dims, hidden)
        load_head_weights(model.head, head_sd)
        fe = Wav2Vec2FeatureExtractor.from_pretrained(config.backbone)
        return cls(model, fe, config, device or ("cuda" if torch.cuda.is_available() else "cpu"))

    @classmethod
    def from_notebook_outputs(
        cls,
        lora_path: Union[str, os.PathLike],
        head_path: Union[str, os.PathLike],
        meta_path: Optional[Union[str, os.PathLike]] = None,
        *,
        max_seconds: Optional[float] = None,
        threshold: Optional[float] = None,
        backbone: Optional[str] = None,
        device: Optional[str] = None,
    ) -> "DysarthriaDetector":
        """Load ``dysarthria_lora_final.pt`` + ``dysarthria_head_final.pt`` (+ ``model_meta.json``)
        exactly as the Colab notebooks saved them."""
        meta = {}
        if meta_path:
            with open(meta_path) as f:
                meta = json.load(f)

        lora_sd = lora_only(_load_tensor_file(lora_path))
        head_sd = _load_tensor_file(head_path)
        hidden, head_dims = infer_head_shape(head_sd)
        rank = infer_lora_rank(lora_sd)
        if "lora_rank" in meta and int(meta["lora_rank"]) != rank:
            raise ValueError(f"model_meta.json says rank {meta['lora_rank']} but weights have rank {rank}")

        if max_seconds is None:
            max_seconds = meta.get("max_seconds")
        if max_seconds is None:
            max_seconds = _KNOWN_VARIANTS.get(tuple(head_dims))
            if max_seconds is None:
                max_seconds = 3.0
                warnings.warn("unknown head shape; assuming 3 s clips. Pass max_seconds= to override.")
            else:
                log.info("clip length not in metadata; using %.0f s for head %s", max_seconds, head_dims)

        config = DetectorConfig(
            backbone=backbone or meta.get("backbone", DetectorConfig.backbone),
            lora_rank=rank,
            # Both notebooks used alpha = 2 * rank.
            lora_alpha=float(meta.get("lora_alpha", 2 * rank)),
            lora_targets=list(meta.get("lora_targets", ["q_proj", "v_proj"])),
            hidden_size=hidden,
            head_dims=head_dims,
            max_seconds=float(max_seconds),
            threshold=float(threshold if threshold is not None else meta.get("best_threshold", 0.5)),
        )
        return cls._assemble(config, lora_sd, head_sd, device)

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: Union[str, os.PathLike],
        *,
        revision: Optional[str] = None,
        threshold: Optional[float] = None,
        device: Optional[str] = None,
    ) -> "DysarthriaDetector":
        """Load a folder written by :meth:`save_pretrained`, locally or from the Hugging Face Hub."""
        path = Path(path_or_repo_id)
        if not path.is_dir():
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(
                str(path_or_repo_id), revision=revision,
                allow_patterns=[CONFIG_NAME, LORA_NAME, HEAD_NAME],
            ))
        with open(path / CONFIG_NAME) as f:
            config = DetectorConfig.from_dict(json.load(f))
        if threshold is not None:
            config.threshold = float(threshold)
        return cls._assemble(config, _load_tensor_file(path / LORA_NAME),
                             _load_tensor_file(path / HEAD_NAME), device)

    def save_pretrained(self, directory: Union[str, os.PathLike]) -> Path:
        """Write a slim model folder (a few MB): LoRA tensors, head, config."""
        from safetensors.torch import save_file

        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        lora = {k: v.detach().cpu().contiguous()
                for k, v in self.model.backbone.state_dict().items() if "lora_" in k}
        head = {k: v.detach().cpu().contiguous() for k, v in self.model.head.state_dict().items()}
        save_file(lora, str(out / LORA_NAME))
        save_file(head, str(out / HEAD_NAME))
        with open(out / CONFIG_NAME, "w") as f:
            json.dump(asdict(self.config), f, indent=2)
        return out

    # ── inference ────────────────────────────────────────────────────────────

    @torch.inference_mode()
    def _probability(self, clip: np.ndarray) -> float:
        # Same feature-extractor call as the notebooks' per-speaker evaluation cell.
        enc = self.feature_extractor(
            clip,
            sampling_rate=self.config.sample_rate,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
            max_length=self.config.max_samples,
            truncation=True,
        )
        logit = self.model(enc["input_values"].to(self.device), enc["attention_mask"].to(self.device))
        return float(torch.sigmoid(logit.float()).item())

    def predict(
        self,
        source: audio_utils.AudioInput,
        sample_rate: Optional[int] = None,
        *,
        long_audio: str = "truncate",
    ) -> Prediction:
        """Classify one recording.

        ``long_audio="truncate"`` scores the first ``max_seconds`` (what the
        model was trained and evaluated on). ``"windows"`` scores every
        ``max_seconds`` window and averages the probabilities.
        """
        wav = audio_utils.load_audio(source, sample_rate)
        if long_audio == "truncate":
            clips = [audio_utils.preprocess(wav, self.config.max_samples)]
        elif long_audio == "windows":
            clips = audio_utils.windows(wav, self.config.max_samples)
        else:
            raise ValueError("long_audio must be 'truncate' or 'windows'")

        probs = [self._probability(c) for c in clips]
        p = float(np.mean(probs))
        label = int(p > self.config.threshold)  # notebooks use a strict ">"
        sr = self.config.sample_rate
        return Prediction(
            probability=p,
            label=label,
            label_name=LABELS[label],
            threshold=self.config.threshold,
            duration_seconds=len(wav) / sr,
            seconds_analysed=sum(len(c) for c in clips) / sr,
            window_probabilities=probs,
        )

    def predict_many(self, sources: Sequence[audio_utils.AudioInput], **kwargs) -> List[Prediction]:
        return [self.predict(s, **kwargs) for s in sources]
