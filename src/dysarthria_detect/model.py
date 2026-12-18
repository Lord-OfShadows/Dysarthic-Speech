"""HuBERT + LoRA classifier, rebuilt to match the training notebooks.

The module layout (``backbone`` + ``pool`` + ``head`` as an ``nn.Sequential``
of LayerNorm -> [Linear, GELU, Dropout]* -> Linear) is kept identical so the
``state_dict`` files saved by the notebooks load without any key remapping.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn


class MeanStdPooling(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, D)
        mean = x.mean(dim=1)
        std = x.std(dim=1).clamp(min=1e-6)
        return torch.cat([mean, std], dim=1)  # (B, 2D)


def build_head(hidden: int, head_dims: Sequence[int], dropout: float = 0.0) -> nn.Sequential:
    layers: List[nn.Module] = [nn.LayerNorm(hidden * 2)]
    prev = hidden * 2
    for dim in head_dims:
        layers += [nn.Linear(prev, dim), nn.GELU(), nn.Dropout(dropout)]
        prev = dim
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


class DysarthriaClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, head_dims: Sequence[int], hidden: int):
        super().__init__()
        self.backbone = backbone
        self.pool = MeanStdPooling()
        self.head = build_head(hidden, head_dims)

    def forward(self, input_values, attention_mask=None):
        out = self.backbone(input_values=input_values, attention_mask=attention_mask)
        pooled = self.pool(out.last_hidden_state)
        return self.head(pooled)  # (B, 1) logits


def build_backbone(
    backbone: str,
    lora_rank: int,
    lora_alpha: float,
    lora_targets: Iterable[str] = ("q_proj", "v_proj"),
) -> nn.Module:
    """Load pretrained HuBERT and inject LoRA adapters the same way the notebooks did."""
    from peft import LoraConfig, inject_adapter_in_model
    from transformers import HubertModel

    hubert = HubertModel.from_pretrained(backbone)
    config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=list(lora_targets),
        lora_dropout=0.0,  # inference only
        bias="none",
    )
    return inject_adapter_in_model(config, hubert)


# ── state-dict helpers ────────────────────────────────────────────────────────

_PREFIXES = ("module.", "backbone.", "_orig_mod.")


def _strip_prefixes(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        changed = True
        while changed:
            changed = False
            for p in _PREFIXES:
                if k.startswith(p):
                    k, changed = k[len(p) :], True
        out[k] = v
    return out


def lora_only(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Keep just the LoRA tensors; the frozen base weights come from the Hub."""
    return {k: v for k, v in _strip_prefixes(sd).items() if "lora_" in k}


def infer_lora_rank(lora_sd: Dict[str, torch.Tensor]) -> int:
    for k, v in lora_sd.items():
        if "lora_A" in k and v.ndim == 2:
            return int(v.shape[0])
    raise ValueError("no lora_A weights found in the LoRA checkpoint")


def infer_head_shape(head_sd: Dict[str, torch.Tensor]) -> Tuple[int, List[int]]:
    """Return (backbone hidden size, hidden layer widths) from a head state dict."""
    head_sd = _strip_prefixes(head_sd)
    linear: List[Tuple[int, torch.Tensor]] = []
    norm_width = None
    for k, v in head_sd.items():
        m = re.fullmatch(r"(?:head\.)?(\d+)\.weight", k)
        if not m:
            continue
        idx = int(m.group(1))
        if v.ndim == 2:
            linear.append((idx, v))
        elif v.ndim == 1 and idx == 0:
            norm_width = int(v.shape[0])
    if norm_width is None or not linear:
        raise ValueError("does not look like a classifier-head state dict")
    linear.sort(key=lambda t: t[0])
    if int(linear[-1][1].shape[0]) != 1:
        raise ValueError("last head layer should have a single output")
    return norm_width // 2, [int(w.shape[0]) for _, w in linear[:-1]]


def load_lora_weights(backbone: nn.Module, lora_sd: Dict[str, torch.Tensor]) -> None:
    expected = {k for k in backbone.state_dict() if "lora_" in k}
    got = set(lora_sd)
    missing, unexpected = expected - got, got - expected
    if missing or unexpected:
        raise ValueError(
            "LoRA checkpoint does not match the model "
            f"(missing {sorted(missing)[:3]}..., unexpected {sorted(unexpected)[:3]}...). "
            "Check lora_rank / lora_targets / backbone."
        )
    backbone.load_state_dict(lora_sd, strict=False)


def load_head_weights(head: nn.Module, head_sd: Dict[str, torch.Tensor]) -> None:
    sd = {re.sub(r"^head\.", "", k): v for k, v in _strip_prefixes(head_sd).items()}
    head.load_state_dict(sd, strict=True)
