"""The package must give the same probabilities as the notebook code.

The reference path below is copied from the notebooks (model definition,
LoRA injection, preprocess_audio, and the per-speaker evaluation cell), and
the checkpoint files are written with the same torch.save calls.
"""

import json

import librosa
import numpy as np
import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, inject_adapter_in_model
from transformers import HubertModel, Wav2Vec2FeatureExtractor

from dysarthria_detect import DysarthriaDetector

SR = 16000


# ── copied from the notebooks ────────────────────────────────────────────────
class MeanStdPooling(nn.Module):
    def forward(self, x):
        mean = x.mean(dim=1)
        std = x.std(dim=1).clamp(min=1e-6)
        return torch.cat([mean, std], dim=1)


class NotebookClassifier(nn.Module):
    def __init__(self, backbone, hidden, dims, dropout):
        super().__init__()
        self.backbone = backbone
        self.pool = MeanStdPooling()
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, dims[0]), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dims[0], dims[1]), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dims[1], 1),
        )

    def forward(self, input_values, attention_mask=None):
        out = self.backbone(input_values=input_values, attention_mask=attention_mask)
        return self.head(self.pool(out.last_hidden_state))


def notebook_preprocess(path, max_samples):
    audio, _ = librosa.load(path, sr=SR, mono=True)
    if len(audio) < 400:
        return None
    audio = audio / (np.max(np.abs(audio)) + 1e-8)
    audio = audio[:max_samples]
    audio = audio / (np.max(np.abs(audio)) + 1e-8)
    return audio.astype(np.float32)
# ─────────────────────────────────────────────────────────────────────────────

VARIANTS = {
    # name: (rank, alpha, head dims, dropout, seconds, meta keys written by that notebook)
    "fixed_r4": (4, 8, (256, 64), 0.5, 3, {"lora_rank": 4, "lora_alpha": 8}),
    "antioverfit_r8": (8, 16, (128, 32), 0.6, 5, {"lora_rank": 8, "lora_alpha": 16, "lora_dropout": 0.2}),
}


@pytest.fixture(params=list(VARIANTS))
def notebook_outputs(request, tiny_backbone, tmp_path):
    rank, alpha, dims, dropout, secs, meta_extra = VARIANTS[request.param]
    torch.manual_seed(123)
    hubert = HubertModel.from_pretrained(tiny_backbone)
    hubert_lora = inject_adapter_in_model(
        LoraConfig(r=rank, lora_alpha=alpha, target_modules=["q_proj", "v_proj"],
                   lora_dropout=0.1, bias="none", task_type=None), hubert)
    # lora_B starts at zero; give it values as if trained, so LoRA actually matters.
    with torch.no_grad():
        for n, p in hubert_lora.named_parameters():
            if "lora_" in n:
                p.normal_(0, 0.1)
    model = NotebookClassifier(hubert_lora, hubert.config.hidden_size, dims, dropout).eval()
    with torch.no_grad():
        for p in model.head.parameters():
            p.add_(torch.randn_like(p) * 0.05)

    lora_p, head_p, meta_p = tmp_path / "lora.pt", tmp_path / "head.pt", tmp_path / "model_meta.json"
    torch.save(hubert_lora.state_dict(), lora_p)
    torch.save(model.head.state_dict(), head_p)
    meta = {"backbone": tiny_backbone, "lora_targets": ["q_proj", "v_proj"],
            "best_threshold": 0.4321, **meta_extra}
    meta_p.write_text(json.dumps(meta))
    fe = Wav2Vec2FeatureExtractor.from_pretrained(tiny_backbone)
    return dict(model=model, fe=fe, max_samples=SR * secs, secs=secs, rank=rank,
                paths=(lora_p, head_p, meta_p))


def reference_prob(nb, path):
    audio = notebook_preprocess(path, nb["max_samples"])
    enc = nb["fe"](audio, sampling_rate=SR, return_tensors="pt", padding=True,
                   return_attention_mask=True, max_length=nb["max_samples"], truncation=True)
    with torch.no_grad():
        logit = nb["model"](enc["input_values"], enc["attention_mask"]).item()
    return torch.sigmoid(torch.tensor(logit)).item()


def test_matches_notebook(notebook_outputs, wav_files):
    nb = notebook_outputs
    det = DysarthriaDetector.from_notebook_outputs(*nb["paths"], device="cpu")
    assert det.config.lora_rank == nb["rank"]
    assert det.config.max_seconds == nb["secs"]  # recovered from head shape
    assert det.config.threshold == pytest.approx(0.4321)
    for name in ["short", "long", "stereo44k"]:
        ref = reference_prob(nb, wav_files[name])
        got = det.predict(wav_files[name]).probability
        assert got == pytest.approx(ref, abs=1e-5), name
    # And the predictions are not trivially constant.
    probs = [det.predict(wav_files[n]).probability for n in ["short", "long"]]
    assert all(0.01 < p < 0.99 for p in probs), probs
    assert abs(probs[0] - probs[1]) > 1e-3, probs


def test_lora_weights_really_loaded(notebook_outputs, wav_files):
    """Zeroing the loaded LoRA weights must change the output."""
    det = DysarthriaDetector.from_notebook_outputs(*notebook_outputs["paths"], device="cpu")
    p1 = det.predict(wav_files["short"]).probability
    with torch.no_grad():
        for n, p in det.model.named_parameters():
            if "lora_B" in n:
                p.zero_()
    assert det.predict(wav_files["short"]).probability != pytest.approx(p1, abs=1e-4)


def test_export_roundtrip(notebook_outputs, wav_files, tmp_path):
    det = DysarthriaDetector.from_notebook_outputs(*notebook_outputs["paths"], device="cpu")
    out = det.save_pretrained(tmp_path / "exported")
    from safetensors.torch import load_file
    keys = load_file(str(out / "adapter.safetensors")).keys()
    assert keys and all("lora_" in k for k in keys)  # frozen base weights are not duplicated
    det2 = DysarthriaDetector.from_pretrained(out, device="cpu")
    assert det2.config == det.config
    for name in ["short", "long"]:
        assert det2.predict(wav_files[name]).probability == pytest.approx(
            det.predict(wav_files[name]).probability, abs=1e-6)
