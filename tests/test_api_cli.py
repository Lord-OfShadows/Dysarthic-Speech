import json

import numpy as np
import pytest
import torch
from peft import LoraConfig, inject_adapter_in_model
from transformers import HubertModel

from dysarthria_detect import AudioTooShortError, DysarthriaDetector
from dysarthria_detect.audio import MIN_SAMPLES, preprocess, windows
from dysarthria_detect.cli import main
from dysarthria_detect.model import build_head


@pytest.fixture(scope="module")
def exported(tiny_backbone, tmp_path_factory):
    d = tmp_path_factory.mktemp("nb")
    torch.manual_seed(7)
    hub = inject_adapter_in_model(LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]),
                                  HubertModel.from_pretrained(tiny_backbone))
    head = build_head(32, [256, 64])
    torch.save(hub.state_dict(), d / "lora.pt")
    torch.save(head.state_dict(), d / "head.pt")
    (d / "meta.json").write_text(json.dumps({"backbone": tiny_backbone, "best_threshold": 0.5}))
    out = d / "model"
    assert main(["export", "--lora", str(d / "lora.pt"), "--head", str(d / "head.pt"),
                 "--meta", str(d / "meta.json"), "--out", str(out)]) == 0
    return str(out)


def test_preprocess_rules():
    x = np.linspace(-2, 2, 50_000, dtype=np.float32)
    y = preprocess(x, 48_000)
    assert len(y) == 48_000 and np.isclose(np.abs(y).max(), 1, atol=1e-6)
    with pytest.raises(AudioTooShortError):
        preprocess(np.ones(MIN_SAMPLES - 1, np.float32), 48_000)
    w = windows(np.ones(48_000 * 2 + 100, np.float32), 48_000)
    assert [len(c) for c in w] == [48_000, 48_000]  # 100-sample tail dropped


def test_windows_mode(exported, wav_files):
    det = DysarthriaDetector.from_pretrained(exported, device="cpu")
    p = det.predict(wav_files["long"], long_audio="windows")
    assert len(p.window_probabilities) == 3  # 7.5 s at 3 s windows
    assert p.probability == pytest.approx(np.mean(p.window_probabilities))
    assert det.predict(wav_files["long"]).seconds_analysed == 3.0


def test_array_input(exported, wav_files):
    import soundfile as sf
    det = DysarthriaDetector.from_pretrained(exported, device="cpu")
    x, sr = sf.read(wav_files["short"], dtype="float32")
    assert det.predict(x, sr).probability == pytest.approx(
        det.predict(wav_files["short"]).probability, abs=1e-6)


def test_cli_predict(exported, wav_files, capsys):
    code = main(["predict", "--model", exported, "--json", wav_files["short"], wav_files["tiny"]])
    lines = [json.loads(l) for l in capsys.readouterr().out.strip().splitlines()]
    assert code == 1  # the tiny file fails
    assert lines[0]["label_name"] in ("control", "dysarthric")
    assert "error" in lines[1]


def test_api(exported, wav_files):
    from fastapi.testclient import TestClient
    from dysarthria_detect.api import create_app

    det = DysarthriaDetector.from_pretrained(exported, device="cpu")
    with TestClient(create_app(det)) as client:
        assert client.get("/health").json()["status"] == "ok"
        with open(wav_files["long"], "rb") as f:
            r = client.post("/predict?long_audio=windows", files={"file": ("a.wav", f, "audio/wav")})
        assert r.status_code == 200, r.text
        body = r.json()
        assert 0 <= body["probability"] <= 1 and len(body["window_probabilities"]) == 3
        with open(wav_files["tiny"], "rb") as f:
            assert client.post("/predict", files={"file": ("t.wav", f)}).status_code == 422
        r = client.post("/predict", files={"file": ("x.wav", b"not audio at all")})
        assert r.status_code == 400
