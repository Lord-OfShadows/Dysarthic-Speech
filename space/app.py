"""Gradio demo for Hugging Face Spaces.

Set the Space variable DYSARTHRIA_MODEL to the Hub repo holding the exported
model (e.g. "<hf-username>/dysarthria-hubert-lora").
"""

import os

import gradio as gr

from dysarthria_detect import AudioTooShortError, DysarthriaDetector

MODEL = os.environ.get("DYSARTHRIA_MODEL")
if not MODEL:
    raise RuntimeError("Set the DYSARTHRIA_MODEL variable in the Space settings.")

detector = DysarthriaDetector.from_pretrained(MODEL)
SECS = detector.config.max_seconds

DESCRIPTION = f"""
Upload or record a short speech clip. A HuBERT-base model with LoRA adapters,
fine-tuned on the TORGO dataset with speaker-independent splits, estimates
whether the speech is **control** or **dysarthric**.

The model was trained on {SECS:.0f}-second clips. By default only the first
{SECS:.0f} s are scored; tick *score whole recording* to average over
{SECS:.0f}-second windows.

⚠️ **Research prototype, not a medical device.** It was trained on a small
dataset of a few speakers and must not be used to diagnose anyone.
"""


def classify(path, whole):
    if path is None:
        raise gr.Error("Please upload or record audio first.")
    try:
        pred = detector.predict(path, long_audio="windows" if whole else "truncate")
    except AudioTooShortError:
        raise gr.Error("That clip is too short. Please record at least a second of speech.")
    p = pred.probability
    details = (
        f"**p(dysarthric) = {p:.3f}** (decision threshold {pred.threshold:.3f})  \n"
        f"Analysed {pred.seconds_analysed:.1f} s of {pred.duration_seconds:.1f} s"
        + (f" in {len(pred.window_probabilities)} windows" if whole else "")
    )
    return {"Dysarthric": p, "Control": 1 - p}, pred.label_name.capitalize(), details


demo = gr.Interface(
    fn=classify,
    inputs=[
        gr.Audio(sources=["upload", "microphone"], type="filepath", label="Speech"),
        gr.Checkbox(label="Score whole recording (average over windows)", value=False),
    ],
    outputs=[
        gr.Label(num_top_classes=2, label="Scores"),
        gr.Textbox(label="Prediction at the tuned threshold"),
        gr.Markdown(),
    ],
    title="Dysarthric Speech Detection (HuBERT + LoRA)",
    description=DESCRIPTION,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
