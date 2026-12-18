"""Dysarthric speech detection with HuBERT + LoRA.

Research use only: this is not a clinical or diagnostic tool.
"""

from .audio import AudioTooShortError
from .detector import DetectorConfig, DysarthriaDetector, Prediction

__all__ = ["DysarthriaDetector", "DetectorConfig", "Prediction", "AudioTooShortError"]
__version__ = "0.1.0"
