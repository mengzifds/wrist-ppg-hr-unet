"""Teacher -> Hybrid wrist PPG heart-rate estimation (public datasets)."""
__version__ = "0.1.0"

from .inference import HybridHRPredictor, infer_hr

__all__ = ["HybridHRPredictor", "infer_hr", "__version__"]
