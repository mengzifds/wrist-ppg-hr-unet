"""Checkpoint loading and inference on precomputed hybrid features."""
import numpy as np
import torch

from ..config import HR_MIN, HR_STEP, N_BINS
from ..datasets.loader import load_aux_file, load_frequency_file
from ..model.hmm import (
    bin_values,
    decode_sum_product,
    decode_viterbi,
    fit_transition_prior,
)
from ..train.common import model_from_config
from ..util.common import resolve_device, slice_wave


class HybridHRPredictor:
    """Loaded spectral/hybrid checkpoint with a simple NumPy interface."""

    def __init__(self, model, config, device="cpu", head_frames=6, tail_frames=None):
        self.model = model
        self.config = config
        self.device = resolve_device(device) if isinstance(device, str) else device
        self.model.to(self.device)
        self.model.eval()
        self.wave_shift = int(config.get("wave_shift", 0))
        self.head_frames = int(head_frames)
        if tail_frames is None:
            tail_frames = int(config.get("eval_tail_frames", 0))
        self.tail_frames = int(tail_frames)
        self.bins = bin_values(
            N_BINS, HR_MIN, HR_MIN + HR_STEP * N_BINS).astype(np.float32)

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device="cpu", head_frames=6,
                        tail_frames=None):
        dev = resolve_device(device)
        ck = torch.load(checkpoint_path, map_location=dev, weights_only=False)
        config = ck["config"]
        if config.get("model_type", "") not in ("hybrid", "hybrid_wesad"):
            raise ValueError(
                f"Checkpoint {checkpoint_path} is not a hybrid checkpoint: "
                f"model_type={config.get('model_type')!r}")
        model = model_from_config(config)
        model.load_state_dict(ck["model"])
        return cls(model, config, device=dev, head_frames=head_frames,
                   tail_frames=tail_frames)

    @torch.no_grad()
    def predict_logits(self, fd, motion, wave, activity, quality):
        x = torch.from_numpy(np.asarray(fd, dtype=np.float32)).unsqueeze(0).to(self.device)
        m = torch.from_numpy(np.asarray(motion, dtype=np.float32)).unsqueeze(0).to(self.device)
        w = torch.from_numpy(np.asarray(wave, dtype=np.float32)).unsqueeze(0).to(self.device)
        a = torch.from_numpy(np.asarray(activity, dtype=np.float32)).unsqueeze(0).to(self.device)
        q = torch.from_numpy(np.asarray(quality, dtype=np.float32)).unsqueeze(0).to(self.device)
        flog, slog = self.model(x, m, w, a, q)
        return flog[0].cpu().numpy(), slog[0].cpu().numpy()

    def predict(self, fd, motion, wave, activity, quality, tail_frames=None):
        """Return a dict with logits, probabilities, raw HR, and valid slice."""
        T = min(len(fd), len(motion), len(activity), len(quality))
        flog, slog = self.predict_logits(fd[:T], motion[:T], wave, activity[:T], quality[:T])
        flog = flog[:T]
        stop = T - int(self.tail_frames if tail_frames is None else tail_frames)
        if stop <= self.head_frames:
            raise ValueError(f"recording too short: T={T}")
        use = flog[self.head_frames:stop]
        prob = torch.softmax(torch.from_numpy(use), -1).numpy()
        hr = (prob * self.bins).sum(-1)
        return {
            "logits": use.astype(np.float32),
            "probs": prob.astype(np.float32),
            "hr_bpm": hr.astype(np.float32),
            "start_frame": self.head_frames,
        }

    def predict_npz(self, freq_npz, aux_npz, tail_frames=None):
        freq = load_frequency_file(freq_npz)
        aux = load_aux_file(aux_npz)
        T = min(len(freq["hr"]), len(aux["activity"]), len(aux["quality"]))
        wave = slice_wave(aux["wave"], self.wave_shift, 50 * T + 200)
        out = self.predict(freq["fd"][:T], freq["motion"][:T], wave,
                           aux["activity"][:T], aux["quality"][:T],
                           tail_frames=tail_frames)
        out["true_hr_bpm"] = freq["hr"][self.head_frames:self.head_frames + len(out["hr_bpm"])]
        return out


def infer_hr(freq_npz, aux_npz, checkpoint, device="cpu", decoding="raw",
             prior_labels=None, temperature=1.0, sigma_scale=1.0,
             prior_distr="gauss", tail_frames=None):
    """Convenience API returning HR (bpm) for one recording.

    ``decoding`` is ``"raw"`` (softmax expectation), ``"sum"`` (online
    sum-product), or ``"viterbi"`` (offline Viterbi).  HMM decoding requires
    ``prior_labels``: a list of training HR arrays (bpm) used to fit the
    transition prior.
    """
    predictor = HybridHRPredictor.from_checkpoint(
        checkpoint, device=device, tail_frames=tail_frames)
    out = predictor.predict_npz(freq_npz, aux_npz, tail_frames=tail_frames)
    if decoding == "raw":
        return out["hr_bpm"]
    if prior_labels is None:
        raise ValueError("prior_labels are required for sum/viterbi decoding")
    prob = out["probs"]
    if temperature != 1.0:
        logits = out["logits"] / float(temperature)
        prob = torch.softmax(torch.from_numpy(logits), -1).numpy()
    trans = fit_transition_prior(
        prior_labels, n_bins=N_BINS, min_bpm=HR_MIN,
        max_bpm=HR_MIN + HR_STEP * N_BINS, distr=prior_distr,
        sigma_scale=sigma_scale,
    )
    if decoding == "sum":
        return decode_sum_product(prob, trans, predictor.bins)
    if decoding == "viterbi":
        return decode_viterbi(prob, trans, predictor.bins)
    raise ValueError(f"Unknown decoding: {decoding!r}")
