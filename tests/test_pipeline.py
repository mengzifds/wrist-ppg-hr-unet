"""End-to-end synthetic smoke tests for the public Teacher -> Hybrid release."""
import io
import json
import os
import pickle
import tempfile
import unittest
import zipfile

import numpy as np
import torch
from scipy.io import savemat

import infer_hr
import train_eval
from wrist_ppg_hr.datasets import bami, ieee, ppgdalia, wesad
from wrist_ppg_hr.datasets.folds import make_loso_folds
from wrist_ppg_hr.datasets.registry import get_dataset_spec
from wrist_ppg_hr.inference import HybridHRPredictor
from wrist_ppg_hr.model.hmm import (
    bin_values,
    decode_sum_product,
    decode_viterbi,
    fit_transition_prior,
)
from wrist_ppg_hr.model.hybrid import HybridWESADNet
from wrist_ppg_hr.model.spectral_unet import FreqUNet
from wrist_ppg_hr.preprocessing.features import (
    encode_labels,
    quality_features,
    spec_windows,
    to80,
)


def _write_subject(root, subject, kind, T=24, seed=0, add_aug=True):
    rng = np.random.default_rng(seed)
    layout_wesad = kind == "wesad"
    n_ch = 2 if layout_wesad else 4
    tags = ["orig", "aug_time_s1.1000"] if add_aug else ["orig"]
    for tag in tags:
        if layout_wesad:
            fdir = os.path.join(root, "wesad") if tag == "orig" else os.path.join(root, tag, "wesad")
            adir = os.path.join(root, "aux_time", "orig" if tag == "orig" else tag, "wesad")
        else:
            subdir = {
                "ppgdalia": "", "bami1": "bami1", "bami2": "bami2",
                "ieee_train": "train", "ieee_test": "test",
            }[kind]
            fdir = os.path.join(root, "freq", "full" if tag == "orig" else tag, subdir)
            adir = os.path.join(root, "aux", "orig" if tag == "orig" else tag, subdir)
        os.makedirs(fdir, exist_ok=True)
        os.makedirs(adir, exist_ok=True)
        fd = rng.normal(size=(T, 80, n_ch)).astype(np.float16)
        mo = rng.normal(size=(T, 1)).astype(np.float32)
        hrb = 70.0 + 4.0 * np.sin(np.arange(T) / 3.0)
        hrn = ((hrb / 100.0) - 1.0).astype(np.float32).reshape(-1, 1)
        np.savez(os.path.join(fdir, subject + ".npz"), fd=fd, motion=mo, hr=hrn,
                 gt=hrn, hr_q=hrn, ar=hrn)
        wave = rng.normal(size=50 * T + 200).astype(np.float16)
        act = np.log1p(np.abs(rng.normal(size=(T, 1)))).astype(np.float32)
        qual = rng.random((T, 6)).astype(np.float32)
        key = "bvp" if layout_wesad else "wave"
        np.savez(os.path.join(adir, subject + ".npz"), **{key: wave},
                 activity=act, quality=qual)


def _make_synthetic_dataset(kind, root):
    if kind == "ppgdalia":
        subjects = ["S1", "S2", "S3"]
        fold_style = "explicit"
        folds_path = os.path.join(root, "folds_loso.json")
    elif kind == "wesad":
        subjects = ["S1", "S2", "S3"]
        fold_style = "subjects"
        folds_path = os.path.join(root, "wesad_folds.json")
    elif kind in ("bami1", "bami2"):
        subjects = [f"BAMI{kind[-1]}_{i}" for i in (1, 2, 3)]
        fold_style = "subjects"
        folds_path = os.path.join(os.path.dirname(root), f"{kind}_folds.json")
    else:
        subjects = ["train_g00", "train_g01", "train_g02"]
        fold_style = "explicit"
        folds_path = os.path.join(root, "folds_train_loso.json")
    os.makedirs(root, exist_ok=True)
    for i, s in enumerate(subjects):
        _write_subject(root, s, kind, T=24, seed=i + 10, add_aug=True)
    with open(folds_path, "w", encoding="utf-8") as fh:
        json.dump(make_loso_folds(subjects, fold_style=fold_style), fh, indent=2)


class TestCoreModules(unittest.TestCase):
    def test_spectral_and_hybrid_shapes(self):
        unet = FreqUNet(in_channels=5, base=16, max_channels=32, down_stages=4,
                        n_bins=80, norm_type="window_groupnorm", norm_window=40,
                        window_mode="steps", bottleneck_lstm=True,
                        lstm_hidden=16, limited_lookahead=0)
        x = torch.randn(2, 17, 80, 4)
        m = torch.randn(2, 17, 1)
        hr, logits = unet(x, m)
        self.assertEqual(tuple(logits.shape), (2, 17, 80))
        self.assertEqual(tuple(hr.shape), (2, 17))

        unet4 = FreqUNet(in_channels=5, base=16, max_channels=32, down_stages=4,
                         n_bins=80, norm_type="window_groupnorm", norm_window=40,
                         window_mode="steps", bottleneck_lstm=True,
                         lstm_hidden=16, limited_lookahead=4)
        _, logits4 = unet4(x, m)
        self.assertEqual(tuple(logits4.shape), (2, 17, 80))

        hybrid = HybridWESADNet(spec_in_channels=5, spec_bottleneck_lstm=True,
                                spec_limited_lookahead=0)
        fd = torch.randn(2, 17, 80, 4)
        wave = torch.randn(2, 50 * 17 + 200)
        act = torch.randn(2, 17, 1)
        qual = torch.randn(2, 17, 6)
        flog, slog = hybrid(fd, m, wave, act, qual)
        self.assertEqual(tuple(flog.shape), (2, 17, 80))
        self.assertEqual(tuple(slog.shape), (2, 17, 80))

    def test_hmm_decoders(self):
        probs = np.full((12, 80), 1.0 / 80, dtype=np.float32)
        probs[:, 16] = 0.5
        trans = fit_transition_prior([np.linspace(60, 100, 50)], n_bins=80,
                                     min_bpm=35, max_bpm=235)
        bins = bin_values(80, 35, 235).astype(np.float32)
        raw = (probs * bins).sum(-1)
        sp = decode_sum_product(probs, trans, bins)
        vit = decode_viterbi(probs, trans, bins)
        for arr in (raw, sp, vit):
            self.assertEqual(arr.shape, (12,))
            self.assertTrue(np.isfinite(arr).all())

    def test_features_and_folds(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2000, 3)).astype(np.float32)
        raw = np.abs(rng.normal(size=(40, 200))).astype(np.float32)
        self.assertEqual(quality_features(raw, pair_average=True).shape, (20, 6))
        self.assertEqual(raw.shape, (40, 200))
        # spec_windows frame shape and 80-bin mapping
        sig = rng.normal(size=(2000, 1)).astype(np.float32)
        sp = spec_windows(sig, T=5)
        self.assertEqual(sp.shape, (5, 200, 1))
        self.assertEqual(to80(np.abs(rng.normal(size=(5, 200, 4)))).shape, (5, 80, 4))
        hrn, hqn = encode_labels(np.array([70.0, 150.0], dtype=np.float32))
        self.assertEqual(hrn.shape, (2, 1))
        self.assertTrue(np.allclose(hqn, hrn, atol=2.5 / 100.0))
        folds = make_loso_folds(["A", "B", "C"], "explicit")
        self.assertEqual(len(folds), 3)
        self.assertEqual(folds[0]["test"], ["A"])
        self.assertEqual(folds[0]["val"], ["B"])
        self.assertEqual(folds[0]["train"], ["C"])

    def test_dataset_specs(self):
        for name in ("ppgdalia", "wesad", "bami1", "bami2", "ieee_train", "ieee_test"):
            spec = get_dataset_spec(name, data_root="/tmp/example_root")
            self.assertEqual(spec.root, "/tmp/example_root")
            self.assertTrue(spec.folds_path.endswith(".json"))


class TestSyntheticPipelines(unittest.TestCase):
    def _run_pipeline(self, kind, root, teacher_mode=None, crop=4):
        work = tempfile.mkdtemp(prefix=f"wrist_{kind}_")
        teacher_dir = os.path.join(work, "teacher")
        hybrid_dir = os.path.join(work, "hybrid")
        common = ["--dataset", kind, "--data-root", root, "--folds", "0",
                  "--eval-every", "1", "--batch-size", "2", "--crop", str(crop),
                  "--device", "cpu", "--seed", "1", "--overwrite"]
        teach_args = ["teacher", "--out-dir", teacher_dir, "--steps", "1"] + common
        if teacher_mode:
            teach_args += ["--teacher-mode", teacher_mode]
        if teacher_mode == "distill":
            teach_args += ["--base-steps", "1"]
        train_eval.main(teach_args)
        self.assertTrue(os.path.exists(os.path.join(teacher_dir, "fold0", "best.pth")))
        if teacher_mode == "distill":
            self.assertTrue(os.path.exists(
                os.path.join(teacher_dir, "fold0", "base_teacher_best.pth")))

        hybrid_args = ["hybrid", "--teacher-dir", teacher_dir,
                       "--out-dir", hybrid_dir, "--p1-steps", "1",
                       "--p2-steps", "1"] + common
        train_eval.main(hybrid_args)
        ckpt = os.path.join(hybrid_dir, "fold0", "best.pth")
        self.assertTrue(os.path.exists(ckpt))
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.assertIn("config", ck)
        self.assertEqual(ck["config"]["model_type"], "hybrid")

        train_eval.main(["eval", "--dataset", kind, "--data-root", root,
                         "--ckpt-dir", hybrid_dir, "--folds", "0",
                         "--device", "cpu"])
        self.assertTrue(os.path.exists(os.path.join(hybrid_dir, "summary.json")))
        with open(os.path.join(hybrid_dir, "summary.json"), encoding="utf-8") as fh:
            summary = json.load(fh)
        self.assertIn("raw", summary["methods"])
        self.assertIn("sum", summary["methods"])
        self.assertIn("vit", summary["methods"])
        return hybrid_dir

    def test_ppgdalia_cli_pipeline_and_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "ppgdalia_root")
            _make_synthetic_dataset("ppgdalia", root)
            hybrid_dir = self._run_pipeline("ppgdalia", root, teacher_mode="direct")
            ckpt = os.path.join(hybrid_dir, "fold0", "best.pth")
            pred = HybridHRPredictor.from_checkpoint(ckpt, device="cpu")
            out = pred.predict_npz(
                os.path.join(root, "freq/full/S1.npz"),
                os.path.join(root, "aux/orig/S1.npz"),
            )
            self.assertGreater(len(out["hr_bpm"]), 0)
            self.assertEqual(out["probs"].shape[1], 80)

    def test_wesad_distill_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "wesad_root")
            _make_synthetic_dataset("wesad", root)
            self._run_pipeline("wesad", root, teacher_mode="distill")

    def test_bami_and_ieee_pipelines(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ("bami1", "ieee_train"):
                root = os.path.join(tmp, kind, "root")
                _make_synthetic_dataset(kind, root)
                self._run_pipeline(kind, root, teacher_mode="direct")

    def test_inference_cli(self):
        work = tempfile.mkdtemp(prefix="wrist_infer_")
        root = os.path.join(work, "ppgdalia_root")
        _make_synthetic_dataset("ppgdalia", root)
        teacher_dir = os.path.join(work, "teacher")
        hybrid_dir = os.path.join(work, "hybrid")
        common = ["--dataset", "ppgdalia", "--data-root", root, "--folds", "0",
                  "--eval-every", "1", "--batch-size", "2", "--crop", "4",
                  "--device", "cpu", "--seed", "1", "--overwrite"]
        train_eval.main(["teacher", "--out-dir", teacher_dir, "--steps", "1"] + common)
        train_eval.main(["hybrid", "--teacher-dir", teacher_dir, "--out-dir",
                         hybrid_dir, "--p1-steps", "1", "--p2-steps", "1"] + common)
        out_csv = os.path.join(work, "pred.csv")
        infer_hr.main([
            "--checkpoint", os.path.join(hybrid_dir, "fold0", "best.pth"),
            "--freq-npz", os.path.join(root, "freq/full/S1.npz"),
            "--aux-npz", os.path.join(root, "aux/orig/S1.npz"),
            "--out-csv", out_csv, "--device", "cpu",
        ])
        self.assertTrue(os.path.exists(out_csv))


class TestSyntheticBuilders(unittest.TestCase):
    def test_feature_builders_synthetic_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            # ---- BAMI ----
            raw_bami = os.path.join(tmp, "BAMI")
            os.makedirs(os.path.join(raw_bami, "BAMI-1"), exist_ok=True)
            rng = np.random.default_rng(0)
            dur_s = 80
            ppg = rng.normal(size=(dur_s * 50, 3)).astype(np.float64)
            acc = rng.normal(size=(dur_s * 50, 3)).astype(np.float64)
            hr = 70 + 5 * np.sin(np.arange(dur_s) / 5.0)
            savemat(os.path.join(raw_bami, "BAMI-1", "BAMI1_1.mat"),
                    {"rawPPG": ppg.T, "rawAcc": acc.T, "bpm_ecg": hr})
            out_bami = os.path.join(tmp, "bami_out")
            bami.build_bami(raw_root=raw_bami, out_root=out_bami,
                            datasets=[1], factors=[], workers=1, limit=1)
            f = np.load(os.path.join(out_bami, "freq/full/bami1/BAMI1_1.npz"))
            a = np.load(os.path.join(out_bami, "aux/orig/bami1/BAMI1_1.npz"))
            self.assertEqual(f["fd"].shape[1:], (80, 4))
            self.assertEqual(a["quality"].shape[1], 6)

            # ---- WESAD ----
            raw_wesad = os.path.join(tmp, "WESAD")
            for si, s in enumerate(["S1", "S2", "S3"]):
                os.makedirs(os.path.join(raw_wesad, s), exist_ok=True)
                dur = 120.0
                t_bvp = np.arange(int(dur * 64)) / 64.0
                t_acc = np.arange(int(dur * 32)) / 32.0
                t_ecg = np.arange(int(dur * 700)) / 700.0
                hr0 = 70 + si
                bvp = (np.sin(2 * np.pi * (hr0 / 60) * t_bvp) + 0.05 * rng.normal(size=len(t_bvp)))[:, None].astype(np.float32)
                acc = (0.1 * np.sin(2 * np.pi * 1.2 * t_acc)[:, None] + 0.02 * rng.normal(size=(len(t_acc), 3))).astype(np.float32)
                ecg = np.zeros(len(t_ecg), dtype=np.float32)
                for t0 in np.arange(0.5, dur - 0.5, 60.0 / hr0):
                    ecg += np.exp(-0.5 * ((t_ecg - t0) / 0.012) ** 2).astype(np.float32)
                d = {b"signal": {b"wrist": {b"BVP": bvp, b"ACC": acc},
                                 b"chest": {b"ECG": ecg[:, None]}}}
                with open(os.path.join(raw_wesad, s, s + ".pkl"), "wb") as fh:
                    pickle.dump(d, fh, protocol=0)
            out_wesad = os.path.join(tmp, "wesad_out")
            wesad.build_wesad(raw_root=raw_wesad, out_root=out_wesad,
                              factors=[], workers=1)
            fw = np.load(os.path.join(out_wesad, "wesad/S1.npz"))
            aw = np.load(os.path.join(out_wesad, "aux_time/orig/wesad/S1.npz"))
            self.assertEqual(fw["fd"].shape[1:], (80, 2))
            self.assertIn("bvp", aw.files)
            with open(os.path.join(out_wesad, "wesad_folds.json"), encoding="utf-8") as fh:
                self.assertEqual(len(json.load(fh)), 3)

            # ---- IEEE ----
            raw_ieee = os.path.join(tmp, "IEEE")
            os.makedirs(raw_ieee, exist_ok=True)
            for split in ("TRAIN", "TEST"):
                lines = []
                for gi in range(3):
                    nrows = 5
                    L = 1000 + 250 * (nrows - 1)
                    t = np.arange(L) / 125.0
                    sig = np.stack([
                        np.sin(2 * np.pi * (1.2 + 0.1 * gi) * t),
                        np.sin(2 * np.pi * (1.2 + 0.1 * gi) * t + 0.1),
                        np.sin(2 * np.pi * 0.7 * t),
                        np.sin(2 * np.pi * 0.8 * t),
                        np.sin(2 * np.pi * 0.9 * t),
                    ]) + 0.01 * rng.normal(size=(5, L))
                    for r in range(nrows):
                        row = sig[:, r * 250:r * 250 + 1000]
                        parts = [",".join(f"{v:.5f}" for v in row[ch]) for ch in range(5)]
                        lines.append(":".join(parts) + f":{70 + gi + r:.1f}")
                with open(os.path.join(raw_ieee, f"IEEEPPG_{split}.ts"), "w") as fh:
                    fh.write("\n".join(lines) + "\n")
            out_ieee = os.path.join(tmp, "ieee_out")
            ieee.build_ieee(raw_dir=raw_ieee, out_root=out_ieee,
                            factors=[], workers=1)
            fi = np.load(os.path.join(out_ieee, "freq/full/train/train_g00.npz"))
            ai = np.load(os.path.join(out_ieee, "aux/orig/train/train_g00.npz"))
            self.assertEqual(fi["fd"].shape[1:], (80, 4))
            self.assertEqual(ai["wave"].shape[0], 400)
            self.assertTrue(os.path.exists(os.path.join(out_ieee, "folds_test_loso.json")))

            # ---- PPG-DaLiA hybrid builder from chunks ----
            src = os.path.join(tmp, "ppgdalia_chunks")
            os.makedirs(src, exist_ok=True)
            dur_s = 70
            n25 = dur_s * 25
            rng = np.random.default_rng(1)
            np.savez(os.path.join(src, "S1_c00.npz"),
                     ppg_rls=rng.normal(size=(n25, 3)).astype(np.float32),
                     ppg_fuse=rng.normal(size=(n25, 3)).astype(np.float32),
                     ppg_lms=rng.normal(size=(n25, 3)).astype(np.float32),
                     acc=rng.normal(size=(n25, 3)).astype(np.float32),
                     hr=(70 + 5 * np.sin(np.arange(dur_s) / 5.0)).astype(np.float32))
            sig = ppgdalia.load_subject(src, "S1")
            raw80, rawppg, acc_std, T1 = ppgdalia.raw_spectra_and_motion(sig)
            stats = {"fd_mean": raw80.mean(0).astype(np.float32),
                     "fd_std": raw80.std(0).astype(np.float32) + 1e-6,
                     "mo_mean": float(acc_std.mean()), "mo_std": float(acc_std.std() + 1e-6)}
            out_public = os.path.join(tmp, "public_out")
            ppgdalia.build_one("S1", [], stats, src, out_public)
            fp = np.load(os.path.join(out_public, "freq/full/S1.npz"))
            ap = np.load(os.path.join(out_public, "aux/orig/S1.npz"))
            self.assertEqual(fp["fd"].shape[1:], (80, 4))
            self.assertEqual(ap["quality"].shape[1], 6)
            self.assertTrue(np.isfinite(fp["fd"]).all())


if __name__ == "__main__":
    unittest.main()
