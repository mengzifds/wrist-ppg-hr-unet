#!/usr/bin/env python3
"""Build public-dataset 80-bin 2 s hybrid features.

Examples:
  python prepare_data.py ppgdalia --zip data/public_ppg_dalia/ppg_dalia.zip
  python prepare_data.py bami --raw-root data/public_other_download/BAMI
  python prepare_data.py wesad --raw-root data/public_other_download/wesad_extract/WESAD
  python prepare_data.py ieee --raw-dir data/ieeeppg
"""
import argparse

from wrist_ppg_hr.datasets import bami, ieee, ppgdalia, wesad


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="dataset", required=True)

    p = sub.add_parser("ppgdalia", help="Preprocess raw PPG-DaLiA and build hybrid features")
    p.add_argument("--zip", default="data/public_ppg_dalia/ppg_dalia.zip")
    p.add_argument("--npz-dir", default="data/public_ppg_dalia/npz_shift_orig")
    p.add_argument("--out-root", default="data/public_ppg_dalia/hybrid_80bin_2s")
    p.add_argument("--subjects", nargs="*", default=[])
    p.add_argument("--chunk-sec", type=int, default=300)
    p.add_argument("--notch", action="store_true")
    p.add_argument("--acc-shift", type=float, default=1.1875)
    p.add_argument("--skip-preprocess", action="store_true")
    p.add_argument("--factors", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stats-only", action="store_true")
    p.set_defaults(func=ppgdalia.main)

    p = sub.add_parser("bami", help="Build BAMI-1/BAMI-2 hybrid features")
    p.add_argument("--raw-root", default=bami.DEFAULT_RAW_ROOT)
    p.add_argument("--out-root", default=bami.DEFAULT_OUT_ROOT)
    p.add_argument("--datasets", default="1,2")
    p.add_argument("--factors", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=bami.main)

    p = sub.add_parser("wesad", help="Build WESAD hybrid features")
    p.add_argument("--raw-root", default=wesad.DEFAULT_RAW_ROOT)
    p.add_argument("--out-root", default=wesad.DEFAULT_OUT_ROOT)
    p.add_argument("--subjects", nargs="*", default=[])
    p.add_argument("--factors", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=wesad.main)

    p = sub.add_parser("ieee", help="Build IEEE SPC 2015 hybrid features")
    p.add_argument("--raw-dir", default=ieee.DEFAULT_RAW_DIR)
    p.add_argument("--out-root", default=ieee.DEFAULT_OUT_ROOT)
    p.add_argument("--factors", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=ieee.main)

    args = parser.parse_args(argv)
    # Subcommand modules expose ``main(argv=None)``; forward the parsed flags.
    func = args.func
    delattr(args, "func")
    delattr(args, "dataset")
    _run_module(func, args)


def _run_module(func, args):
    """Invoke a dataset module main by reconstructing its argv from args."""
    argv = []
    for key, value in vars(args).items():
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                argv.append("--" + key.replace("_", "-"))
            continue
        if isinstance(value, list):
            if value:
                argv.append("--" + key.replace("_", "-"))
                argv.extend(str(x) for x in value)
            continue
        argv.append("--" + key.replace("_", "-"))
        argv.append(str(value))
    func(argv)


if __name__ == "__main__":
    main()
