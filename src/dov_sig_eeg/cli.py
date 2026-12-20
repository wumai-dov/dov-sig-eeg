"""Command line interface: ``dov-sig-eeg``.

Examples
--------
Run on the real exam file::

    dov-sig-eeg --data exam_data_A.h5 --out-dir outputs --epochs 2

Demo on bundled synthetic data (no download needed)::

    dov-sig-eeg --synthetic --epochs 1
"""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dov-sig-eeg",
        description="Multimodal EEG+ECG epilepsy analysis: denoise, biomarkers, "
                    "leakage-free split, PyTorch seizure detection models.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="Path to an exam-style HDF5 dataset (X_eeg/X_ecg/y/patient_id).")
    source.add_argument("--synthetic", action="store_true", help="Run on a bundled synthetic demo dataset.")
    parser.add_argument("--out-dir", default="dov_sig_eeg_outputs", help="Directory for figures and metrics.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-splits", type=int, default=4, help="Stratified group folds (first fold = test).")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--target-ch", default="T3", help="EEG channel highlighted in figures/biomarkers.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-figures", action="store_true", help="Skip PNG rendering.")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output.")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    from .pipeline import run_pipeline

    result = run_pipeline(
        data_path=args.data,
        synthetic=args.synthetic,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_splits=args.n_splits,
        device=args.device,
        target_ch=args.target_ch,
        seed=args.seed,
        make_figures=not args.no_figures,
        verbose=not args.quiet,
    )
    if not args.quiet:
        print(f"\nDone. Outputs in: {result['out_dir']}")
        for path in result["figures"]:
            print(f"  - {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
