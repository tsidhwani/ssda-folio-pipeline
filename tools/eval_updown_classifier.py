"""Evaluate the trained binary orientation classifier on a genuinely held-out
set of folio crops -- images that never touched training at any stage
(not in train, not in val, not even in the pool training was drawn from).

Uses the exact same strict-clean filter (folio.training is not a pipeline
dependency, so this re-imports the one function from the dataset builder
rather than duplicating it) and the exact same upright/upside_down pairing
methodology as tools/build_orientation_dataset.py, so the resulting number
is directly comparable to the training run's reported val_acc -- the only
thing that changes is the source corpus.

Usage:
  python tools/eval_updown_classifier.py qa_samples/holdout_run \\
      --weights weights/updown_classifier.pt
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

_SPEC = importlib.util.spec_from_file_location(
    "build_orientation_dataset",
    Path(__file__).resolve().parent / "build_orientation_dataset.py")
build_ds = importlib.util.module_from_spec(_SPEC)
sys.modules["build_orientation_dataset"] = build_ds
_SPEC.loader.exec_module(build_ds)


def _prep(img, size: int) -> torch.Tensor:
    """Mirrors folio.training.updown._loaders' val_tf exactly: resize,
    ToTensor (HWC uint8 BGR [0,255] -> CHW float [0,1]), no normalization
    beyond that, no augmentation. BGR vs RGB doesn't matter here -- training
    used the same cv2-written-then-PIL-read pipeline, so both train and
    this eval go through identical channel order."""
    im = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path, help="a folio.cli output dir (sidecars/ + folios/)")
    ap.add_argument("--weights", type=Path, default=Path("weights/updown_classifier.pt"))
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--min-orient-conf", type=float, default=0.90)
    args = ap.parse_args()

    candidates = list(build_ds.strict_clean_folios(args.run_dir, args.min_orient_conf))
    print(f"strict-clean holdout folios: {len(candidates)}")
    if not candidates:
        raise SystemExit("no clean candidates -- nothing to evaluate")

    model = torch.jit.load(str(args.weights), map_location="cpu").eval()

    results = {"upright": [], "upside_down": []}
    failures = []
    with torch.no_grad():
        for name, path in candidates:
            img = cv2.imread(str(path))
            if img is None:
                continue
            up = _prep(img, args.size)
            down = _prep(cv2.rotate(img, cv2.ROTATE_180), args.size)
            batch = torch.stack([up, down])
            logits = model(batch)
            pred_up_is_upside_down = bool(logits[0] > 0)       # upright image
            pred_down_is_upside_down = bool(logits[1] > 0)     # rotated image
            correct_up = not pred_up_is_upside_down
            correct_down = pred_down_is_upside_down
            results["upright"].append(correct_up)
            results["upside_down"].append(correct_down)
            if not correct_up:
                failures.append((name, "upright", float(logits[0])))
            if not correct_down:
                failures.append((name, "upside_down", float(logits[1])))

    n_up, n_down = len(results["upright"]), len(results["upside_down"])
    acc_up = sum(results["upright"]) / n_up
    acc_down = sum(results["upside_down"]) / n_down
    total = n_up + n_down
    overall = (sum(results["upright"]) + sum(results["upside_down"])) / total

    print(f"\nHOLDOUT accuracy (never seen in training, disjoint at the volume level):")
    print(f"  upright      : {acc_up:.4f}  ({sum(results['upright'])}/{n_up})")
    print(f"  upside_down  : {acc_down:.4f}  ({sum(results['upside_down'])}/{n_down})")
    print(f"  overall      : {overall:.4f}  ({sum(results['upright'])+sum(results['upside_down'])}/{total})")
    if failures:
        print(f"\n{len(failures)} failures (name, true_label, logit -- logit>0 means model said upside_down):")
        for name, label, logit in failures[:30]:
            print(f"  {name:30s} true={label:12s} logit={logit:+.3f}")
        if len(failures) > 30:
            print(f"  ... and {len(failures) - 30} more")


if __name__ == "__main__":
    main()
