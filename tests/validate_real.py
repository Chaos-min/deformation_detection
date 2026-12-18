"""真实数据验证（手动运行，不进 pytest）:

python tests/validate_real.py
python tests/validate_real.py --full   # 跑完整流水线（耗时长）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
BASE = DATA / "20251121.las"
TARGET = DATA / "20260911.las"
ROI = DATA / "mountain_roi.json"


def check_denoise_safety(region, buffer=20.0):
    """目标期自带地面点被删除比例应 < 1%。"""
    from deform.denoise import denoise
    from deform.pipeline import _read_roi

    xyz, cls = _read_roi(TARGET, region, buffer, classification=True)
    xyz = xyz[cls == 2] if len(xyz) else xyz
    if len(xyz) == 0:
        print("[denoise] SKIP: target has no class-2 points in buffer")
        return
    if len(xyz) > 300_000:
        xyz = xyz[np.random.default_rng(0).choice(len(xyz), 300_000, replace=False)]
    local = xyz - region["origin"]
    keep = denoise(local)
    removed = 1.0 - keep.mean()
    ok = removed < 0.01
    print(f"[denoise] removed {removed:.3%} of class-2 points -> {'PASS' if ok else 'FAIL'} (<1%)")


def check_iptd_agreement(region, buffer=20.0):
    """与目标期自带地面分类的一致率。"""
    from deform.denoise import denoise
    from deform.iptd import iptd
    from deform.pipeline import _read_roi

    xyz, cls = _read_roi(TARGET, region, buffer, classification=True)
    if len(xyz) == 0:
        print("[iptd] SKIP: no points in RoI+buffer")
        return
    if len(xyz) > 400_000:
        idx = np.random.default_rng(1).choice(len(xyz), 400_000, replace=False)
        xyz, cls = xyz[idx], cls[idx]
    local = xyz - region["origin"]
    keep = denoise(local)
    local, cls = local[keep], cls[keep]
    pred = iptd(local)
    # 只在有明确分类的点上比：class 2 = ground, class 1 = unassigned/non-ground in this file
    labeled = (cls == 1) | (cls == 2)
    if labeled.sum() < 1000:
        print("[iptd] SKIP: not enough labeled points")
        return
    truth = cls[labeled] == 2
    agree = (pred[labeled] == truth).mean()
    ok = agree >= 0.90
    print(f"[iptd] agreement with class-2/1 labels: {agree:.1%} -> {'PASS' if ok else 'FAIL'} (>=90%)")


def run_full(out_dir):
    from deform.pipeline import run

    results = run(str(BASE), str(TARGET), str(ROI), str(out_dir), buffer=50.0)
    r = results[0]
    print(json.dumps({k: r[k] for k in ("target_id", "coverage", "counts", "lod_median",
                                         "registration_error", "vmax", "registration", "warnings", "timings")},
                     indent=2, ensure_ascii=False))
    # 定性：样例 RoI 内应有米级正形变（填方）
    mp = r.get("max_positive")
    if mp and mp["value"] > 1.0:
        print(f"[full] qualitative uplift ok: max_positive={mp['value']:.2f} m")
    else:
        print(f"[full] qualitative uplift weak/missing: {mp}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "output" / "validate"))
    args = ap.parse_args()
    from deform.pipeline import _prepare_roi, load_rois

    region = _prepare_roi(load_rois(ROI)[0])
    check_denoise_safety(region)
    check_iptd_agreement(region)
    if args.full:
        run_full(args.out)
    else:
        print("skip full pipeline (pass --full to run)")


if __name__ == "__main__":
    main()
