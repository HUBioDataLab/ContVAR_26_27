#!/usr/bin/env python3
"""
Slice an extracted _window.h5 file from its saved radius (e.g. k=16 -> W=33)
down to a smaller target radius (default k=3 -> W=7 residues [p-3..p+3], center=3).

Preserves:
  - All primary window datasets: [33, 1280] -> [7, 1280]
  - All mask/{key} datasets    : [33]       -> [7]
  - All per_site/{key} tensors : [m, 33, 1280] -> [m, 7, 1280]
  - All per_site_mask/{key}    : [m, 33]       -> [m, 7]
  - All H5 provenance attributes (updating window_radius_k=3, window_len=7, center_index=3)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import h5py


def trim_window_file(src_path: Path, dst_path: Path, target_k: int = 3):
    target_w = 2 * target_k + 1
    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
        saved_k = int(src.attrs.get("window_radius_k", 16))
        center = int(src.attrs.get("center_index", saved_k))
        if target_k > saved_k:
            raise ValueError(f"target_k={target_k} cannot exceed saved_k={saved_k}")

        sl = slice(center - target_k, center + target_k + 1)

        for k_attr, v_attr in src.attrs.items():
            dst.attrs[k_attr] = v_attr
        dst.attrs["window_radius_k"] = target_k
        dst.attrs["window_len"] = target_w
        dst.attrs["center_index"] = target_k
        dst.attrs["trimmed_from_k"] = saved_k

        special_groups = {"mask", "per_site", "per_site_mask"}

        # 1. Primary window keys: [W_old, D] -> [W_new, D]
        primary_keys = [k for k in src.keys() if k not in special_groups]
        print(f"[TRIM] {src_path.name} -> {dst_path.name}: {len(primary_keys):,} primary keys (k={saved_k}->k={target_k}, W={target_w})")
        for idx, key in enumerate(primary_keys, 1):
            dst.create_dataset(key, data=src[key][sl])
            if idx % 25000 == 0:
                print(f"  primary: {idx:,}/{len(primary_keys):,}")

        # 2. mask/{key}: [W_old] -> [W_new]
        if "mask" in src:
            src_m = src["mask"]
            dst_m = dst.create_group("mask")
            for key in src_m.keys():
                dst_m.create_dataset(key, data=src_m[key][sl])

        # 3. per_site/{key}: [m, W_old, D] -> [m, W_new, D]
        if "per_site" in src:
            src_ps = src["per_site"]
            dst_ps = dst.create_group("per_site")
            print(f"  per_site: {len(src_ps):,} combinatorial multi-site tensors")
            for key in src_ps.keys():
                dst_ps.create_dataset(key, data=src_ps[key][:, sl, :])

        # 4. per_site_mask/{key}: [m, W_old] -> [m, W_new]
        if "per_site_mask" in src:
            src_psm = src["per_site_mask"]
            dst_psm = dst.create_group("per_site_mask")
            for key in src_psm.keys():
                dst_psm.create_dataset(key, data=src_psm[key][:, sl])

    src_gb = src_path.stat().st_size / (1024 ** 3)
    dst_gb = dst_path.stat().st_size / (1024 ** 3)
    print(f"[DONE] {dst_path} | Size reduced: {src_gb:.2f} GB -> {dst_gb:.2f} GB (shape=[{target_w}, 1280], center={target_k})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="Source _window.h5 file (e.g. k=16, W=33)")
    p.add_argument("--output", required=True, help="Destination _window.h5 file (e.g. k=3, W=7)")
    p.add_argument("--target_k", type=int, default=3, help="Target half-window radius k (default: 3 -> 7 residues)")
    p.add_argument("--replace", action="store_true", help="Replace input file with trimmed output after completion")
    args = p.parse_args()

    src_path = Path(args.input).resolve()
    dst_path = Path(args.output).resolve()
    trim_window_file(src_path, dst_path, target_k=args.target_k)
    if args.replace and src_path != dst_path:
        dst_path.replace(src_path)
        print(f"[REPLACED] {src_path} is now trimmed to k={args.target_k} (W={2 * args.target_k + 1})")


if __name__ == "__main__":
    main()
