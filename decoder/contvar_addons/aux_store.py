"""Profile-invariant, key-indexed Auxiliary Feature Store for aa_chemistry (12 features).

Guarantees:
  1. Profile invariance: A feature's raw value on row i NEVER changes when individual
     features are toggled on or off.
  2. Keyed lookup: Every row is matched by canonical "protein_id|mutations|matched_go_id"
     (with explicit variant fallback "protein_id|mutations" and deterministic offline
     aa_chemistry computation tracked in coverage stats).
  3. Coverage audit: Every split extraction records exact row-hit, fallback-hit, missing-key,
     and per-group nonzero percentages.
  4. Train-only fitting: Z-score (mean, std) is fit strictly on train, serialized in
     state_dict(), and reloaded verbatim for val/test/verify_run.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from .config import AUX_FEATURE_CATALOG, FEATURE_TO_GROUP, AddonConfig, sha256_file

# --- Exact Biophysical Tables (Grantham 1974, BLOSUM62, Kyte-Doolittle, Charge, Zamyatnin Volume) ---
_GRANTHAM_C = {
    "A": 0.00, "R": 0.65, "N": 1.33, "D": 1.38, "C": 2.75, "Q": 0.89, "E": 0.92,
    "G": 0.74, "H": 0.58, "I": 0.00, "L": 0.00, "K": 0.33, "M": 0.00, "F": 0.00,
    "P": 0.39, "S": 1.42, "T": 0.71, "W": 0.13, "Y": 0.20, "V": 0.00,
}
_GRANTHAM_P = {
    "A": 8.1, "R": 10.5, "N": 11.6, "D": 13.0, "C": 5.5, "Q": 10.5, "E": 12.3,
    "G": 9.0, "H": 10.4, "I": 5.2, "L": 4.9, "K": 11.3, "M": 5.7, "F": 5.2,
    "P": 8.0, "S": 9.2, "T": 8.6, "W": 5.4, "Y": 6.2, "V": 5.9,
}
_GRANTHAM_V = {
    "A": 31, "R": 124, "N": 56, "D": 54, "C": 55, "Q": 85, "E": 83,
    "G": 3, "H": 96, "I": 111, "L": 111, "K": 119, "M": 105, "F": 132,
    "P": 32.5, "S": 32, "T": 61, "W": 170, "Y": 136, "V": 84,
}
_VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "Q": 143.8, "E": 138.4,
    "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9,
    "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}
_KYTE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
_CHARGE = {"R": 1.0, "K": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}
_AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
_AA_TO_IDX = {a: i for i, a in enumerate(_AA_ORDER)}
_BLOSUM62 = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
]
# Exact mean self-substitution (diagonal) BLOSUM62 score divided by 10: 116 / 20 / 10 = 0.58
BLOSUM62_SELF_MEAN: float = float(np.mean([_BLOSUM62[i][i] for i in range(len(_AA_ORDER))]) / 10.0)
_MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")
_AA_CHEM_NAMES: tuple[str, ...] = AUX_FEATURE_CATALOG["aa_chemistry"]


def _grantham(a: str, b: str) -> float:
    if a not in _GRANTHAM_C or b not in _GRANTHAM_C:
        return 80.0
    dc = _GRANTHAM_C[a] - _GRANTHAM_C[b]
    dp = _GRANTHAM_P[a] - _GRANTHAM_P[b]
    dv = _GRANTHAM_V[a] - _GRANTHAM_V[b]
    return 50.723 * math.sqrt(1.833 * dc * dc + 0.1018 * dp * dp + 0.000399 * dv * dv)


def _blosum(a: str, b: str) -> float:
    if a in _AA_TO_IDX and b in _AA_TO_IDX:
        return float(_BLOSUM62[_AA_TO_IDX[a]][_AA_TO_IDX[b]])
    return 0.0


def compute_aa_chemistry_12(mutations_str: str) -> np.ndarray:
    """Compute the 12 pure amino-acid chemistry features deterministically from mutation string.

    Produces values bit-identical to the aa_chemistry columns of contvar_addons_aux_keyed.npz
    (zero dependency on protein sequence length, assay type, or external models).
    """
    subs = [s.strip() for s in str(mutations_str).split(";") if s.strip()]
    g_l, b_l, dc_l, dh_l, dv_l, dp_l = [], [], [], [], [], []
    pro_gly = arom = cys = 0.0
    for s in subs:
        m = _MUT_RE.match(s)
        if not m:
            continue
        wt, _, mut = m.group(1), m.group(2), m.group(3)
        g_l.append(_grantham(wt, mut) / 215.0)
        b_l.append(_blosum(wt, mut) / 10.0)
        dc_l.append(_CHARGE.get(mut, 0.0) - _CHARGE.get(wt, 0.0))
        dh_l.append((_KYTE.get(mut, 0.0) - _KYTE.get(wt, 0.0)) / 9.0)
        dv_l.append((_VOLUME.get(mut, 130.0) - _VOLUME.get(wt, 130.0)) / 170.0)
        dp_l.append((_GRANTHAM_P.get(mut, 8.0) - _GRANTHAM_P.get(wt, 8.0)) / 8.0)
        if wt in ("P", "G") or mut in ("P", "G"):
            pro_gly = 1.0
        if (wt in ("F", "W", "Y")) != (mut in ("F", "W", "Y")):
            arom = 1.0
        if wt == "C" or mut == "C":
            cys = 1.0

    if not g_l:
        return np.zeros((12,), dtype=np.float32)

    return np.array([
        float(np.mean(g_l)),
        float(np.mean(b_l)),
        float(np.mean(dc_l)), float(np.mean(np.abs(dc_l))),
        float(np.mean(dh_l)), float(np.mean(np.abs(dh_l))),
        float(np.mean(dv_l)), float(np.mean(np.abs(dv_l))),
        float(np.mean(dp_l)),
        pro_gly, arom, cys,
    ], dtype=np.float32)


class AuxFeatureStore:
    """Profile-invariant keyed auxiliary feature store with train-only preprocessing & coverage audit."""

    def __init__(self, config: AddonConfig) -> None:
        self.config = config
        self.active_features: list[str] = config.active_aux_features()
        self.active_groups: list[str] = config.active_aux_groups()
        self.dim: int = len(self.active_features)
        self.offline_chemistry_only: bool = bool(
            config.assets["allow_offline_chemistry"]
            and self.active_groups == ["aa_chemistry"]
        )
        self.needs_keyed_asset: bool = self.dim > 0 and not self.offline_chemistry_only

        self._asset_path: Path | None = None
        self._asset_sha256: str | None = None
        self._chem_col_idx: list[int] = []
        self._row_idx: dict[str, int] = {}
        self._row_mat: np.ndarray | None = None
        self._var_idx: dict[str, int] = {}
        self._var_mat: np.ndarray | None = None

        # Train-only fitted state (zero val/test leakage)
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self.last_coverage_report: dict[str, Any] | None = None

        if self.needs_keyed_asset:
            self._load_keyed_asset(config.resolve_asset_path("aux_keyed_path"))

    def _load_keyed_asset(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required auxiliary feature asset not found: {path}\n"
                f"Active groups requiring this asset: {self.active_groups}\n"
                f"Fix: pull decoder/contvar_addons/assets/ from Git, or run "
                f"'python decoder/contvar_addons/build_assets.py', or set "
                f"assets.allow_offline_chemistry: on (aa_chemistry only, zero external files)."
            )
        self._asset_path = path.resolve()
        self._asset_sha256 = sha256_file(self._asset_path)
        z = np.load(self._asset_path, allow_pickle=False)
        asset_names = [str(x) for x in z["feature_names"]]
        name_to_idx = {name: i for i, name in enumerate(asset_names)}
        missing_cols = [f for f in _AA_CHEM_NAMES if f not in name_to_idx]
        if missing_cols:
            raise ValueError(f"Aux asset {path} is missing aa_chemistry columns: {missing_cols}")
        self._chem_col_idx = [name_to_idx[f] for f in _AA_CHEM_NAMES]
        self._row_mat = z["row_features"][:, self._chem_col_idx].astype(np.float32)
        self._row_idx = {str(k): i for i, k in enumerate(z["row_keys"])}
        self._var_mat = z["var_features"][:, self._chem_col_idx].astype(np.float32)
        self._var_idx = {str(k): i for i, k in enumerate(z["var_keys"])}

    def _extract_aachem12_and_coverage(self, frame: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
        """Extract all 12 aa_chemistry features from ONE canonical source + compute coverage audit."""
        n = len(frame)
        mut_col = "mutations" if "mutations" in frame.columns else "snp"
        pids = frame["protein_id"].astype(str).tolist()
        muts = frame[mut_col].astype(str).tolist()
        gos = frame["matched_go_id"].astype(str).tolist()

        if self.offline_chemistry_only:
            out = np.zeros((n, 12), dtype=np.float32)
            for i, m_str in enumerate(muts):
                out[i] = compute_aa_chemistry_12(m_str)
            cov = {
                "total_rows": int(n),
                "source": "offline_aa_chemistry",
                "exact_row_key_hits": int(n),
                "variant_fallback_hits": 0,
                "missing_keys": 0,
                "row_coverage_pct": 100.0 if n else 0.0,
                "missing_key_examples": [],
            }
            return out, cov

        assert self._row_mat is not None and self._var_mat is not None
        out = np.zeros((n, 12), dtype=np.float32)
        exact_hits = 0
        var_hits = 0
        missing_examples: list[str] = []
        missing_count = 0
        for i, (pid, m_str, go_id) in enumerate(zip(pids, muts, gos)):
            k_row = f"{pid.strip()}|{m_str.strip()}|{go_id.strip()}"
            ri = self._row_idx.get(k_row)
            if ri is not None:
                out[i] = self._row_mat[ri]
                exact_hits += 1
                continue
            k_var = f"{pid.strip()}|{m_str.strip()}"
            vi = self._var_idx.get(k_var)
            if vi is not None:
                out[i] = self._var_mat[vi]
                var_hits += 1
            else:
                out[i] = compute_aa_chemistry_12(m_str)
                missing_count += 1
                if len(missing_examples) < 5:
                    missing_examples.append(k_row)

        cov = {
            "total_rows": int(n),
            "source": str(self._asset_path.name) if self._asset_path else "keyed_asset",
            "asset_sha256": self._asset_sha256,
            "exact_row_key_hits": int(exact_hits),
            "variant_fallback_hits": int(var_hits),
            "missing_keys": int(missing_count),
            "row_coverage_pct": round(100.0 * exact_hits / n, 4) if n else 0.0,
            "variant_or_row_coverage_pct": round(100.0 * (exact_hits + var_hits) / n, 4) if n else 0.0,
            "missing_key_examples": missing_examples,
        }
        return out, cov

    def _select_active(self, chem12: np.ndarray) -> np.ndarray:
        if self.dim == 0:
            return np.zeros((chem12.shape[0], 0), dtype=np.float32)
        name_map = {name: i for i, name in enumerate(_AA_CHEM_NAMES)}
        cols = [chem12[:, name_map[feat]] for feat in self.active_features]
        return np.stack(cols, axis=1).astype(np.float32)

    def _attach_group_nonzero(self, cov: dict[str, Any], raw: np.ndarray) -> dict[str, Any]:
        per_group: dict[str, float] = {}
        n = len(raw)
        for grp in self.active_groups:
            col_idxs = [i for i, f in enumerate(self.active_features) if FEATURE_TO_GROUP[f] == grp]
            if col_idxs and n > 0:
                nz = float(np.mean(np.any(raw[:, col_idxs] != 0.0, axis=1)) * 100.0)
                per_group[grp] = round(nz, 2)
        cov["active_dim"] = self.dim
        cov["active_groups"] = list(self.active_groups)
        cov["per_group_nonzero_pct"] = per_group
        return cov

    def extract_raw(self, frame: pd.DataFrame) -> np.ndarray:
        """Extract raw (unstandardized) [N, aux_dim] matrix for profile-invariance & coverage checks."""
        if self.dim == 0:
            self.last_coverage_report = {"total_rows": len(frame), "active_dim": 0}
            return np.zeros((len(frame), 0), dtype=np.float32)
        chem12, cov = self._extract_aachem12_and_coverage(frame)
        raw = self._select_active(chem12)
        self.last_coverage_report = self._attach_group_nonzero(cov, raw)
        return raw

    def fit_transform_train(self, train_frame: pd.DataFrame) -> np.ndarray:
        """Fit train-only z-score stats, then return standardized [N, aux_dim] float32."""
        if self.dim == 0:
            self.last_coverage_report = {"total_rows": len(train_frame), "active_dim": 0}
            return np.zeros((len(train_frame), 0), dtype=np.float32)
        raw = self.extract_raw(train_frame)
        self._mean = raw.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = raw.std(axis=0, dtype=np.float64).astype(np.float32)
        self._std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return np.clip((raw - self._mean) / self._std, -8.0, 8.0).astype(np.float32)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Transform val/test DataFrame using persisted train-only stats (zero leakage)."""
        if self.dim == 0:
            self.last_coverage_report = {"total_rows": len(frame), "active_dim": 0}
            return np.zeros((len(frame), 0), dtype=np.float32)
        if self._mean is None or self._std is None:
            raise RuntimeError(
                "AuxFeatureStore requires fit_transform_train() or load_state_dict() before transform()."
            )
        raw = self.extract_raw(frame)
        return np.clip((raw - self._mean) / self._std, -8.0, 8.0).astype(np.float32)

    @property
    def mean(self) -> np.ndarray | None:
        return self._mean

    @property
    def std(self) -> np.ndarray | None:
        return self._std

    def state_dict(self) -> dict[str, Any]:
        return {
            "active_features": list(self.active_features),
            "asset_sha256": self._asset_sha256,
            "mean": None if self._mean is None else self._mean.tolist(),
            "std": None if self._std is None else self._std.tolist(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if list(state["active_features"]) != self.active_features:
            raise ValueError("AuxFeatureStore checkpoint feature list disagrees with current config")
        saved_sha = state.get("asset_sha256")
        if saved_sha is not None and self._asset_sha256 is not None and saved_sha != self._asset_sha256:
            raise ValueError(
                f"Aux asset content changed since training (saved={saved_sha[:12]}, current={self._asset_sha256[:12]})"
            )
        self._mean = None if state["mean"] is None else np.asarray(state["mean"], dtype=np.float32)
        self._std = None if state["std"] is None else np.asarray(state["std"], dtype=np.float32)
