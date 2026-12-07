"""Key-indexed Auxiliary Feature Store with dynamic group/per-feature on/off selection.

Zero row-alignment fragility: features are looked up by (protein_id, mutations, matched_go_id),
with automatic fallback to variant-level (protein_id, mutations) for the 27 GO-independent features
and on-the-fly sequence biophysical computation (15 features) for completely unseen variants.

Zero data leakage:
  - The 4 DETANGO stability-conservation deconvolution features are ALWAYS fit via Ridge
    regression strictly on the active run's train split.
  - Feature standardization (mean/std z-score) is ALWAYS fit strictly on the train split.
"""
from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures

from .config import ALL_AUX_FEATURES, AUX_FEATURE_CATALOG, AddonConfig

# --- Exact Biophysical Tables (Grantham 1974, BLOSUM62, Kyte-Doolittle, Charge, Volume) ---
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
_MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def _grantham(a: str, b: str) -> float:
    if a not in _GRANTHAM_C or b not in _GRANTHAM_C:
        return 0.0
    dc = _GRANTHAM_C[a] - _GRANTHAM_C[b]
    dp = _GRANTHAM_P[a] - _GRANTHAM_P[b]
    dv = _GRANTHAM_V[a] - _GRANTHAM_V[b]
    return math.sqrt(1.833 * dc * dc + 0.1018 * dp * dp + 0.000399 * dv * dv)


def _blosum(a: str, b: str) -> float:
    if a in _AA_TO_IDX and b in _AA_TO_IDX:
        return float(_BLOSUM62[_AA_TO_IDX[a]][_AA_TO_IDX[b]])
    return 0.0


def compute_biophysical_row(mutations_str: str, is_alanine_flag: float | None = None) -> np.ndarray:
    """Compute the 15 sequence-biophysical features directly from a mutation string (zero external files)."""
    subs = [s.strip() for s in str(mutations_str).split(";") if s.strip()]
    g_l, b_l, dc_l, dh_l, dv_l, dp_l = [], [], [], [], [], []
    pro_gly = arom = cys = 0.0
    pos_l: list[int] = []
    all_to_ala = True
    for s in subs:
        m = _MUT_RE.match(s)
        if not m:
            all_to_ala = False
            continue
        wt, pos_s, mut = m.group(1), m.group(2), m.group(3)
        pos_l.append(int(pos_s))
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
        if mut != "A":
            all_to_ala = False

    if not g_l:
        return np.zeros((15,), dtype=np.float32)

    dc = float(np.mean(dc_l))
    dh = float(np.mean(dh_l))
    dv = float(np.mean(dv_l))
    rel_pos = min(1.0, float(np.mean(pos_l)) / 1022.0) if pos_l else 0.5
    is_ala = float(is_alanine_flag) if is_alanine_flag is not None else (1.0 if all_to_ala else 0.0)
    return np.array([
        float(np.mean(g_l)),
        float(np.mean(b_l)),
        dc, float(np.mean(np.abs(dc_l))),
        dh, float(np.mean(np.abs(dh_l))),
        dv, float(np.mean(np.abs(dv_l))),
        float(np.mean(dp_l)),
        pro_gly, arom, cys,
        rel_pos,
        is_ala,
        math.log1p(len(subs)),
    ], dtype=np.float32)


class AuxFeatureStore:
    """Loads, filters, fits train-only DETANGO & z-score normalization for any DataFrame split."""

    def __init__(self, config: AddonConfig) -> None:
        self.config = config
        self.active_features: list[str] = config.active_aux_features()
        self.active_groups: list[str] = config.active_aux_groups()
        self.dim: int = len(self.active_features)
        self.needs_keyed_asset: bool = any(
            g != "biophysical" for g in self.active_groups
        )
        self.needs_detango: bool = "detango" in self.active_groups

        self._asset_names: list[str] = []
        self._name_to_idx: dict[str, int] = {}
        self._row_idx: dict[str, int] = {}
        self._row_mat: np.ndarray | None = None
        self._var_idx: dict[str, int] = {}
        self._var_mat: np.ndarray | None = None

        # Train-only fitted state (zero val/test leakage)
        self._detango_poly: PolynomialFeatures | None = None
        self._detango_reg: Ridge | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

        if self.needs_keyed_asset:
            self._load_keyed_asset(Path(config.assets["aux_keyed_path"]))

    def _load_keyed_asset(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required auxiliary feature asset not found: {path}\n"
                f"Active groups requiring this asset: {[g for g in self.active_groups if g != 'biophysical']}\n"
                f"Fix: pull decoder/contvar_addons/assets/ from Git, or run "
                f"'python decoder/contvar_addons/build_assets.py', or switch to "
                f"'--addons-config fast_offline_biophys' (zero external files)."
            )
        z = np.load(path, allow_pickle=False)
        self._asset_names = [str(x) for x in z["feature_names"]]
        self._name_to_idx = {name: i for i, name in enumerate(self._asset_names)}
        self._row_mat = z["row_features"].astype(np.float32)
        self._row_idx = {str(k): i for i, k in enumerate(z["row_keys"])}
        self._var_mat = z["var_features"].astype(np.float32)
        self._var_idx = {str(k): i for i, k in enumerate(z["var_keys"])}

    def _extract_full39(self, frame: pd.DataFrame) -> np.ndarray:
        """Extract all 39 split-invariant features for every row in `frame`."""
        n = len(frame)
        mut_col = "mutations" if "mutations" in frame.columns else "snp"
        pids = frame["protein_id"].astype(str).tolist()
        muts = frame[mut_col].astype(str).tolist()
        gos = frame["matched_go_id"].astype(str).tolist()

        if not self.needs_keyed_asset:
            # Pure offline mode: only biophysical 15 features are needed
            out = np.zeros((n, 39), dtype=np.float32)
            is_ala = (
                frame["is_alanine"].astype(str).str.lower().eq("true").to_numpy(dtype=np.float32)
                if "is_alanine" in frame.columns
                else None
            )
            for i, m_str in enumerate(muts):
                out[i, :15] = compute_biophysical_row(m_str, None if is_ala is None else float(is_ala[i]))
            return out

        assert self._row_mat is not None and self._var_mat is not None
        out = np.zeros((n, 39), dtype=np.float32)
        missing_rows = 0
        for i, (pid, m_str, go_id) in enumerate(zip(pids, muts, gos)):
            k_row = f"{pid}|{m_str.strip()}|{go_id.strip()}"
            ri = self._row_idx.get(k_row)
            if ri is not None:
                out[i] = self._row_mat[ri]
                continue
            k_var = f"{pid}|{m_str.strip()}"
            vi = self._var_idx.get(k_var)
            if vi is not None:
                out[i, :27] = self._var_mat[vi]
            else:
                out[i, :15] = compute_biophysical_row(m_str)
                missing_rows += 1
        if missing_rows > 0:
            # Non-fatal informational notice only for brand-new unseen rows
            pass
        return out

    def _fit_detango(self, full39_train: np.ndarray) -> None:
        """Fit stability -> ESM2_LLR Ridge model strictly on covered train rows."""
        idx = self._name_to_idx
        stab_cols = [
            idx["af_plddt"], idx["af_rsa_proxy_10A"], idx["af_cn_14A"],
            idx["mpnn_ddg_mean"], idx["mpnn_ddg_min"], idx["mpnn_entropy"], idx["cn_8A_core"],
        ]
        cov = (full39_train[:, idx["has_af_struct"]] > 0.5) & (full39_train[:, idx["mpnn_entropy"]] > 0.0)
        self._detango_poly = PolynomialFeatures(degree=2, include_bias=False)
        if int(cov.sum()) >= 20:
            x_tr = self._detango_poly.fit_transform(full39_train[cov][:, stab_cols])
            y_tr = full39_train[cov, idx["esm2_llr_mean"]]
            self._detango_reg = Ridge(alpha=10.0).fit(x_tr, y_tr)
        else:
            self._detango_reg = None

    def _transform_detango(self, full39: np.ndarray) -> np.ndarray:
        n = full39.shape[0]
        feat = np.zeros((n, 4), dtype=np.float32)
        if self._detango_reg is None or self._detango_poly is None:
            return feat
        idx = self._name_to_idx
        stab_cols = [
            idx["af_plddt"], idx["af_rsa_proxy_10A"], idx["af_cn_14A"],
            idx["mpnn_ddg_mean"], idx["mpnn_ddg_min"], idx["mpnn_entropy"], idx["cn_8A_core"],
        ]
        cov = (full39[:, idx["has_af_struct"]] > 0.5) & (full39[:, idx["mpnn_entropy"]] > 0.0)
        if cov.any():
            pred_llr = self._detango_reg.predict(self._detango_poly.transform(full39[cov][:, stab_cols]))
            llr = full39[cov, idx["esm2_llr_mean"]]
            ddg = full39[cov, idx["mpnn_ddg_mean"]]
            resid = (llr - pred_llr).astype(np.float32)
            feat[cov, 0] = resid
            feat[cov, 1] = np.abs(resid)
            feat[cov, 2] = np.maximum(0.0, -llr - 0.5) * np.exp(-np.maximum(0.0, -ddg) / 2.0)
            feat[cov, 3] = np.maximum(0.0, -llr - 0.5) * np.maximum(0.0, -ddg)
        return feat

    def _select_active(self, full39: np.ndarray, detango4: np.ndarray | None) -> np.ndarray:
        if self.dim == 0:
            return np.zeros((full39.shape[0], 0), dtype=np.float32)
        if self.needs_keyed_asset:
            name_map = dict(self._name_to_idx)
        else:
            name_map = {name: i for i, name in enumerate(AUX_FEATURE_CATALOG["biophysical"])}
        detango_names = AUX_FEATURE_CATALOG["detango"]
        cols = []
        for feat in self.active_features:
            if feat in detango_names:
                assert detango4 is not None
                cols.append(detango4[:, detango_names.index(feat)])
            else:
                cols.append(full39[:, name_map[feat]])
        return np.stack(cols, axis=1).astype(np.float32)

    def fit_transform_train(self, train_frame: pd.DataFrame) -> np.ndarray:
        """Fit train-only DETANGO & standardization stats, then return standardized [N, aux_dim] float32."""
        if self.dim == 0:
            return np.zeros((len(train_frame), 0), dtype=np.float32)
        full39 = self._extract_full39(train_frame)
        det4 = None
        if self.needs_detango:
            self._fit_detango(full39)
            det4 = self._transform_detango(full39)
        raw = self._select_active(full39, det4)
        self._mean = raw.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = raw.std(axis=0, dtype=np.float64).astype(np.float32)
        self._std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return np.clip((raw - self._mean) / self._std, -8.0, 8.0).astype(np.float32)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Transform val/test DataFrame using train-fitted DETANGO & standardization stats (zero leakage)."""
        if self.dim == 0:
            return np.zeros((len(frame), 0), dtype=np.float32)
        if self._mean is None or self._std is None:
            raise RuntimeError("AuxFeatureStore.fit_transform_train() must be called before transform().")
        full39 = self._extract_full39(frame)
        det4 = self._transform_detango(full39) if self.needs_detango else None
        raw = self._select_active(full39, det4)
        return np.clip((raw - self._mean) / self._std, -8.0, 8.0).astype(np.float32)

    def state_dict(self) -> dict[str, object]:
        return {
            "active_features": list(self.active_features),
            "mean": None if self._mean is None else self._mean.tolist(),
            "std": None if self._std is None else self._std.tolist(),
            "detango_coef": None if self._detango_reg is None else self._detango_reg.coef_.tolist(),
            "detango_intercept": None if self._detango_reg is None else float(self._detango_reg.intercept_),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if list(state["active_features"]) != self.active_features:
            raise ValueError("AuxFeatureStore checkpoint feature list disagrees with current config")
        self._mean = None if state["mean"] is None else np.asarray(state["mean"], dtype=np.float32)
        self._std = None if state["std"] is None else np.asarray(state["std"], dtype=np.float32)
        if state.get("detango_coef") is not None:
            poly = PolynomialFeatures(degree=2, include_bias=False)
            poly.fit(np.zeros((2, 7), dtype=np.float32))
            reg = Ridge(alpha=10.0)
            reg.coef_ = np.asarray(state["detango_coef"], dtype=np.float64)
            reg.intercept_ = float(state["detango_intercept"])
            self._detango_poly = poly
            self._detango_reg = reg
