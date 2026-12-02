"""Unified configuration loader, validator, CLI override parser, and presets for ContVAR Addons.

Supports human-readable YAML (and JSON fallback) where every module, auxiliary feature group,
and individual auxiliary feature can be toggled with on/off (also accepts true/false, 1/0, yes/no).
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

PACKAGE_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = PACKAGE_DIR / "configs"
ASSETS_DIR = PACKAGE_DIR / "assets"

# Exact ordered catalog of all 43 auxiliary features across 6 biological groups.
AUX_FEATURE_CATALOG: OrderedDict[str, tuple[str, ...]] = OrderedDict([
    ("biophysical", (
        "grantham_dist",
        "blosum62",
        "delta_charge",
        "abs_delta_charge",
        "delta_hydro",
        "abs_delta_hydro",
        "delta_volume",
        "abs_delta_volume",
        "delta_polarity",
        "is_pro_gly_change",
        "is_aromatic_change",
        "is_cys_change",
        "rel_position",
        "is_alanine",
        "log_n_mutations",
    )),
    ("esm2_evolutionary", (
        "esm2_llr_mean",
        "esm2_llr_min",
        "esm2_wt_entropy",
    )),
    ("alphafold_3d", (
        "af_plddt",
        "af_plddt_win7",
        "af_rsa_proxy_10A",
        "af_cn_14A",
        "cn_8A_core",
        "has_af_struct",
    )),
    ("proteinmpnn_ddg", (
        "mpnn_ddg_mean",
        "mpnn_ddg_min",
        "mpnn_entropy",
    )),
    ("uniprot_3d_domain_go", (
        "in_act_site",
        "in_binding_site",
        "in_site",
        "in_domain",
        "in_region",
        "in_disulfide",
        "in_ptm",
        "prox1d_func_site",
        "prox3d_func_site",
        "prox3d_ptm",
        "domain_go_sim",
        "domain_go_rel",
    )),
    ("detango", (
        "detango_func_resid",
        "detango_abs_resid",
        "func_esm_sbi",
        "func_esm_destab",
    )),
])

ALL_AUX_GROUPS: tuple[str, ...] = tuple(AUX_FEATURE_CATALOG.keys())
ALL_AUX_FEATURES: tuple[str, ...] = tuple(
    feat for feats in AUX_FEATURE_CATALOG.values() for feat in feats
)
FEATURE_TO_GROUP: dict[str, str] = {
    feat: grp for grp, feats in AUX_FEATURE_CATALOG.items() for feat in feats
}

VALID_AUX_FUSION = ("off", "concat", "film", "dual_film")
VALID_WINDOW_ADDONS = ("off", "x6_center_ctx")
VALID_HEAD_ADDONS = ("off", "x2_magdir", "cosine")
VALID_LOSS_TYPES = ("ce", "focal", "logit_adjusted")


def parse_toggle(value: Any, name: str = "toggle") -> bool:
    """Parse flexible on/off, true/false, yes/no, 1/0 boolean toggles safely."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(int(value))
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("on", "true", "yes", "y", "1", "enabled", "enable"):
            return True
        if norm in ("off", "false", "no", "n", "0", "disabled", "disable", "none"):
            return False
    raise ValueError(
        f"Invalid toggle value for '{name}': {value!r}. Expected on/off (or true/false, 1/0)."
    )


def default_aux_features_dict(default_on: bool = False) -> dict[str, dict[str, bool]]:
    """Build the full nested group -> {enabled, feat1, feat2, ...} toggle dict."""
    out: dict[str, dict[str, bool]] = {}
    for group, feats in AUX_FEATURE_CATALOG.items():
        grp_dict: dict[str, bool] = {"enabled": default_on}
        for feat in feats:
            grp_dict[feat] = default_on
        out[group] = grp_dict
    return out


def default_config_dict() -> dict[str, Any]:
    """Return a clean all-OFF baseline configuration dictionary."""
    return {
        "preset_name": "off_baseline",
        "modules": {
            "aux_fusion": "off",        # off | concat | film | dual_film
            "aux_dropout": 0.10,
            "go_dag_gnn": False,        # 2-layer Residual MF GO-DAG GNN
            "go_dag_layers": 2,
            "go_dag_dropout": 0.10,
            "pubmedbert_gate": False,   # Zero-gated PubMedBERT GO text embedding
            "window_addon": "off",      # off | x6_center_ctx
            "head_addon": "off",        # off | x2_magdir | cosine
        },
        "losses": {
            "type": "ce",               # ce | focal | logit_adjusted
            "class_weights": False,     # Inverse sqrt/balanced class weights from train split
            "class_weight_power": 0.5,  # 0.5 = inverse sqrt, 1.0 = full inverse frequency
            "label_smoothing": 0.0,     # e.g. 0.05
            "focal_gamma": 1.5,
            "logit_adj_tau": 0.5,
            "reverse_consistency": False,
            "lambda_reverse": 0.25,
            "identity_neutral": False,
            "lambda_identity": 0.15,
            "mixup": False,
            "mixup_alpha": 0.2,
            "ema": False,
            "ema_decay": 0.992,
        },
        "evaluation": {
            "temperature_scaling": False,  # Val-only scalar T > 0 calibration
            "diagnostics": False,          # ECE, Brier, NLL, Conf Gap, GO slices, Multi-GO
            "save_logits": True,           # Always useful for downstream Late Fusion
        },
        "assets": {
            "aux_keyed_path": str(ASSETS_DIR / "contvar_addons_aux_keyed.npz"),
            "go_dag_path": str(ASSETS_DIR / "mf_go_dag.npz"),
            "pubmedbert_path": str(ASSETS_DIR / "go_terms_pubmedbert_mf.npz"),
            "sequences_fasta": "",         # Optional fallback for unseen variants
        },
        "aux_features": default_aux_features_dict(default_on=False),
    }


def _deep_merge_validated(base: dict[str, Any], user: dict[str, Any], path: str = "") -> dict[str, Any]:
    """Recursively merge user dict into base, rejecting unknown keys immediately."""
    merged = deepcopy(base)
    for k, v in user.items():
        full_key = f"{path}.{k}" if path else str(k)
        if k not in merged:
            valid = ", ".join(sorted(merged.keys()))
            raise ValueError(f"Unknown config key '{full_key}'. Valid keys here: [{valid}]")
        if isinstance(merged[k], dict):
            if not isinstance(v, dict):
                raise ValueError(f"Config section '{full_key}' must be a mapping, got {type(v).__name__}")
            merged[k] = _deep_merge_validated(merged[k], v, path=full_key)
        else:
            merged[k] = v
    return merged


@dataclass
class AddonConfig:
    """Validated, immutable-friendly configuration for all ContVAR modular addons."""

    raw: dict[str, Any] = field(default_factory=default_config_dict)

    def __post_init__(self) -> None:
        self._normalize_and_validate()

    def _normalize_and_validate(self) -> None:
        d = self.raw
        # --- modules ---
        mod = d["modules"]
        aux_fusion = str(mod["aux_fusion"]).strip().lower()
        if aux_fusion in ("on", "true", "1", "aux_film"):
            aux_fusion = "film"
        elif aux_fusion in ("false", "0", "none"):
            aux_fusion = "off"
        if aux_fusion not in VALID_AUX_FUSION:
            raise ValueError(
                f"Invalid modules.aux_fusion={mod['aux_fusion']!r}. Expected one of {VALID_AUX_FUSION}"
            )
        mod["aux_fusion"] = aux_fusion
        mod["aux_dropout"] = float(mod["aux_dropout"])
        if not 0.0 <= mod["aux_dropout"] < 1.0:
            raise ValueError(f"modules.aux_dropout must be in [0, 1), got {mod['aux_dropout']}")
        mod["go_dag_gnn"] = parse_toggle(mod["go_dag_gnn"], "modules.go_dag_gnn")
        mod["go_dag_layers"] = int(mod["go_dag_layers"])
        if mod["go_dag_layers"] < 1:
            raise ValueError("modules.go_dag_layers must be >= 1")
        mod["go_dag_dropout"] = float(mod["go_dag_dropout"])
        mod["pubmedbert_gate"] = parse_toggle(mod["pubmedbert_gate"], "modules.pubmedbert_gate")

        win_addon = str(mod["window_addon"]).strip().lower()
        if win_addon in ("false", "0", "none"):
            win_addon = "off"
        if win_addon not in VALID_WINDOW_ADDONS:
            raise ValueError(
                f"Invalid modules.window_addon={mod['window_addon']!r}. Expected one of {VALID_WINDOW_ADDONS}"
            )
        mod["window_addon"] = win_addon

        head_addon = str(mod["head_addon"]).strip().lower()
        if head_addon in ("false", "0", "none"):
            head_addon = "off"
        if head_addon not in VALID_HEAD_ADDONS:
            raise ValueError(
                f"Invalid modules.head_addon={mod['head_addon']!r}. Expected one of {VALID_HEAD_ADDONS}"
            )
        mod["head_addon"] = head_addon

        # --- losses ---
        los = d["losses"]
        loss_type = str(los["type"]).strip().lower()
        if loss_type not in VALID_LOSS_TYPES:
            raise ValueError(f"Invalid losses.type={los['type']!r}. Expected one of {VALID_LOSS_TYPES}")
        los["type"] = loss_type
        los["class_weights"] = parse_toggle(los["class_weights"], "losses.class_weights")
        los["class_weight_power"] = float(los["class_weight_power"])
        los["label_smoothing"] = float(los["label_smoothing"])
        if not 0.0 <= los["label_smoothing"] < 0.5:
            raise ValueError("losses.label_smoothing must be in [0, 0.5)")
        los["focal_gamma"] = float(los["focal_gamma"])
        los["logit_adj_tau"] = float(los["logit_adj_tau"])
        los["reverse_consistency"] = parse_toggle(los["reverse_consistency"], "losses.reverse_consistency")
        los["lambda_reverse"] = float(los["lambda_reverse"])
        los["identity_neutral"] = parse_toggle(los["identity_neutral"], "losses.identity_neutral")
        los["lambda_identity"] = float(los["lambda_identity"])
        los["mixup"] = parse_toggle(los["mixup"], "losses.mixup")
        los["mixup_alpha"] = float(los["mixup_alpha"])
        los["ema"] = parse_toggle(los["ema"], "losses.ema")
        los["ema_decay"] = float(los["ema_decay"])

        # --- evaluation ---
        ev = d["evaluation"]
        ev["temperature_scaling"] = parse_toggle(ev["temperature_scaling"], "evaluation.temperature_scaling")
        ev["diagnostics"] = parse_toggle(ev["diagnostics"], "evaluation.diagnostics")
        ev["save_logits"] = parse_toggle(ev["save_logits"], "evaluation.save_logits")

        # --- assets ---
        ast = d["assets"]
        for key in ("aux_keyed_path", "go_dag_path", "pubmedbert_path"):
            val = str(ast[key]).strip()
            if val and not Path(val).is_absolute():
                # Resolve relative to package dir if present, else repo root
                cand = PACKAGE_DIR / val
                ast[key] = str(cand.resolve() if cand.exists() else (PACKAGE_DIR.parents[1] / val).resolve())
            else:
                ast[key] = val

        # --- aux_features ---
        aux = d["aux_features"]
        for grp, feats in AUX_FEATURE_CATALOG.items():
            gdict = aux[grp]
            gdict["enabled"] = parse_toggle(gdict["enabled"], f"aux_features.{grp}.enabled")
            for feat in feats:
                gdict[feat] = parse_toggle(gdict[feat], f"aux_features.{grp}.{feat}")

    @property
    def modules(self) -> dict[str, Any]:
        return self.raw["modules"]

    @property
    def losses(self) -> dict[str, Any]:
        return self.raw["losses"]

    @property
    def evaluation(self) -> dict[str, Any]:
        return self.raw["evaluation"]

    @property
    def assets(self) -> dict[str, str]:
        return self.raw["assets"]

    @property
    def aux_features(self) -> dict[str, dict[str, bool]]:
        return self.raw["aux_features"]

    def active_aux_features(self) -> list[str]:
        """Return the exact ordered list of currently enabled auxiliary feature names."""
        if self.modules["aux_fusion"] == "off":
            return []
        active: list[str] = []
        for grp, feats in AUX_FEATURE_CATALOG.items():
            gdict = self.aux_features[grp]
            if not gdict["enabled"]:
                continue
            for feat in feats:
                if gdict[feat]:
                    active.append(feat)
        return active

    def active_aux_groups(self) -> list[str]:
        """Return aux groups that have enabled=True and at least one active feature."""
        if self.modules["aux_fusion"] == "off":
            return []
        return [
            grp
            for grp, feats in AUX_FEATURE_CATALOG.items()
            if self.aux_features[grp]["enabled"] and any(self.aux_features[grp][f] for f in feats)
        ]

    @property
    def aux_dim(self) -> int:
        return len(self.active_aux_features())

    def uses_model_addons(self) -> bool:
        """True if any architectural module modifies model forward/parameters."""
        return (
            self.aux_dim > 0
            or self.modules["go_dag_gnn"]
            or self.modules["pubmedbert_gate"]
            or self.modules["window_addon"] != "off"
            or self.modules["head_addon"] != "off"
        )

    def uses_loss_addons(self) -> bool:
        """True if any training loss/regularization addon is active."""
        los = self.losses
        return (
            los["type"] != "ce"
            or los["class_weights"]
            or los["label_smoothing"] > 0.0
            or los["reverse_consistency"]
            or los["identity_neutral"]
            or los["mixup"]
            or los["ema"]
        )

    def any_enabled(self) -> bool:
        """True if ANY addon (model, loss, calibration, or diagnostics) is enabled."""
        return (
            self.uses_model_addons()
            or self.uses_loss_addons()
            or self.evaluation["temperature_scaling"]
            or self.evaluation["diagnostics"]
        )

    def to_dict(self) -> dict[str, Any]:
        return deepcopy(self.raw)

    def to_yaml(self) -> str:
        """Serialize resolved config to clean human-readable YAML with on/off labels."""
        def _humanize(obj: Any) -> Any:
            if isinstance(obj, bool):
                return "on" if obj else "off"
            if isinstance(obj, dict):
                return {k: _humanize(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_humanize(v) for v in obj]
            return obj

        payload = _humanize(self.raw)
        payload["_resolved_summary"] = {
            "active_aux_dim": self.aux_dim,
            "active_aux_groups": self.active_aux_groups(),
            "active_aux_features": self.active_aux_features(),
            "fingerprint_sha256": self.fingerprint(),
        }
        if yaml is not None:
            return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        return json.dumps(payload, indent=2, ensure_ascii=False)

    def save_resolved(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_yaml(), encoding="utf-8")
        return path

    def fingerprint(self) -> str:
        """Deterministic SHA-256 fingerprint of the resolved configuration."""
        canonical = json.dumps(self.raw, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def summary_line(self) -> str:
        parts = [
            f"preset={self.raw.get('preset_name', 'custom')}",
            f"aux={self.modules['aux_fusion']}({self.aux_dim}d)",
            f"go_dag={'on' if self.modules['go_dag_gnn'] else 'off'}",
            f"pubmed={'on' if self.modules['pubmedbert_gate'] else 'off'}",
            f"win={self.modules['window_addon']}",
            f"head={self.modules['head_addon']}",
            f"rev={'on' if self.losses['reverse_consistency'] else 'off'}",
            f"id={'on' if self.losses['identity_neutral'] else 'off'}",
            f"loss={self.losses['type']}(cw={'on' if self.losses['class_weights'] else 'off'},ls={self.losses['label_smoothing']})",
            f"ts={'on' if self.evaluation['temperature_scaling'] else 'off'}",
            f"hash={self.fingerprint()}",
        ]
        return " | ".join(parts)


def resolve_config_path(spec: str | Path) -> Path:
    """Resolve either a direct path or a preset name (e.g. 'bio_recommended' or 'bio_recommended.yaml')."""
    p = Path(spec)
    if p.is_file():
        return p.resolve()
    stem = str(spec).strip()
    candidates = [
        CONFIGS_DIR / stem,
        CONFIGS_DIR / f"{stem}.yaml",
        CONFIGS_DIR / f"{stem}.yml",
        CONFIGS_DIR / f"{stem}.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    available = sorted(f.stem for f in CONFIGS_DIR.glob("*.yaml"))
    raise FileNotFoundError(
        f"Addon config not found: {spec!r}. Available presets in {CONFIGS_DIR}: {available}"
    )


def load_addon_config(
    config_spec: str | Path | dict[str, Any] | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> AddonConfig:
    """Load an AddonConfig from a preset name, YAML/JSON path, or dict, then apply CLI overrides."""
    base = default_config_dict()
    if isinstance(config_spec, dict):
        merged = _deep_merge_validated(base, config_spec)
    elif config_spec is not None and str(config_spec).strip() != "":
        path = resolve_config_path(config_spec)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            loaded = json.loads(text)
        else:
            if yaml is None:
                raise ImportError("PyYAML is required to load .yaml addon configs. Install with: pip install pyyaml")
            loaded = yaml.safe_load(text) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Addon config file must define a top-level mapping: {path}")
        if "preset_name" not in loaded:
            loaded["preset_name"] = path.stem
        merged = _deep_merge_validated(base, loaded)
    else:
        merged = base

    if cli_overrides:
        merged = apply_cli_overrides(merged, cli_overrides)
    return AddonConfig(merged)


def apply_cli_overrides(cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply flat CLI flags (e.g. aux_film='on', go_dag='off', aux_group=['alphafold_3d=off'])."""
    d = deepcopy(cfg)

    def _present(k: str) -> bool:
        return k in overrides and overrides[k] is not None

    if _present("aux_fusion"):
        d["modules"]["aux_fusion"] = str(overrides["aux_fusion"])
    if _present("aux_film"):
        val = parse_toggle(overrides["aux_film"], "--aux-film")
        d["modules"]["aux_fusion"] = "film" if val else "off"
        # If user turned --aux-film on from an all-off baseline, enable biophysical+all groups if none enabled
        if val:
            any_on = any(
                d["aux_features"][g]["enabled"] and any(d["aux_features"][g][f] for f in fs)
                for g, fs in AUX_FEATURE_CATALOG.items()
            )
            if not any_on:
                for g, fs in AUX_FEATURE_CATALOG.items():
                    if g != "detango":
                        d["aux_features"][g]["enabled"] = True
                        for f in fs:
                            d["aux_features"][g][f] = True

    if _present("go_dag"):
        d["modules"]["go_dag_gnn"] = parse_toggle(overrides["go_dag"], "--go-dag")
    if _present("pubmedbert"):
        d["modules"]["pubmedbert_gate"] = parse_toggle(overrides["pubmedbert"], "--pubmedbert")
    if _present("window_addon"):
        d["modules"]["window_addon"] = str(overrides["window_addon"])
    if _present("head_addon"):
        d["modules"]["head_addon"] = str(overrides["head_addon"])

    if _present("symmetry"):
        val = parse_toggle(overrides["symmetry"], "--symmetry")
        d["losses"]["reverse_consistency"] = val
        d["losses"]["identity_neutral"] = val
    if _present("reverse_loss"):
        d["losses"]["reverse_consistency"] = parse_toggle(overrides["reverse_loss"], "--reverse-loss")
    if _present("identity_loss"):
        d["losses"]["identity_neutral"] = parse_toggle(overrides["identity_loss"], "--identity-loss")
    if _present("loss_type"):
        d["losses"]["type"] = str(overrides["loss_type"])
    if _present("class_weights"):
        d["losses"]["class_weights"] = parse_toggle(overrides["class_weights"], "--class-weights")
    if _present("label_smoothing"):
        d["losses"]["label_smoothing"] = float(overrides["label_smoothing"])
    if _present("mixup"):
        d["losses"]["mixup"] = parse_toggle(overrides["mixup"], "--mixup")
    if _present("ema"):
        d["losses"]["ema"] = parse_toggle(overrides["ema"], "--ema")

    if _present("calibration"):
        d["evaluation"]["temperature_scaling"] = parse_toggle(overrides["calibration"], "--calibration")
    if _present("diagnostics"):
        d["evaluation"]["diagnostics"] = parse_toggle(overrides["diagnostics"], "--diagnostics")

    # Repeatable group overrides: --aux-group alphafold_3d=off
    for item in overrides.get("aux_group") or []:
        if "=" not in item:
            raise ValueError(f"Expected GROUP=on|off for --aux-group, got {item!r}")
        grp, raw_val = item.split("=", 1)
        grp = grp.strip()
        if grp not in AUX_FEATURE_CATALOG:
            raise ValueError(f"Unknown aux group {grp!r}. Valid groups: {list(ALL_AUX_GROUPS)}")
        val = parse_toggle(raw_val, f"--aux-group {grp}")
        d["aux_features"][grp]["enabled"] = val
        if val and not any(d["aux_features"][grp][f] for f in AUX_FEATURE_CATALOG[grp]):
            for f in AUX_FEATURE_CATALOG[grp]:
                d["aux_features"][grp][f] = True

    # Repeatable single-feature overrides: --aux-feature af_rsa_proxy_10A=off
    for item in overrides.get("aux_feature") or []:
        if "=" not in item:
            raise ValueError(f"Expected FEATURE=on|off for --aux-feature, got {item!r}")
        feat, raw_val = item.split("=", 1)
        feat = feat.strip()
        if feat not in FEATURE_TO_GROUP:
            raise ValueError(
                f"Unknown aux feature {feat!r}. Check decoder/contvar_addons/configs/ for exact names."
            )
        grp = FEATURE_TO_GROUP[feat]
        val = parse_toggle(raw_val, f"--aux-feature {feat}")
        d["aux_features"][grp][feat] = val
        if val:
            d["aux_features"][grp]["enabled"] = True

    return d


def add_addon_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach standardized, optional addon CLI arguments to ANY training script's ArgumentParser."""
    g = parser.add_argument_group("ContVAR Modular Addons (optional; omit all to run pure baseline)")
    g.add_argument(
        "--addons-config",
        type=str,
        default=None,
        help="Preset name (off_baseline, fast_offline_biophys, bio_recommended, full_opt123) or YAML/JSON path.",
    )
    g.add_argument("--aux-film", type=str, default=None, help="Shortcut: on | off (sets aux_fusion=film or off).")
    g.add_argument("--aux-fusion", type=str, default=None, choices=VALID_AUX_FUSION, help="Aux injection mode.")
    g.add_argument(
        "--aux-group",
        action="append",
        default=None,
        metavar="GROUP=on|off",
        help="Toggle an entire aux feature group (repeatable), e.g. --aux-group alphafold_3d=off",
    )
    g.add_argument(
        "--aux-feature",
        action="append",
        default=None,
        metavar="FEAT=on|off",
        help="Toggle one specific aux feature (repeatable), e.g. --aux-feature af_plddt=off",
    )
    g.add_argument("--go-dag", type=str, default=None, help="MF GO-DAG GNN toggle: on | off.")
    g.add_argument("--pubmedbert", type=str, default=None, help="Zero-gated PubMedBERT GO text toggle: on | off.")
    g.add_argument("--window-addon", type=str, default=None, choices=VALID_WINDOW_ADDONS, help="Optional window addon.")
    g.add_argument("--head-addon", type=str, default=None, choices=VALID_HEAD_ADDONS, help="Optional output head addon.")
    g.add_argument("--symmetry", type=str, default=None, help="Master toggle for reverse+identity symmetry: on | off.")
    g.add_argument("--reverse-loss", type=str, default=None, help="Reverse-consistency loss toggle: on | off.")
    g.add_argument("--identity-loss", type=str, default=None, help="Identity-neutral loss toggle: on | off.")
    g.add_argument("--loss-type", type=str, default=None, choices=VALID_LOSS_TYPES, help="Classification loss type.")
    g.add_argument("--class-weights", type=str, default=None, help="Balanced train class weights: on | off.")
    g.add_argument("--label-smoothing", type=float, default=None, help="Label smoothing factor (e.g. 0.05).")
    g.add_argument("--mixup", type=str, default=None, help="Feature-space Mixup augmentation: on | off.")
    g.add_argument("--ema", type=str, default=None, help="Exponential Moving Average weights: on | off.")
    g.add_argument("--calibration", type=str, default=None, help="Val-only Temperature Scaling: on | off.")
    g.add_argument("--diagnostics", type=str, default=None, help="Rich calibration & GO-slice diagnostics: on | off.")
    return parser


def addon_config_from_args(args: argparse.Namespace) -> AddonConfig | None:
    """Build an AddonConfig from parsed argparse Namespace; returns None if no addon flags were passed."""
    override_keys = (
        "aux_film", "aux_fusion", "aux_group", "aux_feature",
        "go_dag", "pubmedbert", "window_addon", "head_addon",
        "symmetry", "reverse_loss", "identity_loss",
        "loss_type", "class_weights", "label_smoothing", "mixup", "ema",
        "calibration", "diagnostics",
    )
    overrides = {k: getattr(args, k, None) for k in override_keys if getattr(args, k, None) is not None}
    cfg_spec = getattr(args, "addons_config", None)
    if cfg_spec is None and not overrides:
        return None
    return load_addon_config(cfg_spec, cli_overrides=overrides)
