"""Unified configuration loader, strict fail-fast validator, CLI overrides, and presets
for ContVAR auxiliary features (`aa_chemistry`).

Active auxiliary feature group (sequential team-approval protocol):
  1. aa_chemistry (12) : Pure amino-acid substitution chemistry (0 external models, 0 length/assay bias)

Strict Fail-Fast Contract (zero hidden magic):
  - aux_fusion == 'off' with any aux group/feature ON       -> ValueError
  - aux_fusion != 'off' with 0 active aux features          -> ValueError
  - Contradictory group enabled=off with feature=on         -> ValueError
  - --aux-film on NEVER silently enables features
  - Incompatible pair_mode (e.g. score_difference + aux)    -> ValueError via validate_condition_compatibility()
  - Portable relative asset paths & content-hashed IDs      -> identical fingerprint across Windows/Linux/macOS
  - resolved_addons_config.yaml is 100% reloadable          -> identical config & fingerprint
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
DEFAULT_REL_AUX_ASSET = "assets/contvar_addons_aux_keyed.npz"

_CORE_LIBRARY_MODULES: tuple[str, ...] = (
    "__init__.py",
    "aux_store.py",
    "build_assets.py",
    "config.py",
    "modules.py",
)

AUX_FEATURE_CATALOG: OrderedDict[str, tuple[str, ...]] = OrderedDict([
    ("aa_chemistry", (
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
    )),
])

ALL_AUX_GROUPS: tuple[str, ...] = tuple(AUX_FEATURE_CATALOG.keys())
ALL_AUX_FEATURES: tuple[str, ...] = tuple(
    feat for feats in AUX_FEATURE_CATALOG.values() for feat in feats
)
FEATURE_TO_GROUP: dict[str, str] = {
    feat: grp for grp, feats in AUX_FEATURE_CATALOG.items() for feat in feats
}

VALID_AUX_FUSION: tuple[str, ...] = ("off", "concat", "film")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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
    out: dict[str, dict[str, bool]] = {}
    for group, feats in AUX_FEATURE_CATALOG.items():
        grp_dict: dict[str, bool] = {"enabled": default_on}
        for feat in feats:
            grp_dict[feat] = default_on
        out[group] = grp_dict
    return out


def default_config_dict() -> dict[str, Any]:
    return {
        "preset_name": "off_baseline",
        "modules": {
            "aux_fusion": "off",        # off | concat | film
            "aux_dropout": 0.10,
        },
        "assets": {
            "aux_keyed_path": DEFAULT_REL_AUX_ASSET,
            "allow_offline_chemistry": False,
        },
        "aux_features": default_aux_features_dict(default_on=False),
    }


def _normalize_user_aux_dict(user: dict[str, Any]) -> dict[str, Any]:
    """Ensure YAML group/feature toggles behave consistently with CLI flags (zero silent traps)."""
    if not isinstance(user, dict) or "aux_features" not in user or not isinstance(user["aux_features"], dict):
        return user
    out = deepcopy(user)
    for grp, ug in out["aux_features"].items():
        if grp not in AUX_FEATURE_CATALOG or not isinstance(ug, dict):
            continue
        known_feats = set(AUX_FEATURE_CATALOG[grp])
        # Leave unknown keys untouched so _deep_merge_validated raises a clear 'Unknown config key' error
        if any(k != "enabled" and k not in known_feats for k in ug):
            continue
        feat_keys = [k for k in ug if k != "enabled"]
        on_feats = [f for f in feat_keys if parse_toggle(ug[f], f"aux_features.{grp}.{f}")]
        if "enabled" in ug:
            en = parse_toggle(ug["enabled"], f"aux_features.{grp}.enabled")
            if not en and on_feats:
                raise ValueError(
                    f"Contradictory config in aux_features.{grp}: enabled is 'off' while "
                    f"individual feature(s) {on_feats} are 'on'."
                )
            if en and not feat_keys:
                # YAML `aa_chemistry: {enabled: on}` with no feature keys -> enable the full group
                for f in AUX_FEATURE_CATALOG[grp]:
                    ug[f] = True
        else:
            if on_feats:
                # YAML `aa_chemistry: {delta_charge: on}` without `enabled` -> auto-enable group
                ug["enabled"] = True
    return out


def _deep_merge_validated(base: dict[str, Any], user: dict[str, Any], path: str = "") -> dict[str, Any]:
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


def _portable_asset_path_str(raw_val: str) -> str:
    """Keep package-internal asset paths relative & POSIX-formatted so configs are portable across OSes."""
    val = str(raw_val).strip()
    if not val:
        return val
    p = Path(val)
    if p.is_absolute():
        try:
            rel = p.resolve().relative_to(PACKAGE_DIR.resolve())
            return rel.as_posix()
        except ValueError:
            return p.as_posix()
    return val.replace("\\", "/")


@dataclass
class AddonConfig:
    """Validated, strict fail-fast configuration for ContVAR auxiliary features."""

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

        # --- assets ---
        ast = d["assets"]
        ast["allow_offline_chemistry"] = parse_toggle(
            ast["allow_offline_chemistry"], "assets.allow_offline_chemistry"
        )
        ast["aux_keyed_path"] = _portable_asset_path_str(ast["aux_keyed_path"])

        # --- aux_features ---
        aux = d["aux_features"]
        selected_groups: list[str] = []
        selected_features: list[str] = []
        empty_enabled_groups: list[str] = []
        for grp, feats in AUX_FEATURE_CATALOG.items():
            gdict = aux[grp]
            gdict["enabled"] = parse_toggle(gdict["enabled"], f"aux_features.{grp}.enabled")
            grp_on_feats = []
            for feat in feats:
                gdict[feat] = parse_toggle(gdict[feat], f"aux_features.{grp}.{feat}")
                if gdict[feat]:
                    grp_on_feats.append(feat)
            if not gdict["enabled"] and grp_on_feats:
                raise ValueError(
                    f"Contradictory config in aux_features.{grp}: enabled is 'off' while "
                    f"individual feature(s) {grp_on_feats} are 'on'."
                )
            if gdict["enabled"]:
                if grp_on_feats:
                    selected_groups.append(grp)
                    selected_features.extend(grp_on_feats)
                else:
                    empty_enabled_groups.append(grp)

        # Strict Fail-Fast checks (ZERO silent magic / zero misleading toggles!)
        if empty_enabled_groups:
            raise ValueError(
                f"Aux group(s) {empty_enabled_groups} have enabled=on, but all individual features inside "
                f"them are 'off'. Either enable at least one feature inside the group or set enabled=off."
            )
        if mod["aux_fusion"] == "off" and selected_features:
            raise ValueError(
                f"Auxiliary features are enabled ({len(selected_features)} features in groups {selected_groups}), "
                f"but modules.aux_fusion is 'off'. Pass --aux-fusion concat or --aux-fusion film "
                f"(or start from --addons-config delta_charge_film / aux_only_film / aux_only_concat)."
            )
        if mod["aux_fusion"] != "off" and not selected_features:
            raise ValueError(
                f"modules.aux_fusion='{mod['aux_fusion']}' is active, but 0 auxiliary features are enabled. "
                f"Explicitly select at least one group/feature (e.g. --aux-feature delta_charge=on) or use a preset "
                f"like --addons-config delta_charge_film."
            )
        if ast["allow_offline_chemistry"] and any(g != "aa_chemistry" for g in selected_groups):
            raise ValueError(
                f"assets.allow_offline_chemistry=on is only valid when ONLY 'aa_chemistry' is enabled "
                f"(found active groups: {selected_groups})."
            )

    @property
    def modules(self) -> dict[str, Any]:
        return self.raw["modules"]

    @property
    def assets(self) -> dict[str, Any]:
        return self.raw["assets"]

    @property
    def aux_features(self) -> dict[str, dict[str, bool]]:
        return self.raw["aux_features"]

    def resolve_asset_path(self, key: str = "aux_keyed_path") -> Path:
        """Resolve a portable relative or custom absolute asset path to a concrete filesystem Path."""
        val = str(self.assets[key]).strip()
        p = Path(val)
        if p.is_absolute() or val.startswith("/"):
            return p
        cand = PACKAGE_DIR / p
        if cand.exists():
            return cand.resolve()
        repo_cand = PACKAGE_DIR.parents[1] / p
        if repo_cand.exists():
            return repo_cand.resolve()
        return cand

    def active_aux_features(self) -> list[str]:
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
        return self.aux_dim > 0

    def any_enabled(self) -> bool:
        return self.uses_model_addons()

    def is_pure_aux_only(self) -> bool:
        return self.aux_dim > 0

    def validate_condition_compatibility(self, condition: dict[str, Any]) -> None:
        """Fail fast if a decoder condition conflicts with active auxiliary features."""
        pair_mode = condition["pair_mode"]
        if pair_mode != "joint" and self.aux_dim > 0:
            raise ValueError(
                f"Condition '{condition.get('name', pair_mode)}' uses pair_mode={pair_mode!r}, which is "
                f"incompatible with auxiliary feature injection. Auxiliary features require pair_mode='joint'."
            )

    def asset_hashes(self) -> dict[str, str]:
        """Compute SHA-256 content hashes for all asset files actually used by this config."""
        hashes: dict[str, str] = {}
        if self.aux_dim > 0 and not self.assets["allow_offline_chemistry"]:
            p = self.resolve_asset_path("aux_keyed_path")
            if p.is_file():
                hashes["aux_keyed_sha256"] = sha256_file(p)
        return hashes

    @staticmethod
    def addon_code_hashes() -> dict[str, str]:
        """Compute SHA-256 hashes of core library source files in decoder/contvar_addons/."""
        return {
            name: sha256_file(PACKAGE_DIR / name)
            for name in _CORE_LIBRARY_MODULES
            if (PACKAGE_DIR / name).is_file()
        }

    def to_dict(self) -> dict[str, Any]:
        return deepcopy(self.raw)

    def to_yaml(self) -> str:
        """Serialize resolved config to clean, 100%-reloadable YAML (summary as header comments only)."""
        def _humanize(obj: Any) -> Any:
            if isinstance(obj, bool):
                return "on" if obj else "off"
            if isinstance(obj, dict):
                return {k: _humanize(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_humanize(v) for v in obj]
            return obj

        header = [
            "# Resolved ContVAR Addon Configuration (100% reloadable via load_addon_config)",
            f"# fingerprint_sha256: {self.fingerprint()}",
            f"# active_aux_dim: {self.aux_dim}",
            f"# active_aux_groups: {self.active_aux_groups()}",
            f"# active_aux_features: {self.active_aux_features()}",
        ]
        ah = self.asset_hashes()
        if ah:
            header.append(f"# asset_hashes: {json.dumps(ah, sort_keys=True)}")
        header_str = "\n".join(header) + "\n"

        payload = _humanize(self.raw)
        if yaml is not None:
            return header_str + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        return json.dumps(payload, indent=2, ensure_ascii=False)

    def save_resolved(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_yaml(), encoding="utf-8")
        return path

    def fingerprint(self) -> str:
        """OS-portable deterministic SHA-256 fingerprint combining logical config + asset content hashes."""
        cfg_for_hash = deepcopy(self.raw)
        cfg_for_hash.get("assets", {}).pop("aux_keyed_path", None)
        payload = {"config": cfg_for_hash, "assets": self.asset_hashes()}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def summary_line(self) -> str:
        feats = ",".join(self.active_aux_features()) if self.aux_dim <= 4 else ",".join(self.active_aux_groups())
        parts = [
            f"preset={self.raw.get('preset_name', 'custom')}",
            f"aux={self.modules['aux_fusion']}({self.aux_dim}d:{feats or 'none'})",
            f"dropout={self.modules['aux_dropout']}",
            f"hash={self.fingerprint()}",
        ]
        return " | ".join(parts)


def resolve_config_path(spec: str | Path) -> Path:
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
    base = default_config_dict()
    if isinstance(config_spec, dict):
        norm_user = _normalize_user_aux_dict(config_spec)
        merged = _deep_merge_validated(base, norm_user)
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
        norm_loaded = _normalize_user_aux_dict(loaded)
        merged = _deep_merge_validated(base, norm_loaded)
    else:
        merged = base

    if cli_overrides:
        merged = apply_cli_overrides(merged, cli_overrides)
    return AddonConfig(merged)


_VALID_CLI_OVERRIDE_KEYS = frozenset({
    "aux_film", "aux_fusion", "aux_group", "aux_feature", "offline_chemistry",
})


def apply_cli_overrides(cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply flat CLI flags cleanly with ZERO silent feature enabling or silent unknown keys."""
    unknown = sorted(set(overrides.keys()) - _VALID_CLI_OVERRIDE_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown cli_overrides key(s): {unknown}. Allowed keys: {sorted(_VALID_CLI_OVERRIDE_KEYS)}"
        )
    d = deepcopy(cfg)

    def _present(k: str) -> bool:
        return k in overrides and overrides[k] is not None

    if _present("aux_fusion"):
        d["modules"]["aux_fusion"] = str(overrides["aux_fusion"])
    if _present("aux_film"):
        val = parse_toggle(overrides["aux_film"], "--aux-film")
        # Strict: ONLY sets aux_fusion mode; NEVER silently enables features!
        d["modules"]["aux_fusion"] = "film" if val else "off"
    if _present("offline_chemistry"):
        d["assets"]["allow_offline_chemistry"] = parse_toggle(
            overrides["offline_chemistry"], "--offline-chemistry"
        )

    # Repeatable group overrides: --aux-group aa_chemistry=on
    for item in overrides.get("aux_group") or []:
        if "=" not in item:
            raise ValueError(f"Expected GROUP=on|off for --aux-group, got {item!r}")
        grp, raw_val = item.split("=", 1)
        grp = grp.strip()
        if grp not in AUX_FEATURE_CATALOG:
            raise ValueError(f"Unknown aux group {grp!r}. Valid groups: {list(ALL_AUX_GROUPS)}")
        val = parse_toggle(raw_val, f"--aux-group {grp}")
        d["aux_features"][grp]["enabled"] = val
        for f in AUX_FEATURE_CATALOG[grp]:
            d["aux_features"][grp][f] = val

    # Repeatable single-feature overrides: --aux-feature delta_charge=on / --aux-feature delta_polarity=off
    for item in overrides.get("aux_feature") or []:
        if "=" not in item:
            raise ValueError(f"Expected FEATURE=on|off for --aux-feature, got {item!r}")
        feat, raw_val = item.split("=", 1)
        feat = feat.strip()
        if feat not in FEATURE_TO_GROUP:
            raise ValueError(
                f"Unknown aux feature {feat!r}. Valid features: {list(ALL_AUX_FEATURES)}"
            )
        grp = FEATURE_TO_GROUP[feat]
        val = parse_toggle(raw_val, f"--aux-feature {feat}")
        d["aux_features"][grp][feat] = val
        if val:
            d["aux_features"][grp]["enabled"] = True
        else:
            if not any(parse_toggle(d["aux_features"][grp][f]) for f in AUX_FEATURE_CATALOG[grp]):
                d["aux_features"][grp]["enabled"] = False

    return d


def add_addon_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    g = parser.add_argument_group("ContVAR Auxiliary Features (optional; omit all to run pure baseline)")
    g.add_argument(
        "--addons-config",
        type=str,
        default=None,
        help="Preset name (off_baseline, delta_charge_film, aux_only_film, aux_only_concat) or YAML/JSON path.",
    )
    g.add_argument("--aux-film", type=str, default=None, help="Sets aux_fusion=film|off (does NOT auto-enable features).")
    g.add_argument("--aux-fusion", type=str, default=None, choices=VALID_AUX_FUSION, help="Aux injection mode (off | concat | film).")
    g.add_argument(
        "--aux-group",
        action="append",
        default=None,
        metavar="GROUP=on|off",
        help="Toggle an entire aux feature group (repeatable), e.g. --aux-group aa_chemistry=on",
    )
    g.add_argument(
        "--aux-feature",
        action="append",
        default=None,
        metavar="FEAT=on|off",
        help="Toggle one specific aux feature (repeatable), e.g. --aux-feature delta_charge=on",
    )
    g.add_argument(
        "--offline-chemistry",
        type=str,
        default=None,
        help="Compute aa_chemistry on the fly without reading the keyed NPZ asset: on | off.",
    )
    return parser


def addon_config_from_args(args: argparse.Namespace) -> AddonConfig | None:
    override_keys = ("aux_film", "aux_fusion", "aux_group", "aux_feature", "offline_chemistry")
    overrides = {k: getattr(args, k, None) for k in override_keys if getattr(args, k, None) is not None}
    cfg_spec = getattr(args, "addons_config", None)
    if cfg_spec is None and not overrides:
        return None
    return load_addon_config(cfg_spec, cli_overrides=overrides)
