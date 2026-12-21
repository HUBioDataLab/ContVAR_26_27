"""ContVAR Auxiliary Features — Config-driven `aa_chemistry` store and `concat` / `Aux-FiLM` injection."""
from .aux_store import BLOSUM62_SELF_MEAN, AuxFeatureStore, compute_aa_chemistry_12
from .config import (
    ALL_AUX_FEATURES,
    ALL_AUX_GROUPS,
    ASSETS_DIR,
    AUX_FEATURE_CATALOG,
    CONFIGS_DIR,
    AddonConfig,
    add_addon_cli_args,
    addon_config_from_args,
    load_addon_config,
    parse_toggle,
    sha256_file,
)
from .modules import AddonKit, AuxFiLMInjector

__all__ = [
    "ALL_AUX_FEATURES",
    "ALL_AUX_GROUPS",
    "ASSETS_DIR",
    "AUX_FEATURE_CATALOG",
    "BLOSUM62_SELF_MEAN",
    "CONFIGS_DIR",
    "AddonConfig",
    "AddonKit",
    "AuxFeatureStore",
    "AuxFiLMInjector",
    "add_addon_cli_args",
    "addon_config_from_args",
    "compute_aa_chemistry_12",
    "load_addon_config",
    "parse_toggle",
    "sha256_file",
]
