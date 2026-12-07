"""ContVAR Modular Addons — Plug-and-play biological constraints, aux features, GO-DAG, and fusion.

Quick 4-line plug-in into ANY decoder:
    from contvar_addons import load_addon_config, AuxFeatureStore, AddonKit, compute_total_loss
"""
from .aux_store import AuxFeatureStore, compute_biophysical_row
from .calibration import (
    apply_temperature,
    brier_score_multiclass,
    confidence_gap,
    expected_calibration_error,
    fit_temperature,
    nll_score,
    softmax_np,
)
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
)
from .diagnostics import evaluate_full_diagnostics, summarize_predictions
from .fusion import blend_hybrid, calibrated_late_fusion, train_histgbdt_tabular
from .losses import (
    ModelEMA,
    build_signed_aux_mask,
    compute_class_weights,
    compute_classification_loss,
    compute_total_loss,
    focal_loss,
    identity_neutral_loss,
    identity_wt_inputs,
    logit_adjusted_ce,
    reverse_consistency_loss,
    swap_wt_var_inputs,
)
from .modules import (
    AddonKit,
    AuxFiLMInjector,
    CenterContextWindowAddon,
    CosineHead,
    MFGoDagEncoder,
    MagDirHead,
    PubMedBERTGate,
    extract_anc2vec_lookup,
)

__all__ = [
    "ALL_AUX_FEATURES",
    "ALL_AUX_GROUPS",
    "ASSETS_DIR",
    "AUX_FEATURE_CATALOG",
    "CONFIGS_DIR",
    "AddonConfig",
    "AddonKit",
    "AuxFeatureStore",
    "AuxFiLMInjector",
    "CenterContextWindowAddon",
    "CosineHead",
    "MFGoDagEncoder",
    "MagDirHead",
    "ModelEMA",
    "PubMedBERTGate",
    "add_addon_cli_args",
    "addon_config_from_args",
    "apply_temperature",
    "blend_hybrid",
    "brier_score_multiclass",
    "build_signed_aux_mask",
    "calibrated_late_fusion",
    "compute_biophysical_row",
    "compute_class_weights",
    "compute_classification_loss",
    "compute_total_loss",
    "confidence_gap",
    "evaluate_full_diagnostics",
    "expected_calibration_error",
    "extract_anc2vec_lookup",
    "fit_temperature",
    "focal_loss",
    "identity_neutral_loss",
    "identity_wt_inputs",
    "load_addon_config",
    "logit_adjusted_ce",
    "nll_score",
    "parse_toggle",
    "reverse_consistency_loss",
    "softmax_np",
    "summarize_predictions",
    "swap_wt_var_inputs",
    "train_histgbdt_tabular",
]
