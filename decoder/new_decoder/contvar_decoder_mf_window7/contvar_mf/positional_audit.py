"""Verify the V5 references against the exact inputs used for positional ESIM."""
from __future__ import annotations

import argparse
import importlib.util
import platform
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
import sklearn
import torch
from torch.utils.data import DataLoader

from .data import PairDataset, model_inputs
from .model import load_decoder
from .suite import SETTINGS, verify_preparation
from .three_seed_report import SEEDS, read_json, read_run, verify_comparability
from .util import LABELS, sha256_file, write_json
from .v5 import ENCODERS, FAMILIES, V5_FORMAT, V5Bundle, V5FeatureStore

REFERENCE_MODES = ("esim", "pair_mean")
REFERENCE_PROTOCOL = "validation macro-F1 only; earliest epoch on ties"
SCORE_COLUMNS = [f"score_{label.lower()}" for label in LABELS]


def model_name(encoder, family, mode):
    return f"{encoder}/{family}/{mode}_multiclass_joint"


def reference_path(data, seed):
    return data / f"v5_mf_window7_seed{seed}"


def archive_model(source):
    spec = importlib.util.spec_from_file_location("contvar_mf._archived_model", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PairedGODecoder


def verify_reference_metadata(data, prepared, bundle):
    manifest = verify_preparation(prepared)
    if manifest["format"] != V5_FORMAT:
        raise ValueError("Expected the original V5 preparation")
    inputs = dict(prepared_manifest_sha256=sha256_file(prepared / "manifest.json"),
                  source_feature_sha256=bundle.hashes(),
                  source_cohorts=manifest["source_cohorts"], ontology=manifest["ontology"],
                  torch_version=str(torch.__version__), numpy_version=np.__version__, gpu=None)
    if inputs["source_feature_sha256"] != manifest["source_feature_sha256"]:
        raise ValueError("Bundle hashes disagree with the V5 preparation")

    summaries, baselines = {}, {}
    for seed in SEEDS:
        root = reference_path(data, seed)
        summaries[seed], baselines[seed] = read_run(root, seed)
        plan = summaries[seed]["plan"]
        if plan["settings"] != dict(SETTINGS, seed=seed):
            raise ValueError(f"Reference training settings differ for seed {seed}")
        if any(plan["provenance"][key] != digest for key, digest in inputs.items()):
            raise ValueError(f"Reference input or runtime differs for seed {seed}")
        for name, digest in plan["provenance"]["source_code_sha256"].items():
            if sha256_file(root / "code_snapshot" / name) != digest:
                raise ValueError(f"Archive source hash mismatch: {root / name}")
        for name in ("prepare.py", "v5.py", "go_embeddings.py"):
            if sha256_file(Path(__file__).with_name(name)) != plan["provenance"]["source_code_sha256"][name]:
                raise ValueError(f"Source behavior requires review: {name}")
    verify_comparability(summaries, baselines)
    return summaries, inputs


def verify_checkpoint(root, summary, name, batch, legacy):
    folder = root / name
    result = summary["models"][name]
    plan = summary["plan"]
    config = read_json(folder / "config.json")
    history = read_json(folder / "history.json")
    expected_epoch = max(history, key=lambda row: row["validation"]["macro_f1"])["epoch"]
    if (config["settings"] != plan["settings"] or config["condition"] != result["condition"]
            or config["provenance"] != plan["provenance"] or config["class_balancing"]
            or config["reverse_penalty"] or not config["classification_only"]
            or not config["encoder_frozen"] or not config["anc2vec_frozen"]
            or config["checkpoint_selection"] != REFERENCE_PROTOCOL
            or expected_epoch != result["best_epoch"]):
        raise ValueError(f"Reference fit or validation selection mismatch: {folder}")

    model, ckpt = load_decoder(folder / "best.pt")
    if (ckpt["epoch"] != expected_epoch or ckpt["settings"] != plan["settings"]
            or ckpt["condition"] != result["condition"] or ckpt["provenance"] != plan["provenance"]
            or not ckpt["encoder_frozen"] or ckpt["reverse_penalty"]
            or model.window_mode != result["condition"]["window_mode"]
            or model.pair_mode != "joint" or model.head_kind != "multiclass"):
        raise ValueError(f"Reference checkpoint metadata mismatch: {folder}")
    archived_model = legacy(**ckpt["model_spec"]).eval()
    archived_model.load_state_dict(ckpt["state_dict"])
    with torch.no_grad():
        current = model(**batch)
        archived = archived_model(**batch)
    torch.testing.assert_close(current["logits"], archived["logits"], rtol=0, atol=0)
    saved = pd.read_csv(folder / "val_predictions.tsv", sep="\t", nrows=len(batch["go"]))
    np.testing.assert_allclose(current["scores"].numpy(), saved[SCORE_COLUMNS], rtol=2e-6, atol=2e-6)
    if saved.prediction.tolist() != [LABELS[i] for i in current["prediction"].tolist()]:
        raise ValueError(f"Reference validation predictions differ: {folder}")
    maximum_score_difference = float(np.abs(current["scores"].numpy() - saved[SCORE_COLUMNS].to_numpy()).max())
    return dict(best_epoch=expected_epoch, parameters=result["parameter_count"],
                archive_logit_max_abs_diff=0.0, saved_val_score_max_abs_diff=maximum_score_difference,
                validation_rows_checked=len(saved))


def audit(data, prepared, bundle):
    torch.set_num_threads(4)
    runs, inputs = verify_reference_metadata(data, prepared, bundle)
    legacy = archive_model(reference_path(data, 42) / "code_snapshot" / "model.py")
    verified = []
    for encoder in ENCODERS:
        store = V5FeatureStore(prepared, bundle, encoder)
        for family in FAMILIES:
            table = prepared / "v5" / f"{family}_val.tsv"
            for mode in REFERENCE_MODES:
                loader = DataLoader(PairDataset(table, store, mode), batch_size=SETTINGS["batch_size"])
                batch = model_inputs(next(iter(loader)), "cpu")
                name = model_name(encoder, family, mode)
                for seed in SEEDS:
                    check = verify_checkpoint(reference_path(data, seed), runs[seed], name, batch, legacy)
                    verified.append(dict(seed=seed, model=name, **check))
                print(f"REFERENCE VERIFIED {name} seeds={SEEDS}", flush=True)
        del loader, store
    return dict(passed=True, inputs=inputs, checkpoints=verified, threads=torch.get_num_threads(),
                reference_summaries={str(seed): sha256_file(reference_path(data, seed) / "summary.json")
                                     for seed in SEEDS},
                environment=dict(python=platform.python_version(), platform=platform.platform(),
                                 pandas=pd.__version__, h5py=h5py.__version__, sklearn=sklearn.__version__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Parent of the archived V5 seed runs")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    report = audit(args.data, args.prepared, V5Bundle(args.bundle))
    write_json(args.out, report)
    print(f"REFERENCE_AUDIT_PASSED ({len(report['checkpoints'])} checkpoints), {args.out}", flush=True)


if __name__ == "__main__":
    main()
