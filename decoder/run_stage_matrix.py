"""Train local-context joint GO decoders across encoder stages on EASY and HARD MF splits.

Decoder matrix (local context only; window_mode="none" and score_difference excluded):
  - head        : multiclass, parallel
  - pair_mode   : joint
  - window_mode : mean, pair_mean, esim
  -> 6 decoders x default 3 active encoder stages (esm_raw, phase0, phase1; phase1_lora opt-in) x 2 families (easy, hard).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import common_io as io
import run_experiment as exp


ROOT = exp.ROOT
STAGES = io.ENCODER_STAGES
DEFAULT_STAGES = ("esm_raw", "phase0", "phase1")
FAMILIES = ("easy", "hard")
ARMS = tuple(exp.ATTENTION_ARMS)
OUT = ROOT / "output/stage_matrices"

STAGE_LABELS = {
    "esm_raw": "ESM-2 raw",
    "phase0": "Phase 0",
    "phase1": "Phase 1",
    "phase1_lora": "Phase 1 LoRA",
}
ARM_LABELS = {
    "multiclass_joint": "Multiclass\nJoint (Mean)",
    "parallel_joint": "Parallel\nJoint (Mean)",
    "multiclass_joint_pair_mean": "Multiclass\nJoint (Pair-Mean)",
    "parallel_joint_pair_mean": "Parallel\nJoint (Pair-Mean)",
    "multiclass_joint_esim": "Multiclass\nJoint (ESIM)",
    "parallel_joint_esim": "Parallel\nJoint (ESIM)",
}
REUSE_PROTOCOL_KEYS = (
    "epochs",
    "patience",
    "batch_size",
    "lr",
    "weight_decay",
    "dropout",
    "gradient_clip",
    "width",
    "attention_heads",
    "hidden_dims",
    "smoke_rows_per_split",
    "train_sampling",
)


def _default_stages_dir():
    repo_data = ROOT.parent / "data/encoder_stages"
    if repo_data.is_dir():
        return repo_data
    return ROOT.parent.parent / "encoder_stages_v1_s42"


def _load_history_module():
    env_repo = os.environ.get("CONTVAR_REPO")
    candidates = [Path(env_repo)] if env_repo else [ROOT.parent.parent / "ContVAR_26_27_main_20261208"]
    for base in candidates:
        monitor = base / "decoder/new_decoder/contvar_decoder_mf_window7"
        if (monitor / "contvar_mf/history.py").is_file():
            if str(monitor) not in sys.path:
                sys.path.insert(0, str(monitor))
            from contvar_mf import history
            return history
    return None


def render_scores(table, root, stages=None, arms=None, families=None, seeds=None):
    root = Path(root)
    table.to_csv(root / "scores.csv", index=False)
    selected_stages = list(stages or DEFAULT_STAGES)
    selected_arms = list(arms or ARMS)
    if "family" in table.columns:
        present = list(dict.fromkeys(table["family"].tolist()))
        selected_families = [f for f in (families or FAMILIES) if f in present] or present
    else:
        selected_families = ["hard"]
    seed_label = (
        f"seed {seeds[0]}" if seeds and len(seeds) == 1
        else (f"seeds {','.join(str(s) for s in seeds)}" if seeds else "seed 42")
    )
    generated = []
    for family in selected_families:
        sub = table[table["family"].eq(family)] if "family" in table.columns else table
        matrix = (
            sub.pivot_table(index="encoder", columns="decoder", values="test_macro_f1", aggfunc="mean")
            .reindex(index=selected_stages, columns=selected_arms)
        )
        csv_name = f"{family}_test_macro_f1.csv"
        png_name = f"{family}_test_macro_f1.png"
        matrix.to_csv(root / csv_name)
        fig, ax = plt.subplots(figsize=(max(7.5, 1.85 * len(selected_arms) + 2.2), max(4.0, 0.85 * len(selected_stages) + 1.4)),
                               layout="constrained")
        values = matrix.to_numpy(dtype=float)
        img = ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        fig.colorbar(img, ax=ax, label="Test macro-F1")
        ax.set_xticks(range(len(selected_arms)), [ARM_LABELS.get(a, a) for a in selected_arms], fontsize=9)
        ax.set_yticks(range(len(selected_stages)), [STAGE_LABELS.get(s, s) for s in selected_stages], fontsize=9)
        for (i, j), value in np.ndenumerate(values):
            if np.isfinite(value):
                ax.text(j, i, f"{value:.4f}", ha="center", va="center", color="white" if value > .65 else "black", fontsize=9)
        ax.set_title(f"{family.upper()} · Molecular Function · Local-Context Joint Decoders · {seed_label}")
        fig.savefig(root / png_name, dpi=170)
        plt.close(fig)
        generated.append((family, csv_name, png_name))
    return generated


def reuse_fit(source, destination, stage, family, arm, seed, manifest_digest):
    relative = Path(family) / arm / f"s{seed}"
    folder = Path(source) / stage / relative
    if not (folder / "result.json").is_file():
        return None
    report = json.loads((Path(source) / stage / "comparison.json").read_text())
    if report["cache_manifest_sha256"] != manifest_digest:
        raise ValueError(f"Different encoder cache for {folder}")
    result = json.loads((folder / "result.json").read_text())
    if (result["family"], result["model"], result["seed"]) != (family, arm, seed):
        raise ValueError(f"Fit identity differs in {folder}")
    files = ["result.json", "decoder.pt", *(f"{s}_predictions.tsv" for s in io.SPLITS)]
    if not all((folder / name).is_file() for name in files):
        raise ValueError(f"Missing completed-fit files in {folder}")
    target = Path(destination) / relative
    target.mkdir(parents=True)
    for name in files:
        shutil.copy2(folder / name, target / name)
    print(f"[REUSED] {stage} / {family} / {arm} / s{seed}", flush=True)
    return result


def _config_families(cfg):
    if "families" in cfg:
        return list(cfg["families"])
    family = cfg.get("family", "hard")
    return list(FAMILIES) if family == "both" else [family]


def validate_reuse_configuration(previous, current):
    mismatched = []
    for key in REUSE_PROTOCOL_KEYS:
        if key in previous or key in current:
            if previous.get(key) != current.get(key):
                mismatched.append(key)
    prev_ckpts = previous.get("encoder_checkpoints", {})
    curr_ckpts = current.get("encoder_checkpoints", {})
    for stage in set(prev_ckpts) & set(curr_ckpts):
        if prev_ckpts[stage] != curr_ckpts[stage]:
            mismatched.append(f"encoder_checkpoints.{stage}")
    for family in FAMILIES:
        row_key = f"{family}_rows_sha256"
        if row_key in previous and row_key in current and previous[row_key] != current[row_key]:
            mismatched.append(row_key)
    if previous.get("models") and current.get("models") and not (set(previous["models"]) & set(current["models"])):
        mismatched.append("models")
    if previous.get("stages") and current.get("stages") and not (set(previous["stages"]) & set(current["stages"])):
        mismatched.append("stages")
    if not (set(_config_families(previous)) & set(_config_families(current))):
        mismatched.append("families")
    if previous.get("seeds") and current.get("seeds") and not (set(previous["seeds"]) & set(current["seeds"])):
        mismatched.append("seeds")
    if mismatched:
        raise ValueError(f"Cannot reuse fits with different settings: {mismatched}")


def run(mode="local", reuse_completed=None, family="both", selected_stages=None, selected_arms=None,
        seeds=None, device_arg="auto", train_sampling="shuffle", stages_dir=None):
    history = _load_history_module()

    families = FAMILIES if family == "both" else (family,)
    stages_to_run = tuple(selected_stages or DEFAULT_STAGES)
    arms_to_run = tuple(selected_arms or ARMS)
    seeds_to_run = tuple(seeds or (42,))
    if len(set(stages_to_run)) != len(stages_to_run) or len(set(arms_to_run)) != len(arms_to_run) or len(set(seeds_to_run)) != len(seeds_to_run):
        raise ValueError("Duplicate stages, models, or seeds")

    args = exp.parser().parse_args([
        "run",
        "--family", family,
        "--device", device_arg,
        "--train_sampling", train_sampling,
        "--seeds", *(str(s) for s in seeds_to_run),
    ])
    torch.set_num_threads(args.cpu_threads)
    device = io.resolve_device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    seed_tag = f"s{'_'.join(str(s) for s in seeds_to_run)}"
    root = Path(tempfile.mkdtemp(prefix=f"{family}_mf_{seed_tag}_", dir=OUT))
    need_tokens = any(exp.needs_window_tokens(arm) for arm in arms_to_run)
    total_fits = len(stages_to_run) * len(families) * len(seeds_to_run) * len(arms_to_run)
    stages_base = Path(stages_dir).expanduser().resolve() if stages_dir else _default_stages_dir()
    print(f"[MATRIX] {root} | device={device} | stages_dir={stages_base} | families={list(families)} | stages={list(stages_to_run)} | models={list(arms_to_run)} | total_fits={total_fits}", flush=True)

    stages = {}
    expected_rows = {fam: None for fam in families}
    for stage in stages_to_run:
        package = stages_base / f"Drive_V5_First1022_{stage}_mean"
        cache = ROOT / "output" / ("cache_" + package.name)
        manifest = exp.prepare_cache(argparse.Namespace(
            cache_dir=cache,
            package_dir=package,
            namespaces=ROOT / "ontology/go_namespaces.json",
            expected_stage=stage,
        ))
        for fam in families:
            cohort_hash = manifest["cache_files"][f"{fam}.tsv"]
            if expected_rows[fam] and cohort_hash != expected_rows[fam]:
                raise ValueError(f"{fam.upper()} row identities, labels or lookup keys differ between stages")
            expected_rows[fam] = cohort_hash
        if need_tokens:
            exp.prepare_window_tokens_cache(cache, package, expected_stage=stage)
        stages[stage] = (cache, manifest)

    if len({m["checkpoint_sha256"] for _, m in stages.values()}) != len(stages_to_run):
        raise ValueError("Expected distinct encoder weight fingerprints across stages")

    config = {
        **vars(args),
        "models": list(arms_to_run),
        "stages": list(stages_to_run),
        "family": family,
        "families": list(families),
        "seeds": list(seeds_to_run),
        "device": str(device),
        "wandb_mode": mode,
        "encoder_checkpoints": {s: m["checkpoint_sha256"] for s, (_, m) in stages.items()},
        **{f"{fam}_rows_sha256": digest for fam, digest in expected_rows.items()},
    }
    reuse_sources = []
    if reuse_completed:
        raw_sources = [reuse_completed] if isinstance(reuse_completed, (str, Path)) else list(reuse_completed)
        for src in raw_sources:
            resolved = Path(src).expanduser().resolve()
            old = json.loads((resolved / "matrix_config.json").read_text())
            validate_reuse_configuration(old, config)
            reuse_sources.append(resolved)
        config["reused_from"] = [str(p) for p in reuse_sources] if len(reuse_sources) > 1 else str(reuse_sources[0])
    io.write_json(root / "matrix_config.json", config)

    wb = None
    if mode == "online":
        import wandb
        run_name = f"First1022-MF-{family.upper()}-{len(stages_to_run)}enc-x-{len(arms_to_run)}local-joint-{seed_tag}"
        wb = wandb.init(
            project="contvar_gridsearch",
            entity=args.wandb_entity,
            name=run_name,
            group="First1022-stage-matrix",
            job_type="decoder-matrix",
            config=config,
            dir=str(root),
        )
        print("[WANDB]", wb.url, flush=True)

    scores = []
    generated_overviews = []
    try:
        for stage, (cache, manifest) in stages.items():
            args.cache_dir = str(cache)
            frames = {
                fam: pd.read_csv(cache / f"{fam}.tsv", sep="\t", keep_default_na=False, low_memory=False)
                for fam in families
            }
            store = io.FeatureStore(cache, "backbone", load_window_tokens=need_tokens)
            stage_dir = root / stage
            report = dict(
                config=config,
                device=str(device),
                cache_provenance=manifest,
                technical_smoke=False,
                cache_manifest_sha256=io.sha256(cache / "manifest.json"),
                results=[],
            )
            for fam in families:
                frame = frames[fam]
                for seed in seeds_to_run:
                    for arm in arms_to_run:
                        print(f"[START] {stage} / {fam} / {arm} / s{seed}", flush=True)
                        args.metric_prefix = f"{stage}/{fam}/{arm}/s{seed}/Training"
                        result = None
                        for src in reuse_sources:
                            result = reuse_fit(src, stage_dir, stage, fam, arm, seed, report["cache_manifest_sha256"])
                            if result is not None:
                                break
                        if result is None:
                            result = exp.train_model(args, arm, store, frame, fam, seed, stage_dir, device, wb)
                        elif wb:
                            prefix = args.metric_prefix
                            wb.define_metric(prefix + "/epoch")
                            wb.define_metric(prefix + "/*", step_metric=prefix + "/epoch")
                            for epoch in result["history"]:
                                wb.log({f"{prefix}/{k}": v for k, v in epoch.items()})
                        report["results"].append(result)
                        io.write_json(stage_dir / "comparison.json", report)
                        archived = (
                            history.archive(stage_dir / fam / arm / f"s{seed}", history.registry())
                            if history is not None else None
                        )
                        head_kind, pair_mode, window_mode = exp.ATTENTION_ARMS[arm]
                        row = dict(
                            encoder=stage,
                            family=fam,
                            decoder=arm,
                            head=head_kind,
                            pair_mode=pair_mode,
                            window_mode=window_mode,
                            seed=seed,
                            fit_id=archived.name if archived is not None else f"{stage}_{fam}_{arm}_s{seed}",
                            best_epoch=result["best_epoch"],
                            epochs_run=result["epochs_run"],
                            test_n=result["metrics"]["test"]["n"],
                        )
                        for split in ("val", "test"):
                            for k in ("macro_f1", "accuracy", "lof_f1", "gof_f1", "neutral_f1", "gof_recall"):
                                row[f"{split}_{k}"] = result["metrics"][split][k]
                        scores.append(row)
                        generated_overviews = render_scores(
                            pd.DataFrame(scores), root,
                            stages=stages_to_run, arms=arms_to_run, families=families, seeds=seeds_to_run,
                        )
                        if wb:
                            wb_payload = {f"{stage}/{fam}/{arm}/s{seed}/Test": wandb.Table(dataframe=pd.DataFrame([row]))}
                            if archived is not None:
                                wb_payload[f"{stage}/{fam}/{arm}/s{seed}/Confusion"] = wandb.Image(str(archived / "class_errors.png"))
                                wb_payload[f"{stage}/{fam}/{arm}/s{seed}/Protein_GO_errors"] = wandb.Image(str(archived / "protein_go_errors.png"))
                            wb.log(wb_payload)
                        print(f"[COMPLETED] {len(scores)}/{total_fits} {row['fit_id']}", flush=True)
            del store
        if history is not None:
            history.overview(history.registry(), history.registry())
        try:
            import make_presentation_report as mpr
            mpr.generate_report(root)
        except Exception as exc:
            print(f"[WARN] Presentation report skipped: {exc}", flush=True)
        if wb:
            overview_log = {"00_Overview/All_scores": wandb.Table(dataframe=pd.DataFrame(scores))}
            for fam, _, png_name in generated_overviews:
                overview_log[f"00_Overview/{fam.upper()}_Test_macro_F1"] = wandb.Image(str(root / png_name))
            wb.log(overview_log)
            artifact = wandb.Artifact("First1022-decoder-matrix-" + wb.id, type="decoder-matrix")
            artifact.add_file(str(root / "scores.csv"), name="scores.csv")
            artifact.add_file(str(root / "matrix_config.json"), name="matrix_config.json")
            for _, csv_name, png_name in generated_overviews:
                artifact.add_file(str(root / csv_name), name=csv_name)
                artifact.add_file(str(root / png_name), name=png_name)
            for stage in stages_to_run:
                artifact.add_dir(str(root / stage), name=stage)
            wb.log_artifact(artifact).wait()
        print("[DONE]", root, flush=True)
    finally:
        if wb:
            wb.finish(exit_code=int(sys.exc_info()[0] is not None))
    if mode == "online" and history is not None:
        for row in scores:
            history.publish(history.registry() / "fits" / row["fit_id"], "online", "contvar-decoder-history", args.wandb_entity)
    return root


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("local", "online"), default="local")
    parser.add_argument("--family", choices=("easy", "hard", "both"), default="both")
    parser.add_argument("--stages", choices=STAGES, nargs="+", default=list(DEFAULT_STAGES),
                        help="Encoder stages to evaluate (default: esm_raw phase0 phase1; phase1_lora opt-in)")
    parser.add_argument("--stages-dir", type=Path,
                        help="Parent directory containing Drive_V5_First1022_<stage>_mean folders")
    parser.add_argument("--models", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--device", "--cuda", default="auto")
    parser.add_argument("--train_sampling", choices=("shuffle", "class_balanced"), default="shuffle")
    parser.add_argument(
        "--reuse-completed",
        nargs="+",
        type=Path,
        help="One or more previous matrix directories to copy matching completed fits from. Partial or missing fits train from epoch 1.",
    )
    return parser


if __name__ == "__main__":
    options = build_parser().parse_args()
    run(
        mode=options.mode,
        reuse_completed=options.reuse_completed,
        family=options.family,
        selected_stages=options.stages,
        selected_arms=options.models,
        seeds=options.seeds,
        device_arg=options.device,
        train_sampling=options.train_sampling,
        stages_dir=options.stages_dir,
    )
