"""Numbered W&B groups and explicit matched-input decoder comparisons."""
from pathlib import Path

import numpy as np
import pandas as pd

OVERVIEW = "00_Attention_vs_MLP_First1022"
SECTIONS = {
    "mlp": "01_Concat_MLP",
    "attention": "02_GO_Attention",
    "multiclass_joint": "02_GO_Attention_Mean",
    "parallel_joint": "03_Parallel_Joint_Mean",
    "multiclass_joint_pair_mean": "04_Multiclass_Joint_PairMean",
    "parallel_joint_pair_mean": "05_Parallel_Joint_PairMean",
    "multiclass_joint_esim": "06_Multiclass_Joint_ESIM",
    "parallel_joint_esim": "07_Parallel_Joint_ESIM",
}
MODEL_LABELS = {
    "mlp": "Concat MLP",
    "attention": "GO attention",
    "multiclass_joint": "Multiclass Joint (Mean)",
    "parallel_joint": "Parallel Joint (Mean)",
    "multiclass_joint_pair_mean": "Multiclass Joint (Pair-Mean)",
    "parallel_joint_pair_mean": "Parallel Joint (Pair-Mean)",
    "multiclass_joint_esim": "Multiclass Joint (ESIM)",
    "parallel_joint_esim": "Parallel Joint (ESIM)",
}
METRICS = ("macro_f1", "accuracy", "lof_f1", "gof_f1", "neutral_f1", "gof_recall", "nll")


def summarize(report):
    records = [{"family": r["family"], "model": r["model"], "seed": r["seed"], "split": split,
                "parameters": r["parameters"], "best_epoch": r["best_epoch"],
                **{k: v for k, v in metrics.items() if k != "confusion_counts"}}
               for r in report["results"] for split, metrics in r["metrics"].items()]
    frame = pd.DataFrame(records)
    summary, differences = [], []
    for (family, model, split), group in frame.groupby(["family", "model", "split"], sort=False):
        row = {"family": family, "model": model, "split": split, "n": int(group.n.iloc[0]),
               "seeds": len(group), "parameters": int(group.parameters.iloc[0])}
        for metric in METRICS:
            if metric in group.columns and group[metric].notna().any():
                vals = group[metric].dropna()
                row[metric+"_mean"] = float(vals.mean())
                row[metric+"_seed_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else None
            else:
                row[metric+"_mean"] = None
                row[metric+"_seed_sd"] = None
        summary.append(row)
    for (family, split), group in frame.groupby(["family", "split"], sort=False):
        if set(group.model) != {"mlp", "attention"}:
            continue
        a, b = [group[group.model.eq(model)].set_index("seed").sort_index() for model in ("attention", "mlp")]
        if not a.index.equals(b.index) or not a.n.equals(b.n):
            raise ValueError("Models do not have matched seeds/sample counts")
        row = {"family": family, "split": split, "n": int(a.n.iloc[0]), "seeds": len(a)}
        for metric in METRICS:
            delta = a[metric]-b[metric]
            row[metric+"_delta_mean"] = float(delta.mean())
            row[metric+"_delta_seed_sd"] = float(delta.std(ddof=1)) if len(delta)>1 else None
        differences.append(row)
    return frame, summary, differences


def make_reports(report, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(root)
    frame, summary, differences = summarize(report)
    report["seed_summary"], report["paired_differences"] = summary, differences
    frame.to_csv(root/"scores_per_seed.csv", index=False)
    pd.DataFrame(summary).to_csv(root/"seed_summary.csv", index=False)
    pd.DataFrame(differences).to_csv(root/"attention_minus_mlp.csv", index=False)
    marker = "TECHNICAL SMOKE TEST — " if report["technical_smoke"] else ""
    selected = [r for r in summary if r["split"] in ("val", "test")]
    columns = ["Family", "Decoder", "Partition", "Rows", "Seeds", "Macro-F1", "LOF F1", "GOF F1", "NEUTRAL F1", "GOF recall"]
    values = [[r["family"].upper(), MODEL_LABELS.get(r["model"], r["model"]),
               r["split"].upper(), f"{r['n']:,}", r["seeds"],
               *[f"{r[key+'_mean']:.4f}" for key in ("macro_f1", "lof_f1", "gof_f1", "neutral_f1", "gof_recall")]] for r in selected]
    fig, ax = plt.subplots(figsize=(16, max(3.4, 1.8+.45*len(values))))
    ax.axis("off")
    table = ax.table(cellText=values, colLabels=columns, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.7)
    for (row, _), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#dceaf6")
            cell.set_text_props(weight="bold")
    ax.set_title(marker+"First1022 / MF — matched frozen inputs", pad=20, weight="bold")
    fig.text(.5, .025, "Aynı MF satırları, global/site/local özetleri ve eğitim protokolü. Seçim yalnız validation macro-F1 ile yapılır.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .95))
    fig.savefig(root/"overview.png", dpi=150)
    plt.close(fig)
    artifacts = {OVERVIEW: ["overview.png"]}
    for result in report["results"]:
        prefix = f"{result['family']}_{result['model']}_s{result['seed']}"
        section = SECTIONS.get(result["model"], f"03_{result['model']}")
        artifacts.setdefault(section, [])
        history = pd.DataFrame(result["history"])
        loss_spec = (("train_bce", "val_bce", "Binary cross-entropy")
                     if "train_bce" in history.columns else ("train_nll", "val_nll", "Negative log-likelihood"))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        for ax, train, val, title in ((axes[0], "train_macro_f1", "val_macro_f1", "Three-class macro-F1"),
                                      (axes[1], *loss_spec)):
            ax.plot(history.epoch, history[train], label="Train")
            ax.plot(history.epoch, history[val], label="Validation")
            ax.axvline(result["best_epoch"], linestyle=":", color="gray", label="Selected epoch")
            ax.set(xlabel="Epoch", ylabel=title, title=title)
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        fig.suptitle(marker+prefix)
        name = prefix+"_training.png"
        fig.savefig(root/name, dpi=150, bbox_inches="tight")
        plt.close(fig)
        artifacts[section].append(name)
        cm = result["metrics"]["test"]["confusion_counts"]
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axis("off")
        table = ax.table(cellText=[[label, *cm[i], sum(cm[i])] for i, label in enumerate(("LOF", "GOF", "NEUTRAL"))],
                         colLabels=["True class", "Pred. LOF", "Pred. GOF", "Pred. NEUTRAL", "Support"], loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.8)
        ax.set_title(marker+prefix+" — test prediction counts")
        fig.text(.5, .04, "Hücreler örnek sayısıdır; satır-normalize yüzde kullanılmaz.", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .08, 1, .95))
        name = prefix+"_prediction_counts.png"
        fig.savefig(root/name, dpi=150)
        plt.close(fig)
        artifacts[section].append(name)
    (root/"comparison_report.md").write_text("\n".join([
        "# "+marker+"First1022 MF — attention vs MLP", "",
        "Both models use the exact same frozen WT/VAR global, mutation-site, pooled local and GO inputs.",
        "The local summary is mean valid offsets per site, then mean sites. No head projection or encoder forward is used.",
        "Both use identical train-only feature standardization, optimizer/LR/batch size, epoch cap, patience, dropout argument and clipping.",
        "The existing joint/multiclass/mean-window attention model is imported without changes to its equations.",
        "Its internal adapters/LayerNorm and its natural parameter count differ from the MLP; this is a design comparison, not attention-only or parameter-matched ablation.",
        "The MLP is retrained under the common protocol. Earlier MLP results with different hyperparameters are not a matched reference.",
        "Checkpoint selection: validation macro-F1. Test is not used to select epochs or models.",
        "Single-seed differences are descriptive; seed SD is not a confidence interval.", "",
        "## Per-seed scores", frame.to_csv(index=False), "## Attention minus MLP", pd.DataFrame(differences).to_csv(index=False)
    ]), encoding="utf-8")
    return artifacts


def publish(run, report, root):
    import wandb
    frame, summary, differences = summarize(report)
    run.log({OVERVIEW+"/Scores": wandb.Table(dataframe=frame),
             OVERVIEW+"/Seed_summary": wandb.Table(dataframe=pd.DataFrame(summary))})
    if differences:
        run.log({OVERVIEW+"/Attention_minus_MLP": wandb.Table(dataframe=pd.DataFrame(differences))})
    for row in summary:
        for key, value in row.items():
            if isinstance(value, (int, float)):
                run.summary[f"{OVERVIEW}/{row['family'].upper()}/{row['model']}/{row['split']}/{key}"] = value
    for row in differences:
        for key, value in row.items():
            if isinstance(value, (int, float)):
                run.summary[f"{OVERVIEW}/{row['family'].upper()}/Attention_minus_MLP/{row['split']}/{key}"] = value
    for section, files in report["artifacts"].items():
        run.log({section+"/"+Path(name).stem: wandb.Image(str(Path(root)/name)) for name in files})
    artifact = wandb.Artifact("First1022-attention-vs-MLP-"+run.id, type="decoder-comparison")
    for path in Path(root).rglob("*"):
        if path.is_file():
            artifact.add_file(str(path), name=str(path.relative_to(root)))
    for name in ("run_experiment.py", "common_io.py", "reports.py", "README.md", "vendor/paired_go_model.py", "vendor/source_provenance.json"):
        artifact.add_file(str(Path(__file__).parent/name), name="code/"+name)
    run.log_artifact(artifact)
