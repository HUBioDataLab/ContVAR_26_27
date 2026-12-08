"""Combine completed V5 CPU runs while leaving each input run directory read-only."""
from __future__ import annotations

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

from .util import LABELS, OUTPUT_ROOT, run_conditions, sha256_file, write_json

SEEDS = (42, 43, 44)
FACTORS = ("cohort", "family", "window_mode", "head", "pair_mode")
COMPARISONS = (
    ("encoder", "cohort", "mean", "distance"),
    ("pair_mode", "pair_mode", "joint", "score_difference"),
    ("window_context", "window_mode", "none", "mean"),
    ("window_comparison", "window_mode", "pair_mean", "esim"),
    ("head", "head", "parallel", "multiclass"),
)
SCORES = ("macro_f1", "mcc", "accuracy", "balanced_accuracy")
SCOPE_FIELDS = ("n", *SCORES)
REFERENCE_PROVENANCE = (
    "prepared_manifest_sha256", "source_feature_sha256", "source_cohorts", "ontology",
    "offline_runner_sha256", "torch_version", "numpy_version", "gpu",
)
V5_CONDITIONS = run_conditions(("mean", "distance"))
OVERLAP_FIELDS = ("easy_test_in_train", "hard_test_in_train", "hard_test_in_train_or_val")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_run(path, seed):
    summary_path = path / "summary.json"
    summary_bytes = summary_path.read_bytes()
    summary_hash = sha256(summary_bytes).hexdigest()
    qa = read_json(path / "final_qa.json")
    if qa.get("summary_sha256") != summary_hash:
        raise ValueError(f"QA summary SHA-256 missing or mismatched for seed {seed}: {summary_path}. "
                         "Rerun verify_run with the source files and preparation pinned by the plan.")
    summary = json.loads(summary_bytes)
    plan = read_json(path / "plan.json")
    lock = read_json(path / "selection_before_test.json")
    if (summary["plan"] != plan or plan["settings"]["seed"] != seed or plan["device"] != "cpu"
            or plan["format"] != "contvar_mf_window7_v5_suite" or plan["conditions"] != V5_CONDITIONS
            or summary.get("seed", seed) != seed or lock.get("seed", seed) != seed
            or qa.get("seed", seed) != seed or qa["passed"] is not True or qa["checked_models"] != 48
            or any(item["test_used_for_selection"] for item in (summary, plan, lock))):
        raise ValueError(f"Expected a completed and verified V5 CPU suite for seed {seed}: {path}")
    names = {condition["name"] for condition in plan["conditions"]}
    if set(summary["models"]) != names or set(lock["checkpoints"]) != names:
        raise ValueError(f"Incomplete model or selection records: {path}")
    expected_selected = {}
    for condition in plan["conditions"]:
        name = condition["name"]
        result = summary["models"][name]
        locked = lock["checkpoints"][name]
        if (result["condition"] != condition or result.get("seed", seed) != seed
                or result["best_epoch"] != locked["best_epoch"]
                or result["validation"]["macro_f1"] != locked["validation_macro_f1"]
                or sha256_file(path / name / "best.pt") != locked["checkpoint_sha256"]):
            raise ValueError(f"Model record or checkpoint disagrees with the lock: {path / name}")
        group = f"{condition['cohort']}/{condition['family']}"
        earlier = expected_selected.setdefault(group, name)
        if result["validation"]["macro_f1"] > summary["models"][earlier]["validation"]["macro_f1"]:
            expected_selected[group] = name
    if summary["best_by_validation"] != expected_selected or lock["best_by_validation"] != expected_selected:
        raise ValueError(f"Validation selections disagree: {path}")
    return summary, read_json(path / "baselines.json"), summary_hash


def verify_comparability(runs, baselines):
    reference = runs[42]["plan"]
    old_code = reference["provenance"]["source_code_sha256"]
    for seed in SEEDS[1:]:
        plan = runs[seed]["plan"]
        if dict(plan["settings"], seed=42) != reference["settings"]:
            raise ValueError(f"Seed {seed} changed a training setting")
        if any(plan["provenance"][key] != reference["provenance"][key] for key in REFERENCE_PROVENANCE):
            raise ValueError(f"Seed {seed} changed data or runtime provenance")
        new_code = plan["provenance"]["source_code_sha256"]
        if set(old_code) != set(new_code) or any(old_code[name] != new_code[name]
                                                for name in old_code.keys() - {"suite.py", "train.py"}):
            raise ValueError(f"Seed {seed} changed model or input processing source")
        if baselines[seed] != baselines[42]:
            raise ValueError(f"Deterministic baselines differ between seeds 42 and {seed}")
    if runs[43]["plan"]["provenance"] != runs[44]["plan"]["provenance"]:
        raise ValueError("Seeds 43 and 44 were produced with different code or provenance")


def score_fields(result):
    values = {}
    for phase in ("validation", "test"):
        metrics = result[phase]
        domains = [("", metrics)]
        domains.extend((f"_{domain}", metrics[domain])
                       for domain in ("single_substitution", "combinatorial") if domain in metrics)
        for suffix, scope in domains:
            prefix = phase + suffix
            values.update({f"{prefix}_{key}": scope[key] for key in SCOPE_FIELDS})
            for label in LABELS:
                label = label.lower()
                values.update({f"{prefix}_{label}_{key}": scope[label][key]
                               for key in ("precision", "recall", "f1", "support")})
    return values


def stats(values):
    if len(values) != len(SEEDS):
        raise ValueError("Every aggregate must have one value per seed")
    return {"mean": mean(values), "sd": stdev(values), "min": min(values), "max": max(values)}


def aggregate_group(records, metadata, metric_keys):
    if tuple(row["seed"] for row in records) != SEEDS:
        raise ValueError("Group does not contain seeds 42, 43 and 44 in order")
    row = dict(metadata)
    for record in records:
        seed = record["seed"]
        for key in ("validation_macro_f1", "test_macro_f1", "best_epoch", "condition"):
            row[f"{key}_seed{seed}"] = record[key]
    for key in metric_keys:
        row.update({f"{key}_{stat}": value
                    for stat, value in stats([entry[key] for entry in records]).items()})
    return row


def seed_rows(runs):
    rows = []
    for seed in SEEDS:
        summary = runs[seed]
        selected = set(summary["best_by_validation"].values())
        for condition in V5_CONDITIONS:
            name = condition["name"]
            result = summary["models"][name]
            rows.append(dict(seed=seed, condition=name, **{k: condition[k] for k in FACTORS},
                             selected_by_validation=name in selected, best_epoch=result["best_epoch"],
                             epochs_run=result["epochs_run"], **score_fields(result)))
    return rows


def paired_rows(all_rows):
    lookup = {(r["seed"], *(r[k] for k in FACTORS)): r for r in all_rows}
    per_seed, aggregates = [], []
    metrics = ("validation_macro_f1", "test_macro_f1", "test_mcc")
    for name, factor, left, right in COMPARISONS:
        for condition in V5_CONDITIONS:
            if condition[factor] != left:
                continue
            left_key = tuple(condition[k] for k in FACTORS)
            right_key = tuple(right if k == factor else condition[k] for k in FACTORS)
            if (SEEDS[0], *right_key) not in lookup:
                continue
            fixed = {k: condition[k] if k != factor else "" for k in FACTORS}
            group = []
            for seed in SEEDS:
                a, b = (lookup[seed, *key] for key in (left_key, right_key))
                group.append(dict(seed=seed, comparison=name, factor=factor, left=left, right=right,
                                  **fixed, left_condition=a["condition"], right_condition=b["condition"],
                                  **{f"{metric}_{column}": value
                                     for metric in metrics for column, value in
                                     (("left", a[metric]), ("right", b[metric]), ("delta", b[metric] - a[metric]))}))
            per_seed.extend(group)
            aggregates.append({**{k: group[0][k] for k in
                                   ("comparison", "factor", "left", "right", *FACTORS,
                                    "left_condition", "right_condition")},
                               **{f"{metric}_delta_seed{r['seed']}": r[f"{metric}_delta"]
                                  for metric in metrics for r in group},
                               **{f"{metric}_delta_{stat}": value
                                  for metric in metrics for stat, value in
                                  stats([r[f"{metric}_delta"] for r in group]).items()}})
    return per_seed, aggregates


def comparison_overview(per_seed):
    rows = []
    for name, _, left, right in COMPARISONS:
        for family in ("easy", "hard"):
            groups = [[r for r in per_seed if r["comparison"] == name and r["seed"] == seed
                       and r["family"] == family] for seed in SEEDS]
            rows.append(dict(comparison=name, family=family, left=left, right=right,
                             matches_per_seed=len(groups[0]),
                             **{f"{metric}_delta_{stat}": value
                                for metric in ("validation_macro_f1", "test_macro_f1", "test_mcc")
                                for stat, value in stats(
                                    [mean(r[f"{metric}_delta"] for r in group) for group in groups]).items()}))
    return rows


def aggregate(runs):
    rows = seed_rows(runs)
    selected = [r for r in rows if r["selected_by_validation"]]
    metric_keys = tuple(score_fields(runs[42]["models"][V5_CONDITIONS[0]["name"]]))
    fixed_summary = []
    for condition in V5_CONDITIONS:
        name = condition["name"]
        fixed_summary.append(aggregate_group(
            [r for r in rows if r["condition"] == name],
            dict(condition=name, **{k: condition[k] for k in FACTORS}), metric_keys))
    selected_summary = []
    for encoder in ("mean", "distance"):
        for family in ("easy", "hard"):
            selected_summary.append(aggregate_group(
                [r for r in selected if r["cohort"] == encoder and r["family"] == family],
                dict(cohort=encoder, family=family), metric_keys))
    paired, pairs = paired_rows(rows)
    return dict(conditions_by_seed=rows, condition_summary=fixed_summary, selection_by_seed=selected,
                selection_summary=selected_summary, paired_differences_by_seed=paired,
                paired_differences_summary=pairs, comparison_overview=comparison_overview(paired))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report_metadata(runs, summary_hashes, evidence):
    if not isinstance(evidence, dict):
        raise ValueError("Report evidence must be a JSON object")
    counts = {str(seed): len(run["models"]) for seed, run in runs.items()}
    metadata = dict(total_runs=sum(counts.values()), runs_by_seed=counts)
    origins = {}
    run_evidence = evidence.get("runs", {})
    if not isinstance(run_evidence, dict):
        raise ValueError("Run evidence must be a JSON object keyed by seed")
    for seed, entry in run_evidence.items():
        if not isinstance(entry, dict) or seed not in summary_hashes or entry.get("summary_sha256") != summary_hashes[seed]:
            raise ValueError(f"Run origin record disagrees with the input summary for seed {seed}")
        origin = entry.get("origin")
        if origin not in ("new", "reused"):
            raise ValueError(f"Run origin must be 'new' or 'reused' for seed {seed}")
        origins[seed] = origin
    if origins:
        metadata["run_origins"] = origins
    if origins.keys() == counts.keys():
        metadata["new_runs"] = sum(counts[seed] for seed, origin in origins.items() if origin == "new")

    if "overlap_audit" in evidence:
        audit = evidence["overlap_audit"]
        if not isinstance(audit, dict):
            raise ValueError("Overlap audit evidence must be a JSON object")
        seed = audit.get("seed")
        if type(seed) is not int or seed not in runs or audit.get("summary_sha256") != summary_hashes[str(seed)]:
            raise ValueError("Overlap audit disagrees with the input summary")
        expected_manifest = runs[seed]["plan"]["provenance"]["prepared_manifest_sha256"]
        if audit.get("prepared_manifest_sha256") != expected_manifest:
            raise ValueError("Overlap audit disagrees with the input preparation manifest")
        overlap = {name: audit.get(name) for name in OVERLAP_FIELDS}
        if any(type(count) is not int or count < 0 for count in overlap.values()):
            raise ValueError("Overlap audit counts must be nonnegative integers")
        if overlap["hard_test_in_train_or_val"] < overlap["hard_test_in_train"]:
            raise ValueError("Hard overlap with train and validation cannot be smaller than train overlap")
        metadata["overlap_audit"] = dict(seed=seed, summary_sha256=summary_hashes[str(seed)],
                                         prepared_manifest_sha256=expected_manifest, **overlap)
    return metadata


def report_text(tables):
    total = len(tables["conditions_by_seed"])
    lines = [
        "# V5 decoder deneyleri üç seed sonuçları", "",
        "Seed 42, 43 ve 44 için aynı V5 MF verisi, dondurulmuş Mean ve Distance encoder çıktıları, "
        f"CPU üzerinde koşul başına aynı ayarlar ve toplam {total} doğrulanmış eğitim koşusu kullanıldı. "
        "Her seed kendi checkpoint seçimlerini testten önce kilitledi.", "",
    ]
    if "new_runs" in tables:
        lines += [f"Kaydedilen koşu kökenlerine göre {tables['new_runs']} koşu bu deney için yeni çalıştırıldı.", ""]
    if "run_origins" in tables:
        labels = {"new": "yeni çalıştırıldı", "reused": "önceki çalışmadan alındı"}
        lines += [f"- Seed {seed} {labels[origin]}."
                  for seed, origin in sorted(tables["run_origins"].items())] + [""]
    lines += [
        "SS, üç seed üzerinden örneklem standart sapmasıdır (n−1). Eşleştirilmiş farkların işareti "
        "sağdaki seçeneğin skoru eksi soldaki seçeneğin skorudur.", "",
        "## Validation ile her seed için seçilen decoder'lar", "",
        "| Encoder | Split | Seed | Decoder | En iyi epoch | Validation Macro-F1 | Test Macro-F1 | Test MCC |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in tables["selection_by_seed"]:
        lines.append(f"| {row['cohort']} | {row['family']} | {row['seed']} | "
                     f"`{row['condition'].rsplit('/', 1)[1]}` | {row['best_epoch']} | "
                     f"{row['validation_macro_f1']:.4f} | {row['test_macro_f1']:.4f} | {row['test_mcc']:.4f} |")
    lines += ["", "| Encoder | Split | Validation Macro-F1 ort ± SS | Test Macro-F1 ort ± SS | Test MCC ort ± SS |",
              "|---|---|---:|---:|---:|"]
    for row in tables["selection_summary"]:
        lines.append(f"| {row['cohort']} | {row['family']} | " + " | ".join(
            f"{row[k + '_mean']:.4f} ± {row[k + '_sd']:.4f}"
            for k in ("validation_macro_f1", "test_macro_f1", "test_mcc")) + " |")
    lines += [
        "", "## Sabit decoder koşulları", "",
        "| Encoder | Split | Decoder | Validation F1 (42 / 43 / 44) | Test F1 (42 / 43 / 44) | Test F1 ort ± SS | Test MCC ort ± SS |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for row in tables["condition_summary"]:
        values = [" / ".join(f"{row[f'{k}_seed{s}']:.4f}" for s in SEEDS)
                  for k in ("validation_macro_f1", "test_macro_f1")]
        lines.append(f"| {row['cohort']} | {row['family']} | `{row['condition'].rsplit('/', 1)[1]}` | "
                     f"{values[0]} | {values[1]} | {row['test_macro_f1_mean']:.4f} ± {row['test_macro_f1_sd']:.4f} | "
                     f"{row['test_mcc_mean']:.4f} ± {row['test_mcc_sd']:.4f} |")
    lines += [
        "", "## Eşleştirilmiş karşılaştırmalar", "",
        "Özet satırları, her seed içinde diğer koşulları aynı olan eşleşmelerin farklarını "
        "ortalayıp ardından üç seed'in ortalamasını ve SS'sini hesaplar.", "",
        "| Karşılaştırma (sağ − sol) | Split | Seed başına eşleşme | Test Macro-F1 farkı ort ± SS | Test MCC farkı ort ± SS |",
        "|---|---|---:|---:|---:|",
    ]
    for row in tables["comparison_overview"]:
        lines.append(f"| {row['right']} − {row['left']} | {row['family']} | {row['matches_per_seed']} | "
                     f"{row['test_macro_f1_delta_mean']:+.4f} ± {row['test_macro_f1_delta_sd']:.4f} | "
                     f"{row['test_mcc_delta_mean']:+.4f} ± {row['test_mcc_delta_sd']:.4f} |")
    lines += [
        "", "## Baseline ve deneysel sınırlılıklar", "",
        "- Üç seed'in genel çoğunluk, GO çoğunluk ve protein–GO çoğunluk baseline dosyaları içerik olarak birebir aynı.",
    ]
    if "overlap_audit" in tables:
        audit = tables["overlap_audit"]
        lines.append(
            f"- Seed {audit['seed']} ile eşleşen denetimde Easy testte {audit['easy_test_in_train']} ve "
            f"Hard testte {audit['hard_test_in_train']} satırın sayısal girdisi train ile eşleşti. "
            f"Train veya validation ile eşleşen Hard test satırı sayısı {audit['hard_test_in_train_or_val']}."
        )
    lines += [
        "", "## Ayrıntılı tablolar", "",
        "- [Koşul ve seed bazında metrikler, alt kümeler ve epoch](conditions_by_seed.csv)",
        "- [Sabit koşul ortalamaları, SS, min, max ve sınıf metrikleri](condition_summary.csv)",
        "- [Her seed'in validation ile seçtiği modeller](selection_by_seed.csv)",
        "- [Validation seçimi üzerinden üç seed özeti](selection_summary.csv)",
        "- [Seed bazında eşleştirilmiş farklar](paired_differences_by_seed.csv)",
        "- [Her sabit eşleşmenin üç seed özeti](paired_differences_summary.csv)",
        "- [Karşılaştırma özeti](comparison_overview.csv)",
        "- [Baseline eşitliği](baselines_equal.json)",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for seed in SEEDS:
        parser.add_argument(f"--seed{seed}", type=Path, default=OUTPUT_ROOT / f"v5_mf_window7_seed{seed}")
    parser.add_argument("--out", type=Path, default=OUTPUT_ROOT / "v5_three_seed")
    parser.add_argument("--evidence", type=Path, help="Optional JSON with hash-bound run origins and overlap audit")
    args = parser.parse_args()
    roots = {seed: getattr(args, f"seed{seed}").resolve() for seed in SEEDS}
    out = args.out.resolve()
    if any(out == path or path in out.parents for path in roots.values()):
        parser.error("--out must be separate from the input run directories")
    runs, baselines, summary_hashes = {}, {}, {}
    for seed, path in roots.items():
        runs[seed], baselines[seed], summary_hashes[str(seed)] = read_run(path, seed)
    verify_comparability(runs, baselines)
    tables = aggregate(runs)
    metadata = report_metadata(runs, summary_hashes, read_json(args.evidence) if args.evidence else {})
    result = dict(seeds=list(SEEDS), sample_standard_deviation=True, baseline_exact_equality=True,
                  input_run_roots={seed: str(path) for seed, path in roots.items()},
                  input_summary_sha256=summary_hashes, validation_selection_only=True, **metadata, **tables)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    write_json(out / "baselines_equal.json", dict(seeds=list(SEEDS), exact_equality=True,
                                                 baselines=baselines[42]))
    write_json(out / "three_seed_results.json", result)
    (out / "THREE_SEED_RESULTS.md").write_text(report_text(result), encoding="utf-8")
    print(f"THREE_SEED_RESULTS_COMPLETE {out}", flush=True)


if __name__ == "__main__":
    main()
