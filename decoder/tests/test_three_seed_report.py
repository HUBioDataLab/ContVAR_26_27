"""Validate seed aggregation with complete synthetic condition matrices."""
import json
import sys
from collections import Counter
from statistics import stdev

import pytest

from decoder.contvar_mf import three_seed_report as report
from decoder.contvar_mf.util import LABELS, sha256_file, write_json


def make_scope(f1):
    classes = {label.lower(): dict(precision=f1, recall=f1, f1=f1, support=2) for label in LABELS}
    return dict(n=6, macro_f1=f1, mcc=f1 / 2, accuracy=f1, balanced_accuracy=f1, **classes)


def make_runs():
    runs = {}
    for seed in report.SEEDS:
        models, selected = {}, {}
        for c in report.V5_CONDITIONS:
            score = c["number"] / 100 + (seed - 42) * (0.01 if c["cohort"] == "distance" else 0.0)
            metrics = {**make_scope(score), "single_substitution": make_scope(score / 2),
                       "combinatorial": make_scope(score / 3)}
            models[c["name"]] = dict(validation=metrics, test=metrics, best_epoch=seed - 41, epochs_run=5)
            key = f"{c['cohort']}/{c['family']}"
            selected.setdefault(key, c["name"])
            if seed == 43 and c["window_mode"] == "esim":
                selected[key] = c["name"]
        provenance = {key: "same" for key in report.REFERENCE_PROVENANCE}
        provenance["source_code_sha256"] = {}
        runs[seed] = dict(models=models, best_by_validation=selected,
                          plan=dict(settings={"seed": seed}, provenance=provenance))
    return runs


def test_fixed_and_selected_models_and_paired_seed_differences():
    tables = report.aggregate(make_runs())
    assert len(tables["conditions_by_seed"]) == 144
    assert len(tables["condition_summary"]) == 48
    assert len(tables["selection_by_seed"]) == 12
    assert len(tables["selection_summary"]) == 4
    assert len(tables["paired_differences_by_seed"]) == 264
    assert Counter(row["comparison"] for row in tables["paired_differences_summary"]) == {
        "encoder": 24, "pair_mode": 16, "window_context": 16, "window_comparison": 8, "head": 24,
    }
    first = tables["condition_summary"][0]
    assert first["test_macro_f1_seed42"] == first["test_macro_f1_seed44"] == 0.01
    assert first["test_macro_f1_sd"] == 0
    assert first["test_combinatorial_lof_precision_mean"] == pytest.approx(0.01 / 3)
    assert tables["selection_summary"][0]["condition_seed43"] != first["condition_seed43"]
    assert tables["selection_summary"][0]["test_macro_f1_mean"] > first["test_macro_f1_mean"]
    pair = tables["paired_differences_summary"][0]
    assert pair["test_macro_f1_delta_mean"] == pytest.approx(0.25)
    assert pair["test_macro_f1_delta_sd"] == pytest.approx(stdev([0.24, 0.25, 0.26]))
    assert "Sabit decoder koşulları" in report.report_text(tables)


@pytest.fixture
def report_inputs(tmp_path, monkeypatch):
    output = tmp_path / "report"
    argv = ["three_seed_report", "--out", str(output)]
    summary_hashes = {}
    for seed, run in make_runs().items():
        folder = tmp_path / f"seed{seed}"
        plan = run["plan"]
        plan.update(format="contvar_mf_window7_v5_suite", device="cpu", conditions=report.V5_CONDITIONS,
                    test_used_for_selection=False)
        run["test_used_for_selection"] = False
        models = run["models"]
        checkpoints, selected = {}, {}
        for condition in report.V5_CONDITIONS:
            name = condition["name"]
            model = models[name]
            model["condition"] = condition
            checkpoint = folder / name / "best.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(f"{seed}/{name}".encode("utf-8"))
            score = model["validation"]["macro_f1"]
            checkpoints[name] = dict(best_epoch=model["best_epoch"], validation_macro_f1=score,
                                     checkpoint_sha256=sha256_file(checkpoint))
            group = f"{condition['cohort']}/{condition['family']}"
            earlier = selected.setdefault(group, name)
            if score > models[earlier]["validation"]["macro_f1"]:
                selected[group] = name
        run["best_by_validation"] = selected
        write_json(folder / "plan.json", plan)
        write_json(folder / "selection_before_test.json",
                   dict(seed=seed, checkpoints=checkpoints, best_by_validation=selected, test_used_for_selection=False))
        write_json(folder / "baselines.json", {})
        summary = folder / "summary.json"
        write_json(summary, run)
        summary_hashes[str(seed)] = sha256_file(summary)
        write_json(folder / "final_qa.json",
                   dict(seed=seed, passed=True, checked_models=48, summary_sha256=summary_hashes[str(seed)]))
        argv += [f"--seed{seed}", str(folder)]
    monkeypatch.setattr(sys, "argv", argv)
    return output, summary_hashes


def test_three_seed_report_counts_inputs_without_assuming_reuse_or_overlap(report_inputs):
    output, _ = report_inputs
    report.main()
    result = json.loads((output / "three_seed_results.json").read_bytes())
    text = (output / "THREE_SEED_RESULTS.md").read_text(encoding="utf-8")

    assert result["total_runs"] == len(result["conditions_by_seed"]) == 144
    assert result["runs_by_seed"] == {"42": 48, "43": 48, "44": 48}
    assert "new_runs" not in result and "overlap_audit" not in result
    assert "144 doğrulanmış eğitim koşusu" in text
    assert "önceki çalışmadan alındı" not in text
    assert "DENETIM_V5_SEED42.md" not in text
    assert "sayısal girdisi train ile eşleşti" not in text


@pytest.mark.parametrize("changed", ["test_score", "missing_qa_hash"])
def test_three_seed_report_requires_the_qa_verified_summary(report_inputs, changed):
    output, _ = report_inputs
    report.main()
    previous = (output / "three_seed_results.json").read_bytes()
    seed = output.parent / "seed43"
    qa_path = seed / "final_qa.json"
    if changed == "test_score":
        summary_path = seed / "summary.json"
        summary = json.loads(summary_path.read_bytes())
        next(iter(summary["models"].values()))["test"]["macro_f1"] = 0.99
        write_json(summary_path, summary)
    else:
        qa = json.loads(qa_path.read_bytes())
        del qa["summary_sha256"]
        write_json(qa_path, qa)

    with pytest.raises(ValueError, match=r"QA summary SHA-256 missing or mismatched for seed 43: .*summary\.json"):
        report.main()
    assert (output / "three_seed_results.json").read_bytes() == previous


@pytest.mark.parametrize(("seed42_origin", "new_runs"), [("new", 144), ("reused", 96)])
def test_three_seed_report_uses_matching_run_and_audit_records(report_inputs, tmp_path, seed42_origin, new_runs):
    output, summary_hashes = report_inputs
    evidence = tmp_path / "evidence.json"
    write_json(evidence, dict(
        runs={seed: dict(summary_sha256=digest, origin=seed42_origin if seed == "42" else "new")
              for seed, digest in summary_hashes.items()},
        overlap_audit=dict(seed=42, summary_sha256=summary_hashes["42"], prepared_manifest_sha256="same",
                           easy_test_in_train=7, hard_test_in_train=2, hard_test_in_train_or_val=4),
    ))
    sys.argv.extend(["--evidence", str(evidence)])
    report.main()
    result = json.loads((output / "three_seed_results.json").read_bytes())
    text = (output / "THREE_SEED_RESULTS.md").read_text(encoding="utf-8")

    assert result["total_runs"] == 144
    assert result["new_runs"] == new_runs
    assert result["run_origins"]["42"] == seed42_origin
    assert result["overlap_audit"]["easy_test_in_train"] == 7
    assert "Easy testte 7 ve Hard testte 2" in text


@pytest.mark.parametrize("mismatch", ["summary_sha256", "prepared_manifest_sha256"])
def test_three_seed_report_rejects_an_audit_for_other_inputs(report_inputs, tmp_path, mismatch):
    output, summary_hashes = report_inputs
    evidence = tmp_path / "evidence.json"
    audit = dict(seed=42, summary_sha256=summary_hashes["42"], prepared_manifest_sha256="same",
                 easy_test_in_train=0, hard_test_in_train=0, hard_test_in_train_or_val=0)
    audit[mismatch] = "different"
    write_json(evidence, {"overlap_audit": audit})
    sys.argv.extend(["--evidence", str(evidence)])

    with pytest.raises(ValueError, match="Overlap audit disagrees"):
        report.main()
    assert not output.exists()
