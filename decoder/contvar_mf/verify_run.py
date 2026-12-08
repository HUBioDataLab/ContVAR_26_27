"""Independently check the completed 48-run result package and checkpoint readback."""
import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef
import torch
from torch.utils.data import DataLoader

from .data import FeatureStore, PairDataset, model_inputs
from .model import load_decoder
from .qa_records import BASELINES_FILE, MODEL_QA_FILES, source_hashes, write_qa_record
from .suite import verify_preparation
from .train import seed_everything
from .util import LABELS, sha256_file, utc_now
from .v5 import V5_FORMAT, V5Bundle, V5FeatureStore


PACKAGE_ROOT = Path(__file__).resolve().parent
DECODER_ROOT = PACKAGE_ROOT.parent


def verify_old_full_reports(root, reports, summary, summary_sha256):
    reports = reports.resolve()
    tables = {"tum_deneyler.csv": 48, "window_karsilastirmalari.csv": 32,
              "ortak_test_kapsam_farklari.csv": 24, "baselines.csv": 12,
              "veri_ozeti.csv": 12, "validation_secimleri.csv": 4}
    contents = {name: (reports / name).read_bytes() for name in ("report_provenance.json", *tables)}
    provenance = json.loads(contents["report_provenance.json"])
    assert provenance["summary_sha256"] == summary_sha256 and not provenance["historical_results_used"]
    assert provenance["report_code_sha256"] == sha256_file(PACKAGE_ROOT / "report.py")

    frames = {name: pd.read_csv(BytesIO(contents[name])) for name in tables}
    for name, expected_rows in tables.items():
        assert len(frames[name]) == expected_rows, (name, len(frames[name]))
    exported = frames["tum_deneyler.csv"]
    assert exported.name.nunique() == 48
    for row in exported.itertuples():
        expected = summary["models"][row.name]
        assert np.isclose(row.test_macro_f1, expected["test"]["macro_f1"])
        assert np.isclose(row.common_macro_f1, expected["test"]["common_test"]["macro_f1"])

    figures = provenance.get("figures")
    if (not isinstance(figures, list) or not figures
            or any(not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_]+", name) for name in figures)
            or len(set(figures)) != len(figures)):
        raise ValueError(f"Invalid figure list: {reports / 'report_provenance.json'}")
    required_files = ("ContVAR_MF_Window7_Rapor.pdf", "SONUCLAR.html", "SONUCLAR.md", "filtre_dokumu.csv")
    figure_files = [f"figures/{name}.{ext}" for name in figures for ext in ("png", "svg")]
    hashes = {name: sha256(content).hexdigest() for name, content in contents.items()}
    hashes.update({name: sha256_file(reports / name) for name in (*required_files, *figure_files)})
    root = root.resolve()
    directory = reports.relative_to(root).as_posix() if reports.is_relative_to(root) else str(reports)
    return dict(exported_tables_checked=tables, extra_training_runs=0,
                report_artifacts=dict(directory=directory, sha256=hashes))


def verify_results(args, *, plan_bytes=None):
    if not __debug__:
        raise RuntimeError("Run QA with Python assertions enabled.")
    root = args.results
    plan_path = root / "plan.json"
    summary_path = root / "summary.json"
    if plan_bytes is None:
        plan_bytes = plan_path.read_bytes()
    summary_bytes = summary_path.read_bytes()
    plan = json.loads(plan_bytes)
    summary = json.loads(summary_bytes)
    if plan != summary["plan"]:
        raise ValueError(f"Result summary disagrees with the pinned plan: {root}")
    seed = plan["settings"]["seed"]
    if args.seed is not None and seed != args.seed:
        raise ValueError(f"Expected seed {args.seed}, found {seed}")
    prepared = args.prepared
    manifest_path = prepared / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = sha256(manifest_bytes).hexdigest()
    if manifest_sha256 != plan["provenance"]["prepared_manifest_sha256"]:
        raise ValueError(f"Prepared manifest SHA-256 disagrees with the pinned plan: {manifest_path}")
    manifest = verify_preparation(prepared)
    if manifest != json.loads(manifest_bytes):
        raise ValueError(f"Prepared manifest changed during verification: {manifest_path}")
    is_v5 = manifest["format"] == V5_FORMAT
    if (plan["format"], manifest["format"]) not in {
        ("contvar_mf_window7_v5_suite", V5_FORMAT),
        ("contvar_mf_window7_suite_v1", "contvar_mf_window7_prepared_v1"),
    }:
        raise ValueError(f"Preparation format disagrees with the pinned plan: {manifest_path}")
    bundle = None
    if is_v5:
        bundle = V5Bundle(args.v5_bundle or manifest["source_data"])
        assert bundle.hashes() == manifest["source_feature_sha256"]
    lock_path = root / "selection_before_test.json"
    lock_bytes = lock_path.read_bytes()
    lock = json.loads(lock_bytes)
    conditions = {condition["name"]: condition for condition in plan["conditions"]}
    if (len(plan["conditions"]) != 48 or len(conditions) != summary["distinct_training_runs"]
            or len(conditions) != 48 or summary["models"].keys() != conditions.keys()
            or lock["checkpoints"].keys() != conditions.keys()):
        raise ValueError(f"Incomplete or mismatched 48-model run inventory: {root}")
    assert summary.get("seed", seed) == lock.get("seed", seed) == seed
    assert not summary["historical_results_used"] and not summary["test_used_for_selection"]
    runner = DECODER_ROOT / "offline_run.py"
    if sha256_file(runner) != plan["provenance"]["offline_runner_sha256"]:
        raise ValueError(f"Offline runner disagrees with the pinned plan: {runner}")
    for name, digest in source_hashes(plan).items():
        snapshot = root / "code_snapshot" / name
        if sha256_file(snapshot) != digest:
            raise ValueError(f"Source snapshot disagrees with the pinned plan: {snapshot}")
        # Verification reads the pinned preparation; it does not run prepare.py again.
        if name != "prepare.py" and sha256_file(PACKAGE_ROOT / name) != digest:
            raise ValueError(f"Checkout source disagrees with the pinned plan: {name}")
    checks=[]
    run_hashes = {}
    for name,result in summary["models"].items():
        c=result["condition"]
        if c != conditions[name]:
            raise ValueError(f"Model condition disagrees with the pinned plan: {name}")
        folder=root / name
        contents = {file: (folder / file).read_bytes() for file in MODEL_QA_FILES}
        config = json.loads(contents["config.json"])
        assert config["encoder_frozen"] and config["anc2vec_frozen"]
        assert config["classification_only"] and not config["reverse_penalty"]
        assert config["settings"] == plan["settings"]
        assert config.get("seed", seed) == result.get("seed", seed) == seed
        history = json.loads(contents["history.json"])
        best=max(history,key=lambda r:r["validation"]["macro_f1"])
        assert best["epoch"]==result["best_epoch"] and len(history)==result["epochs_run"]<=20
        assert np.isclose(best["validation"]["macro_f1"],result["validation"]["macro_f1"])
        assert sha256_file(folder / "best.pt")==lock["checkpoints"][name]["checkpoint_sha256"]
        expected=pd.read_csv(prepared / ("v5" if is_v5 else c["cohort"]) / f"{c['family']}_test.tsv",sep="\t",keep_default_na=False,low_memory=False)
        pred = pd.read_csv(BytesIO(contents["test_predictions.tsv"]), sep="\t", keep_default_na=False, low_memory=False)
        assert pred.sample_id.tolist()==expected.sample_id.tolist()
        assert pred.label.tolist()==expected.label.tolist()
        assert pred.label_idx.tolist()==expected.label_idx.tolist()
        scores=pred[[f"score_{label.lower()}" for label in LABELS]].to_numpy()
        assert np.isfinite(scores).all() and (scores>=0).all() and (scores<=1).all()
        if c["head"]=="multiclass":
            np.testing.assert_allclose(scores.sum(1),1,atol=1e-6)
            predicted=scores.argmax(1)
        else:
            np.testing.assert_allclose(scores[:,2],1-scores[:,:2].max(1),atol=1e-6)
            predicted=np.where(scores[:,:2].max(1)>=.5,scores[:,:2].argmax(1),2)
        assert pred.prediction.tolist()==[LABELS[i] for i in predicted]
        common=pred.common_test.astype(str).str.lower().eq("true").to_numpy()
        domains = [(np.ones(len(pred), dtype=bool), result["test"]), (common, result["test"]["common_test"])]
        if is_v5:
            assert pred.mutations.equals(expected.mutations)
            assert pred.is_combinatorial.equals(expected.is_combinatorial)
            combo = pred.is_combinatorial.to_numpy(dtype=bool)
            for mask, domain in ((combo, "combinatorial"), (~combo, "single_substitution")):
                if mask.any():
                    domains.append((mask, result["test"][domain]))
        for mask,m in domains:
            y=pred.label_idx.to_numpy()[mask];p=predicted[mask]
            assert len(y)==m["n"]
            assert np.isclose(f1_score(y,p,labels=[0,1,2],average="macro",zero_division=0),m["macro_f1"],atol=1e-7)
            assert np.isclose(accuracy_score(y,p),m["accuracy"],atol=1e-7)
            assert np.isclose(matthews_corrcoef(y,p),m["mcc"],atol=1e-7)
            assert confusion_matrix(y,p,labels=[0,1,2]).tolist()==m["confusion_matrix"]
        assert int(common.sum())==manifest["common_test"][c["family"]]["rows"]
        assert (folder / "test_predictions.tsv").stat().st_mtime >= lock_path.stat().st_mtime
        run_hashes.update({f"{name}/{file}": sha256(content).hexdigest() for file, content in contents.items()})
        checks.append(name)
    # Independent frequency baselines, using Counters rather than the fitting
    # implementation's pandas groupby/unstack path.
    baseline_bytes = (root / BASELINES_FILE).read_bytes()
    stored_baselines = json.loads(baseline_bytes)
    groups = {f"{condition['cohort']}/{condition['family']}" for condition in conditions.values()}
    if stored_baselines.keys() != groups:
        raise ValueError(f"Incomplete baseline groups: {root / BASELINES_FILE}")
    baseline_checks=0
    for key,rules in stored_baselines.items():
        if rules.keys() != {"majority", "go_majority", "protein_go_majority"}:
            raise ValueError(f"Incomplete baseline rules for {key}: {root / BASELINES_FILE}")
        cohort,family=key.split("/")
        folder = prepared / ("v5" if is_v5 else cohort)
        train=pd.read_csv(folder / f"{family}_train.tsv",sep="\t",keep_default_na=False,low_memory=False)
        test=pd.read_csv(folder / f"{family}_test.tsv",sep="\t",keep_default_na=False,low_memory=False)
        overall=Counter(train.label)
        by_go,by_protein_go=defaultdict(Counter),defaultdict(Counter)
        for protein,go,label in train[["protein_id","matched_go_id","label"]].itertuples(index=False,name=None):
            by_go[go][label]+=1;by_protein_go[(protein,go)][label]+=1
        common=test.common_test.astype(str).str.lower().eq("true").to_numpy()
        for rule,result in rules.items():
            predictions=[]
            for protein,go in test[["protein_id","matched_go_id"]].itertuples(index=False,name=None):
                counts=overall
                if rule!="majority":counts=by_go.get(go,overall)
                if rule=="protein_go_majority":counts=by_protein_go.get((protein,go),counts)
                predictions.append(max(range(3),key=lambda i:counts[LABELS[i]]))
            predictions=np.asarray(predictions)
            for domain,mask in [("native",np.ones(len(test),dtype=bool)),("common",common)]:
                y=test.label_idx.to_numpy()[mask];p=predictions[mask]
                assert np.isclose(f1_score(y,p,labels=[0,1,2],average="macro",zero_division=0),result[domain]["macro_f1"])
                assert confusion_matrix(y,p,labels=[0,1,2]).tolist()==result[domain]["confusion_matrix"]
                baseline_checks+=1
    run_hashes[BASELINES_FILE] = sha256(baseline_bytes).hexdigest()
    # Check actual persisted weights against exported scores on a first batch,
    # for each validation-selected model. This adds no training run.
    torch.set_num_threads(4)
    seed_everything(seed)
    device=summary["plan"]["device"] if is_v5 else ("cuda" if torch.cuda.is_available() else "cpu")
    store = None if is_v5 else FeatureStore(prepared, args.data or Path(manifest["source_data"]))
    last_cohort = None
    readbacks=[]
    for name in summary["best_by_validation"].values():
        c=summary["models"][name]["condition"]
        if is_v5 and last_cohort != c["cohort"]:
            del store
            store = V5FeatureStore(prepared, bundle, c["cohort"])
            last_cohort = c["cohort"]
        dataset=PairDataset(prepared / ("v5" if is_v5 else c["cohort"]) / f"{c['family']}_test.tsv",store,c["window_mode"])
        batch=next(iter(DataLoader(dataset,batch_size=128)))
        model,checkpoint=load_decoder(root / name / "best.pt",device)
        assert checkpoint["settings"] == plan["settings"]
        assert checkpoint.get("seed", seed) == seed
        with torch.no_grad(): output=model(**model_inputs(batch,device))
        prediction_name = f"{name}/test_predictions.tsv"
        saved_bytes = (root / prediction_name).read_bytes()
        if sha256(saved_bytes).hexdigest() != run_hashes[prediction_name]:
            raise ValueError(f"Test predictions changed during verification: {root / prediction_name}")
        saved = pd.read_csv(BytesIO(saved_bytes), sep="\t", keep_default_na=False,
                            low_memory=False).iloc[:len(batch["label"])]
        np.testing.assert_allclose(output["scores"].cpu().numpy(),saved[[f"score_{s.lower()}" for s in LABELS]].to_numpy(),atol=2e-6,rtol=2e-6)
        assert saved.prediction.tolist()==[LABELS[i] for i in output["prediction"].cpu().tolist()]
        readbacks.append(name)
        del dataset
    result = dict(
        passed=True, seed=seed, checked_models=len(checks), independent_prediction_metrics=True,
        independent_baseline_metrics=baseline_checks, checkpoint_first_batch_readbacks=readbacks,
        run_format=plan["format"],
        plan_sha256=sha256(plan_bytes).hexdigest(), summary_sha256=sha256(summary_bytes).hexdigest(),
        prepared_manifest_sha256=manifest_sha256, selection_lock_sha256=sha256(lock_bytes).hexdigest(),
        run_artifact_sha256=run_hashes,
    )
    if is_v5:
        runs = pd.read_csv(root / "all_runs.csv")
        pairs = pd.read_csv(root / "common_scope_comparisons.csv")
        assert len(runs) == 48 and len(pairs) == 24
        for row in runs.itertuples(index=False):
            name = f"{row.encoder}/{row.family}/{row.window_mode}_{row.head}_{row.pair_mode}"
            test = summary["models"][name]["test"]
            assert np.isclose(row.test_macro_f1, test["macro_f1"])
            assert row.combinatorial_rows == test.get("combinatorial", {}).get("n", 0)
    else:
        reports = args.reports or root / "reports"
        result.update(verify_old_full_reports(root, reports, summary, result["summary_sha256"]))
    for path, key in ((plan_path, "plan_sha256"), (summary_path, "summary_sha256"),
                      (manifest_path, "prepared_manifest_sha256"), (lock_path, "selection_lock_sha256")):
        if sha256_file(path) != result[key]:
            raise ValueError(f"Verified input changed before QA could be saved: {path}")
    result["checked_at"] = utc_now()
    return result


def main():
    from .suite import parse_seed
    from .util import DEFAULT_RESULTS, PREPARED_ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--prepared", type=Path, default=PREPARED_ROOT)
    parser.add_argument("--data", type=Path, help="Override the old/full source directory in the manifest")
    parser.add_argument("--reports", type=Path, help="Old/full report directory, defaults to --results/reports")
    parser.add_argument("--v5-bundle", type=Path)
    parser.add_argument("--seed", type=parse_seed, help="Expected seed; otherwise read it from the plan")
    args = parser.parse_args()
    result = verify_results(args)
    write_qa_record(args.results / "final_qa.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__=="__main__":
    main()
