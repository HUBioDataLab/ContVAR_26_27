"""Reject records from a different prepared dataset or packaging run."""
import json
import sys
from hashlib import sha256
from itertools import product
from zipfile import ZipFile

import pytest

from decoder import package_run
from decoder.contvar_mf import prepare, verify_run
from decoder.contvar_mf.qa_records import BASELINES_FILE, MODEL_QA_FILES
from decoder.contvar_mf.util import run_conditions, sha256_file, write_json


def test_verify_run_rejects_a_different_manifest_without_replacing_qa(tmp_path, monkeypatch):
    prepared = tmp_path / "prepared"
    results = tmp_path / "results"
    manifest = prepared / "manifest.json"
    write_json(manifest, {"ontology": {"version": "original"}})
    plan = dict(settings={"seed": 42}, provenance={"prepared_manifest_sha256": sha256_file(manifest)})
    write_json(results / "plan.json", plan)
    write_json(results / "summary.json", {"plan": plan})
    qa_path = results / "final_qa.json"
    write_json(qa_path, {"previous_qa": True})
    previous_qa = qa_path.read_bytes()
    write_json(manifest, {"ontology": {"version": "other"}})
    monkeypatch.setattr(sys, "argv",
                        ["verify_run", "--prepared", str(prepared), "--results", str(results)])

    with pytest.raises(ValueError, match="Prepared manifest SHA-256 disagrees"):
        verify_run.main()
    assert qa_path.read_bytes() == previous_qa


@pytest.fixture
def old_full_report(tmp_path):
    results = tmp_path / "results"
    reports = results / "review"
    summary = {"models": {f"model{i}": {"test": {"macro_f1": 0.5, "common_test": {"macro_f1": 0.4}}}
                          for i in range(48)}}
    report_provenance = reports / "report_provenance.json"
    write_json(report_provenance, dict(summary_sha256="summary", historical_results_used=False,
                                       report_code_sha256=sha256_file(verify_run.PACKAGE_ROOT / "report.py"),
                                       figures=["overview"]))
    rows = "".join(f"{name},0.5,0.4\n" for name in summary["models"])
    (reports / "tum_deneyler.csv").write_text(f"name,test_macro_f1,common_macro_f1\n{rows}", encoding="utf-8")
    for name, count in (("window_karsilastirmalari.csv", 32), ("ortak_test_kapsam_farklari.csv", 24),
                        ("baselines.csv", 12), ("veri_ozeti.csv", 12), ("validation_secimleri.csv", 4)):
        (reports / name).write_text("row\n" + "1\n" * count, encoding="utf-8")
    (reports / "figures").mkdir()
    for name in ("ContVAR_MF_Window7_Rapor.pdf", "SONUCLAR.html", "SONUCLAR.md", "filtre_dokumu.csv",
                 "figures/overview.png", "figures/overview.svg", "figures/stale.png"):
        (reports / name).write_text(name, encoding="utf-8")
    return results, reports, summary


def test_qa_records_checked_tables_and_generated_report_files(old_full_report):
    results, reports, summary = old_full_report
    artifacts = verify_run.verify_old_full_reports(results, reports, summary, "summary")["report_artifacts"]
    assert artifacts["directory"] == "review"
    assert artifacts["sha256"]["tum_deneyler.csv"] == sha256_file(reports / "tum_deneyler.csv")
    assert artifacts["sha256"]["ContVAR_MF_Window7_Rapor.pdf"] == sha256_file(reports / "ContVAR_MF_Window7_Rapor.pdf")
    assert "figures/overview.png" in artifacts["sha256"]
    assert "figures/overview.svg" in artifacts["sha256"]
    assert "figures/stale.png" not in artifacts["sha256"]


@pytest.mark.parametrize("missing", ["ContVAR_MF_Window7_Rapor.pdf", "figures/overview.png", "figures/overview.svg"])
def test_qa_rejects_incomplete_reports(old_full_report, missing):
    results, reports, summary = old_full_report
    path = reports / missing
    path.unlink()
    with pytest.raises(FileNotFoundError, match=path.name):
        verify_run.verify_old_full_reports(results, reports, summary, "summary")


@pytest.fixture
def package_paths(tmp_path, monkeypatch):
    decoder_root = tmp_path / "decoder"
    decoder_root.mkdir()
    package_root = decoder_root / "contvar_mf"
    output = tmp_path / "data/decoder"
    results = output / "results/seed42"
    prepared = output / "prepared"
    ontology = output / "ontology/go-basic.json"
    archive = output / "deliverables/ContVAR_MF_Window7_Code_Results.zip"
    for name in ("README.md", "run_all.ps1", "offline_run.py", "package_run.py", "requirements.txt"):
        (decoder_root / name).touch()
    write_json(ontology, {})
    write_json(ontology.with_suffix(".source.json"), {"sha256": sha256_file(ontology)})
    monkeypatch.setattr(package_run, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(package_run, "DECODER_ROOT", decoder_root)
    monkeypatch.setattr(package_run, "PACKAGE_ROOT", package_root)
    monkeypatch.setattr(package_run, "OUTPUT_ROOT", output)
    monkeypatch.setattr(package_run, "DEFAULT_RESULTS", results)
    monkeypatch.setattr(package_run, "PREPARED_ROOT", prepared)
    monkeypatch.setattr(package_run, "ONTOLOGY_PATH", ontology)
    return results, prepared, archive


def write_package_records(results, prepared, run_format="contvar_mf_window7_suite_v1", *,
                          reports=None, ontology=None):
    manifest = prepared / "manifest.json"
    plan_path = results / "plan.json"
    summary = results / "summary.json"
    qa = results / "final_qa.json"
    ontology = ontology if ontology is not None else package_run.ONTOLOGY_PATH
    tables = {}
    for cohort, family, split in product(("old", "full"), ("easy", "hard"), ("train", "val", "test")):
        table = prepared / cohort / f"{family}_{split}.tsv"
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_text("sample_id\tlabel\nsample1\tGOF\n", encoding="utf-8")
        tables[f"{cohort}/{family}/{split}"] = {"sha256": sha256_file(table)}
    write_json(manifest, {"ontology": {"sha256": sha256_file(ontology)}, "tables": tables})
    conditions = run_conditions()
    snapshot = results / "code_snapshot"
    snapshot.mkdir(parents=True)
    source_hashes = {}
    for name in ("model.py", "suite.py"):
        (snapshot / name).write_text(f"# Archived {name}\n", encoding="utf-8")
        source_hashes[name] = sha256_file(snapshot / name)
    plan = dict(format=run_format, conditions=conditions,
                provenance={"prepared_manifest_sha256": sha256_file(manifest), "source_code_sha256": source_hashes})
    write_json(plan_path, plan)
    write_json(summary, {"plan": plan})
    checkpoints = {}
    write_json(results / BASELINES_FILE, {"baseline": "from the run"})
    run_hashes = {BASELINES_FILE: sha256_file(results / BASELINES_FILE)}
    for condition in conditions:
        name = condition["name"]
        folder = results / name
        folder.mkdir(parents=True)
        checkpoint = folder / "best.pt"
        checkpoint.write_bytes(name.encode("utf-8"))
        checkpoints[name] = {"checkpoint_sha256": sha256_file(checkpoint)}
        write_json(folder / "config.json", {"condition": condition})
        write_json(folder / "history.json", [{"epoch": 1}])
        (folder / "test_predictions.tsv").write_text("sample_id\tprediction\nsample1\tGOF\n", encoding="utf-8")
        run_hashes.update({f"{name}/{file}": sha256_file(folder / file) for file in MODEL_QA_FILES})
    lock = results / "selection_before_test.json"
    write_json(lock, {"checkpoints": checkpoints})
    reports = reports if reports is not None else results / "reports"
    write_json(reports / "report_provenance.json", {"summary_sha256": sha256_file(summary)})
    (reports / "figures").mkdir()
    report_names = ("ContVAR_MF_Window7_Rapor.pdf", "tum_deneyler.csv", "figures/overview.png")
    for name in report_names:
        (reports / name).write_text(f"Verified report: {name}", encoding="utf-8")
    report_hashes = {name: sha256_file(reports / name) for name in ("report_provenance.json", *report_names)}
    write_json(qa, dict(passed=True, checked_models=48, run_format=run_format,
                        plan_sha256=sha256_file(plan_path), summary_sha256=sha256_file(summary),
                        prepared_manifest_sha256=sha256_file(manifest),
                        selection_lock_sha256=sha256_file(lock),
                        run_artifact_sha256=run_hashes,
                        report_artifacts=dict(directory=(reports.relative_to(results).as_posix()
                                                         if reports.is_relative_to(results) else str(reports)),
                                              sha256=report_hashes)))
    return reports


def test_packager_rejects_a_verified_v5_run(package_paths):
    results, prepared, archive = package_paths
    write_package_records(results, prepared, "contvar_mf_window7_v5_suite")
    with pytest.raises(ValueError, match="Only an old/full"):
        package_run.main()
    assert not archive.exists()


@pytest.mark.parametrize("changed", ["plan.json", "summary.json", "final_qa.json", "manifest.json"])
def test_packager_rejects_unbound_records(package_paths, changed):
    results, prepared, archive = package_paths
    write_package_records(results, prepared)
    if changed == "final_qa.json":
        write_json(results / changed, {"passed": True, "checked_models": 48})
    else:
        path = (prepared if changed == "manifest.json" else results) / changed
        path.write_bytes(path.read_bytes() + b"\n")
    error = "Prepared manifest SHA-256" if changed == "manifest.json" else "QA record does not match"
    with pytest.raises(ValueError, match=error):
        package_run.main()
    assert not archive.exists()


@pytest.mark.parametrize("location", ["default", "external", "nested", "shared"])
def test_packager_exports_bound_old_full_records(package_paths, tmp_path, location):
    results, prepared, archive = package_paths
    locations = {"default": results / "reports", "external": tmp_path / "review",
                 "nested": results / "review", "shared": results}
    reports = write_package_records(results, prepared, reports=locations[location])
    if location != "default":
        stale = results / "reports" / "stale.pdf"
        stale.parent.mkdir()
        stale.write_bytes(b"Report from a different run")
    (reports / "unverified.csv").touch()
    (prepared / "features_window7.h5").touch()
    package_run.main()

    with ZipFile(archive) as z:
        assert z.testzip() is None
        for name in ("plan.json", "summary.json", "final_qa.json", "selection_before_test.json", "baselines.json"):
            assert z.read(f"data/decoder/results/seed42/{name}") == (results / name).read_bytes()
        assert "data/decoder/results/seed42/review/unverified.csv" not in z.namelist()
        assert "data/decoder/results/seed42/unverified.csv" not in z.namelist()
        assert z.read("data/decoder/prepared/manifest.json") == (prepared / "manifest.json").read_bytes()
        assert "data/decoder/prepared/features_window7.h5" not in z.namelist()
        for path in (*results.rglob("best.pt"), *prepared.rglob("*.tsv")):
            assert z.read(path.relative_to(tmp_path).as_posix()) == path.read_bytes()
        qa = json.loads((results / "final_qa.json").read_bytes())
        plan = json.loads((results / "plan.json").read_bytes())
        prefix = "data/decoder/results/seed42/"
        for name, digest in qa["run_artifact_sha256"].items():
            assert sha256(z.read(f"{prefix}{name}")).hexdigest() == digest
        for name, digest in plan["provenance"]["source_code_sha256"].items():
            assert sha256(z.read(f"{prefix}code_snapshot/{name}")).hexdigest() == digest
        assert len(z.namelist()) == len(set(z.namelist()))
        prefix += "reports/"
        names = ("report_provenance.json", "ContVAR_MF_Window7_Rapor.pdf", "tum_deneyler.csv", "figures/overview.png")
        assert sorted(name for name in z.namelist() if name.startswith(prefix)) == sorted(prefix + name for name in names)
        for name in names:
            assert z.read(prefix + name) == (reports / name).read_bytes()


@pytest.mark.parametrize("artifact", ["checkpoint", "table", "test_predictions.tsv", "baselines.json",
                                    "code_snapshot/model.py", "config.json", "history.json"])
@pytest.mark.parametrize("changed", ["modified", "missing"])
def test_packager_preserves_previous_zip_if_required_input_changed(package_paths, artifact, changed):
    results, prepared, archive = package_paths
    write_package_records(results, prepared)
    package_run.main()
    original = archive.read_bytes()
    folder = results / run_conditions()[0]["name"]
    paths = {"checkpoint": folder / "best.pt", "table": prepared / "old/easy_test.tsv",
             BASELINES_FILE: results / BASELINES_FILE, "code_snapshot/model.py": results / "code_snapshot/model.py"}
    path = paths.get(artifact, folder / artifact)
    if changed == "modified":
        path.write_bytes(path.read_bytes() + b"\n")
        error = ValueError
    else:
        path.unlink()
        error = FileNotFoundError
    with pytest.raises(error, match=path.name):
        package_run.main()
    assert archive.read_bytes() == original
    assert list(archive.parent.iterdir()) == [archive]


@pytest.mark.parametrize("incomplete", ["missing_field", "missing_prediction"])
def test_packager_requires_complete_run_artifact_hashes(package_paths, incomplete):
    results, prepared, archive = package_paths
    write_package_records(results, prepared)
    qa_path = results / "final_qa.json"
    qa = json.loads(qa_path.read_bytes())
    if incomplete == "missing_field":
        del qa["run_artifact_sha256"]
    else:
        del qa["run_artifact_sha256"][f"{run_conditions()[0]['name']}/test_predictions.tsv"]
    write_json(qa_path, qa)

    with pytest.raises(ValueError, match="incomplete run artifact inventory"):
        package_run.main()
    assert not archive.exists()


@pytest.mark.parametrize("changed", ["selection_lock", "checkpoint_and_lock", "qa_without_lock_hash"])
def test_packager_requires_qa_bound_selection_lock(package_paths, changed):
    results, prepared, archive = package_paths
    write_package_records(results, prepared)
    path = results / "selection_before_test.json"
    if changed == "checkpoint_and_lock":
        lock = json.loads(path.read_bytes())
        name = next(iter(lock["checkpoints"]))
        checkpoint = results / name / "best.pt"
        checkpoint.write_bytes(b"Replacement checkpoint")
        lock["checkpoints"][name]["checkpoint_sha256"] = sha256_file(checkpoint)
        write_json(path, lock)
    elif changed == "selection_lock":
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        qa_path = results / "final_qa.json"
        qa = json.loads(qa_path.read_bytes())
        del qa["selection_lock_sha256"]
        write_json(qa_path, qa)
    with pytest.raises(ValueError, match="QA record does not match the selection lock"):
        package_run.main()
    assert not archive.exists()


@pytest.mark.parametrize("changed", ["modified", "missing"])
def test_packager_preserves_previous_zip_if_verified_report_changed(package_paths, changed):
    results, prepared, archive = package_paths
    reports = write_package_records(results, prepared)
    package_run.main()
    original = archive.read_bytes()
    pdf = reports / "ContVAR_MF_Window7_Rapor.pdf"

    if changed == "modified":
        pdf.write_bytes(b"Different report")
        error = ValueError
    else:
        pdf.unlink()
        error = FileNotFoundError
    with pytest.raises(error, match=pdf.name):
        package_run.main()
    assert archive.read_bytes() == original
    assert list(archive.parent.iterdir()) == [archive]


def test_packager_requires_report_hashes_in_qa(package_paths):
    results, prepared, archive = package_paths
    write_package_records(results, prepared)
    qa_path = results / "final_qa.json"
    qa = json.loads(qa_path.read_bytes())
    del qa["report_artifacts"]
    write_json(qa_path, qa)

    with pytest.raises(ValueError, match="Rerun decoder.contvar_mf.verify_run"):
        package_run.main()
    assert not archive.exists()


def test_packager_accepts_the_verified_copy_in_a_restored_archive_layout(package_paths, tmp_path):
    results, prepared, archive = package_paths
    reports = write_package_records(results, prepared)
    qa_path = results / "final_qa.json"
    qa = json.loads(qa_path.read_bytes())
    qa["report_artifacts"]["directory"] = str(tmp_path / "missing-original-location")
    write_json(qa_path, qa)
    package_run.main()
    with ZipFile(archive) as z:
        name = "ContVAR_MF_Window7_Rapor.pdf"
        assert z.read(f"data/decoder/results/seed42/reports/{name}") == (reports / name).read_bytes()


@pytest.mark.parametrize("custom_ontology", [False, True])
def test_package_restores_matching_ontology_and_sidecar(package_paths, tmp_path, monkeypatch, custom_ontology):
    results, prepared, archive = package_paths
    ontology = tmp_path / "custom/go-release.json" if custom_ontology else package_run.ONTOLOGY_PATH
    write_json(ontology, {"graphs": [{"id": "test ontology", "nodes": []}]})
    source_path = ontology.with_suffix(".source.json")
    write_json(source_path, {"sha256": sha256_file(ontology), "source_url": "synthetic"})
    write_package_records(results, prepared, ontology=ontology)
    package_run.main(ontology if custom_ontology else None)

    restored = tmp_path / "restored/data/decoder/ontology/go-basic.json"
    restored.parent.mkdir(parents=True)
    with ZipFile(archive) as z:
        for input_path, output_path in ((ontology, restored), (source_path, restored.with_suffix(".source.json"))):
            content = z.read(f"data/decoder/ontology/{output_path.name}")
            assert content == input_path.read_bytes()
            output_path.write_bytes(content)
    monkeypatch.setattr(prepare, "ONTOLOGY_PATH", restored)
    monkeypatch.setattr(prepare, "DECODER_ROOT", tmp_path / "restored/decoder")
    output = tmp_path / "restored-preparation"
    with pytest.raises(FileNotFoundError, match="go_terms_embeddings_anc2vec"):
        prepare.prepare(tmp_path / "inputs", output, restored)
    assert json.loads((output / "ontology_provenance.json").read_bytes())["sha256"] == sha256_file(ontology)


def test_package_archives_default_ontology_source_record(package_paths):
    results, prepared, archive = package_paths
    ontology = package_run.ONTOLOGY_PATH
    ontology.with_suffix(".source.json").unlink()
    source = package_run.DECODER_ROOT / "ontology/go-basic.source.json"
    write_json(source, {"sha256": sha256_file(ontology)})
    write_package_records(results, prepared)
    package_run.main()
    with ZipFile(archive) as z:
        assert z.read("data/decoder/ontology/go-basic.source.json") == source.read_bytes()


@pytest.mark.parametrize("changed", ["ontology", "sidecar"])
def test_packager_rejects_ontology_or_source_from_another_preparation(package_paths, changed):
    results, prepared, archive = package_paths
    write_package_records(results, prepared)
    ontology = package_run.ONTOLOGY_PATH
    if changed == "ontology":
        write_json(ontology, {"version": "different"})
    else:
        write_json(ontology.with_suffix(".source.json"), {"sha256": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256 disagrees"):
        package_run.main()
    assert not archive.exists()


@pytest.mark.parametrize("source_kind", ["custom", "default_sidecar", "default_fallback"])
def test_prepare_rejects_wrong_ontology_sha256(tmp_path, monkeypatch, source_kind):
    ontology = tmp_path / "go-basic.json"
    write_json(ontology, {"graphs": [{"nodes": []}]})
    source = ontology.with_suffix(".source.json")
    if source_kind != "custom":
        monkeypatch.setattr(prepare, "ONTOLOGY_PATH", ontology)
    if source_kind == "default_fallback":
        decoder_root = tmp_path / "decoder"
        monkeypatch.setattr(prepare, "DECODER_ROOT", decoder_root)
        source = decoder_root / "ontology/go-basic.source.json"
    write_json(source, {"sha256": "0" * 64})
    output = tmp_path / "prepared"

    with pytest.raises(ValueError, match="Ontology SHA-256 does not match"):
        prepare.prepare(tmp_path / "inputs", output, ontology)
    assert not output.exists()


def test_prepare_preserves_measured_ontology_metadata(tmp_path):
    ontology = tmp_path / "other.json"
    write_json(ontology, {"graphs": [{"id": "actual-graph", "meta": {"version": "actual"}, "nodes": []}]})
    digest = sha256_file(ontology)
    write_json(ontology.with_suffix(".source.json"), {"sha256": digest.upper(), "version": "sidecar"})
    output = tmp_path / "prepared"
    with pytest.raises(FileNotFoundError, match="go_terms_embeddings_anc2vec"):
        prepare.prepare(tmp_path / "inputs", output, ontology)
    provenance = json.loads((output / "ontology_provenance.json").read_bytes())
    assert provenance == {"graph_id": "actual-graph", "version": "actual", "sha256": digest}
