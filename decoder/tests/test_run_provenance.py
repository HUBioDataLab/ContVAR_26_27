"""Reject records from a different prepared dataset or packaging run."""
import json
import sys
from zipfile import ZipFile

import pytest

from decoder import package_run
from decoder.contvar_mf import prepare, verify_run
from decoder.contvar_mf.util import sha256_file, write_json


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
    monkeypatch.setattr(package_run, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(package_run, "DECODER_ROOT", decoder_root)
    monkeypatch.setattr(package_run, "PACKAGE_ROOT", package_root)
    monkeypatch.setattr(package_run, "OUTPUT_ROOT", output)
    monkeypatch.setattr(package_run, "DEFAULT_RESULTS", results)
    monkeypatch.setattr(package_run, "PREPARED_ROOT", prepared)
    monkeypatch.setattr(package_run, "ONTOLOGY_PATH", ontology)
    return results, prepared, archive


def write_package_records(results, prepared, run_format="contvar_mf_window7_suite_v1"):
    manifest = prepared / "manifest.json"
    plan_path = results / "plan.json"
    summary = results / "summary.json"
    qa = results / "final_qa.json"
    write_json(manifest, {"ontology": {"version": "original"}})
    plan = dict(format=run_format, provenance={"prepared_manifest_sha256": sha256_file(manifest)})
    write_json(plan_path, plan)
    write_json(summary, {"plan": plan})
    write_json(qa, dict(passed=True, checked_models=48, run_format=run_format,
                        plan_sha256=sha256_file(plan_path), summary_sha256=sha256_file(summary),
                        prepared_manifest_sha256=sha256_file(manifest)))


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


def test_packager_exports_bound_old_full_records(package_paths):
    results, prepared, archive = package_paths
    write_package_records(results, prepared)
    (prepared / "features_window7.h5").touch()
    package_run.main()

    with ZipFile(archive) as z:
        assert z.testzip() is None
        for name in ("plan.json", "summary.json", "final_qa.json"):
            assert z.read(f"data/decoder/results/seed42/{name}") == (results / name).read_bytes()
        assert z.read("data/decoder/prepared/manifest.json") == (prepared / "manifest.json").read_bytes()
        assert "data/decoder/prepared/features_window7.h5" not in z.namelist()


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
