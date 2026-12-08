"""Package the verified default old/full run without raw embeddings or its feature cache."""
import argparse
import json
import zipfile
from hashlib import sha256
from itertools import product
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

from .contvar_mf.qa_records import BASELINES_FILE, MODEL_QA_FILES, source_hashes
from .contvar_mf.util import (DECODER_ROOT, DEFAULT_RESULTS, ONTOLOGY_PATH, OUTPUT_ROOT,
                              PACKAGE_ROOT, PREPARED_ROOT, REPO_ROOT, run_conditions)


def read_verified_records():
    plan_path = DEFAULT_RESULTS / "plan.json"
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    if plan.get("format") != "contvar_mf_window7_suite_v1":
        raise ValueError(f"Only an old/full window-7 plan can be packaged: {plan_path}")
    qa_path = DEFAULT_RESULTS / "final_qa.json"
    qa_bytes = qa_path.read_bytes()
    qa = json.loads(qa_bytes)
    if qa.get("passed") is not True or qa.get("checked_models") != 48:
        raise RuntimeError("Complete verified old/full run required")
    manifest_path = PREPARED_ROOT / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = sha256(manifest_bytes).hexdigest()
    if manifest_sha256 != plan["provenance"]["prepared_manifest_sha256"]:
        raise ValueError(f"Prepared manifest SHA-256 disagrees with the pinned plan: {manifest_path}")

    summary_path = DEFAULT_RESULTS / "summary.json"
    summary_bytes = summary_path.read_bytes()
    expected = dict(run_format=plan["format"], plan_sha256=sha256(plan_bytes).hexdigest(),
                    summary_sha256=sha256(summary_bytes).hexdigest(),
                    prepared_manifest_sha256=manifest_sha256)
    if any(qa.get(key) != value for key, value in expected.items()):
        raise ValueError(f"QA record does not match this run. Rerun decoder.contvar_mf.verify_run: {qa_path}")
    records = {plan_path: plan_bytes, summary_path: summary_bytes,
               manifest_path: manifest_bytes, qa_path: qa_bytes}
    return records, qa, plan, json.loads(manifest_bytes)


def verified_run_files(qa, plan, manifest):
    lock_path = DEFAULT_RESULTS / "selection_before_test.json"
    lock_bytes = lock_path.read_bytes()
    lock_hash = sha256(lock_bytes).hexdigest()
    if qa.get("selection_lock_sha256") != lock_hash:
        raise ValueError(f"QA record does not match the selection lock. "
                         f"Rerun decoder.contvar_mf.verify_run: {lock_path}")

    checkpoints = json.loads(lock_bytes)["checkpoints"]
    names = {condition["name"] for condition in run_conditions()}
    if (len(plan["conditions"]) != len(names) or {condition["name"] for condition in plan["conditions"]} != names
            or checkpoints.keys() != names):
        raise ValueError(f"Incomplete old/full checkpoint inventory: {lock_path}")

    expected = {BASELINES_FILE, *(f"{name}/{file}" for name in names for file in MODEL_QA_FILES)}
    run_hashes = qa.get("run_artifact_sha256")
    if not isinstance(run_hashes, dict) or run_hashes.keys() != expected:
        raise ValueError("QA record has an incomplete run artifact inventory. Rerun decoder.contvar_mf.verify_run.")

    hashes = {lock_path: lock_hash}
    for name in sorted(names):
        hashes[DEFAULT_RESULTS / name / "best.pt"] = checkpoints[name]["checkpoint_sha256"]
    hashes.update({DEFAULT_RESULTS / name: run_hashes[name] for name in sorted(expected)})
    hashes.update({DEFAULT_RESULTS / "code_snapshot" / name: digest for name, digest in source_hashes(plan).items()})
    for cohort, family, split in product(("old", "full"), ("easy", "hard"), ("train", "val", "test")):
        key = f"{cohort}/{family}/{split}"
        digest = manifest["tables"].get(key, {}).get("sha256")
        if not digest:
            raise ValueError(f"Prepared manifest is missing a required table hash: {key}")
        hashes[PREPARED_ROOT / cohort / f"{family}_{split}.tsv"] = digest
    return hashes


def verified_report_files(qa, destination):
    artifacts = qa.get("report_artifacts")
    if not artifacts or not artifacts.get("sha256"):
        raise ValueError("QA record has no report hashes. Rerun decoder.contvar_mf.verify_run.")
    directory = (DEFAULT_RESULTS / artifacts["directory"]).resolve()
    hashes = {}
    for name, digest in artifacts["sha256"].items():
        relative = PurePosixPath(name)
        if (not relative.parts or relative.is_absolute() or relative.as_posix() != name
                or ".." in relative.parts or "\\" in name or ":" in name):
            raise ValueError(f"Invalid verified report path: {name}")
        hashes[relative] = digest

    # Restored packages place verified reports at the default location.
    source = directory if any((directory / name).is_file() for name in hashes) else destination
    return directory, {destination / name: (source / name, digest) for name, digest in hashes.items()}


def run_output_files(plan):
    # A report directory can coincide with result folders. Keep the suite's own outputs there.
    paths = {DEFAULT_RESULTS / name for name in ("common_scope_comparisons.csv", "training_progress.json")}
    for condition in plan["conditions"]:
        folder = DEFAULT_RESULTS / condition["name"]
        paths.update(folder / name for name in
                     ("fit_results.json", "results.json", "val_predictions.tsv", "common_test_predictions.tsv"))
    return paths


def read_ontology_source(ontology, ontology_sha256):
    source_path = ontology.with_suffix(".source.json")
    if not source_path.is_file() and ontology.resolve() == ONTOLOGY_PATH.resolve():
        source_path = DECODER_ROOT / "ontology/go-basic.source.json"
    source = source_path.read_bytes()
    recorded_hash = json.loads(source).get("sha256")
    if not isinstance(recorded_hash, str) or recorded_hash.lower() != ontology_sha256:
        raise ValueError(f"Ontology source SHA-256 disagrees with the prepared manifest: {source_path}")
    return source


def write_verified_file(archive, destination, source, expected_sha256):
    member = zipfile.ZipInfo.from_file(source, destination.relative_to(REPO_ROOT).as_posix())
    member.compress_type = archive.compression
    digest = sha256()
    with source.open("rb") as stream, archive.open(member, "w") as entry:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            entry.write(chunk)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"File SHA-256 disagrees with the verified run: {source}")


def main(ontology=None):
    records, qa, plan, manifest = read_verified_records()
    ontology_sha256 = manifest["ontology"]["sha256"]
    verified = {path: (path, digest) for path, digest in verified_run_files(qa, plan, manifest).items()}
    report_destination = DEFAULT_RESULTS / "reports"
    report_directory, reports = verified_report_files(qa, report_destination)
    verified.update(reports)
    run_files = run_output_files(plan)
    ontology = Path(ontology) if ontology is not None else ONTOLOGY_PATH
    ontology_source = read_ontology_source(ontology, ontology_sha256)
    folders = (PACKAGE_ROOT, DECODER_ROOT / "tests", DECODER_ROOT / "ontology",
               DEFAULT_RESULTS, PREPARED_ROOT, OUTPUT_ROOT / "verification", OUTPUT_ROOT / "logs")
    included = [DECODER_ROOT / name for name in ("README.md", "run_all.ps1", "offline_run.py",
                                                  "package_run.py", "requirements.txt")]
    included.extend(records)
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or {"__pycache__", ".pytest_cache"}.intersection(path.parts):
                continue
            if path.is_relative_to(report_destination) or (
                    path.is_relative_to(report_directory) and path not in run_files):
                continue
            if path in records or path in verified or path.suffix in {".h5", ".partial"} or path.name == "last.pt":
                continue
            included.append(path)

    archive = OUTPUT_ROOT / "deliverables/ContVAR_MF_Window7_Code_Results.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=archive.parent, prefix=archive.stem, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for destination, (source, digest) in verified.items():
                write_verified_file(z, destination, source, digest)
            write_verified_file(z, ONTOLOGY_PATH, ontology, ontology_sha256)
            source_name = ONTOLOGY_PATH.with_suffix(".source.json").relative_to(REPO_ROOT).as_posix()
            z.writestr(source_name, ontology_source)
            for path in included:
                name = path.relative_to(REPO_ROOT).as_posix()
                if path in records:
                    z.writestr(name, records[path])
                else:
                    z.write(path, name)
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(dict(archive=str(archive), bytes=archive.stat().st_size,
                      files=len(included) + len(verified) + 2),
                     ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ontology", type=Path, help="Ontology JSON used to prepare this run")
    main(parser.parse_args().ontology)
