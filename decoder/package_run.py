"""Package the verified default old/full run without raw embeddings or its feature cache."""
import argparse
import json
import zipfile
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

from .contvar_mf.util import (DECODER_ROOT, DEFAULT_RESULTS, ONTOLOGY_PATH, OUTPUT_ROOT,
                              PACKAGE_ROOT, PREPARED_ROOT, REPO_ROOT)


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
    return records, qa, json.loads(manifest_bytes)["ontology"]["sha256"]


def verified_report_files(qa, destination):
    artifacts = qa.get("report_artifacts")
    if not artifacts or not artifacts.get("sha256"):
        raise ValueError("QA record has no report hashes. Rerun decoder.contvar_mf.verify_run.")
    directory = DEFAULT_RESULTS / artifacts["directory"]
    if not directory.is_dir():
        # Restored packages place the same verified report tree at the default location.
        directory = destination

    entries = {}
    for name, digest in artifacts["sha256"].items():
        relative = PurePosixPath(name)
        if (not relative.parts or relative.is_absolute() or relative.as_posix() != name
                or ".." in relative.parts or "\\" in name or ":" in name):
            raise ValueError(f"Invalid verified report path: {name}")
        entries[destination / relative] = (directory / relative, digest)
    return entries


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
    content = source.read_bytes()
    if sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"File SHA-256 disagrees with the verified run: {source}")
    archive.writestr(destination.relative_to(REPO_ROOT).as_posix(), content)


def main(ontology=None):
    records, qa, ontology_sha256 = read_verified_records()
    report_destination = DEFAULT_RESULTS / "reports"
    reports = verified_report_files(qa, report_destination)
    report_sources = {source for source, _ in reports.values()}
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
            if path.is_relative_to(report_destination) or path in report_sources:
                continue
            if path in records or path.suffix in {".h5", ".partial"} or path.name == "last.pt":
                continue
            included.append(path)

    archive = OUTPUT_ROOT / "deliverables/ContVAR_MF_Window7_Code_Results.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=archive.parent, prefix=archive.stem, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for destination, (source, digest) in reports.items():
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
                          files=len(included) + len(reports) + 2),
                     ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ontology", type=Path, help="Ontology JSON used to prepare this run")
    main(parser.parse_args().ontology)
