"""Package the verified default old/full run without raw embeddings or its feature cache."""
import json
import zipfile
from hashlib import sha256
from pathlib import Path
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
    return {plan_path: plan_bytes, summary_path: summary_bytes,
            manifest_path: manifest_bytes, qa_path: qa_bytes}


def main():
    records = read_verified_records()
    folders = (PACKAGE_ROOT, DECODER_ROOT / "tests", DECODER_ROOT / "ontology",
               DEFAULT_RESULTS, PREPARED_ROOT, OUTPUT_ROOT / "verification", OUTPUT_ROOT / "logs")
    included = [DECODER_ROOT / name for name in ("README.md", "run_all.ps1", "offline_run.py",
                                                  "package_run.py", "requirements.txt")]
    included.extend((ONTOLOGY_PATH, *records))
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or {"__pycache__", ".pytest_cache"}.intersection(path.parts):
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
            for path in included:
                name = path.relative_to(REPO_ROOT).as_posix()
                if path in records:
                    z.writestr(name, records[path])
                else:
                    z.write(path, name)
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(dict(archive=str(archive), bytes=archive.stat().st_size, files=len(included)),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
