"""Package the verified default old/full run without raw embeddings or its feature cache."""
import json
import zipfile

from .contvar_mf.util import (DECODER_ROOT, DEFAULT_RESULTS, ONTOLOGY_PATH, OUTPUT_ROOT,
                              PACKAGE_ROOT, PREPARED_ROOT, REPO_ROOT)


def main():
    qa = json.loads((DEFAULT_RESULTS / "final_qa.json").read_text(encoding="utf-8"))
    if not qa["passed"] or qa["checked_models"] != 48:
        raise RuntimeError("Complete verified old/full run required")

    folders = (PACKAGE_ROOT, DECODER_ROOT / "tests", DECODER_ROOT / "ontology",
               DEFAULT_RESULTS, PREPARED_ROOT, OUTPUT_ROOT / "verification", OUTPUT_ROOT / "logs")
    included = [DECODER_ROOT / name for name in ("README.md", "run_all.ps1", "offline_run.py",
                                                  "package_run.py", "requirements.txt")]
    included.append(ONTOLOGY_PATH)
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or {"__pycache__", ".pytest_cache"}.intersection(path.parts):
                continue
            if path.suffix in {".h5", ".partial"} or path.name == "last.pt":
                continue
            included.append(path)

    archive = OUTPUT_ROOT / "deliverables/ContVAR_MF_Window7_Code_Results.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in included:
            z.write(path, path.relative_to(REPO_ROOT))
    print(json.dumps(dict(archive=str(archive), bytes=archive.stat().st_size, files=len(included)),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
