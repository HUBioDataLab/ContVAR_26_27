"""File inventory and publication for decoder QA records."""
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


BASELINES_FILE = "baselines.json"
MODEL_QA_FILES = ("config.json", "history.json", "test_predictions.tsv")


def source_hashes(plan):
    hashes = plan["provenance"]["source_code_sha256"]
    if (not isinstance(hashes, dict) or not hashes
            or any(re.fullmatch(r"[a-z][a-z0-9_]*\.py", name) is None for name in hashes)):
        raise ValueError("Invalid source snapshot inventory in the plan")
    return hashes


def write_qa_record(path, record):
    content = (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    stream = NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
