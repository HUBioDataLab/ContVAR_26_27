"""Revalidate an archived V5 CPU run and atomically refresh its final QA record."""
import argparse
import json
import sys
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import ModuleType

from .qa_records import source_hashes, write_qa_record
from .util import PACKAGE_ROOT


V5_SNAPSHOT_FILES = {
    "model.py", "data.py", "train.py", "suite.py", "util.py", "go_embeddings.py", "v5.py", "prepare.py",
}


def copy_verified_source(source, destination, expected_sha256):
    content = source.read_bytes()
    if sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"Source SHA-256 disagrees with the archived plan: {source}")
    destination.write_bytes(content)


def refresh_v5_qa(results, prepared, v5_bundle, offline_runner):
    plan_path = results / "plan.json"
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    if plan.get("format") != "contvar_mf_window7_v5_suite" or plan.get("device") != "cpu":
        raise ValueError(f"Expected an archived V5 CPU plan: {plan_path}")
    hashes = source_hashes(plan)
    if hashes.keys() != V5_SNAPSHOT_FILES:
        raise ValueError(f"Expected the complete V5 source inventory: {plan_path}")

    args = argparse.Namespace(results=results, prepared=prepared, v5_bundle=v5_bundle,
                              seed=None, data=None, reports=None)
    with TemporaryDirectory(prefix="contvar-v5-qa-") as temporary:
        workspace = Path(temporary)
        sources = workspace / "contvar_mf"
        sources.mkdir()
        # Keep the original runner for the provenance check without executing its environment setup.
        copy_verified_source(offline_runner, workspace / "offline_run.py",
                             plan["provenance"]["offline_runner_sha256"])
        for name, digest in hashes.items():
            copy_verified_source(results / "code_snapshot" / name, sources / name, digest)
        for name in ("verify_run.py", "qa_records.py"):
            copyfile(PACKAGE_ROOT / name, sources / name)

        # A separate package resolves relative imports to the checked snapshot for this run.
        package = ModuleType(f"_contvar_v5_{workspace.name.rsplit('-', 1)[-1]}")
        package.__path__ = [str(sources)]
        sys.modules[package.__name__] = package
        try:
            verifier = import_module(f"{package.__name__}.verify_run")
            record = verifier.verify_results(args, plan_bytes=plan_bytes)
        finally:
            for name in tuple(sys.modules):
                if name == package.__name__ or name.startswith(package.__name__ + "."):
                    sys.modules.pop(name, None)

    write_qa_record(results / "final_qa.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Archived V5 run directory")
    parser.add_argument("--prepared", type=Path, required=True, help="Preparation pinned by the archived plan")
    parser.add_argument("--v5-bundle", type=Path, required=True, help="Original V5 ZIP and H5 bundle")
    parser.add_argument("--offline-runner", type=Path, required=True, help="Original offline_run.py with the pinned SHA-256")
    args = parser.parse_args()
    result = refresh_v5_qa(args.results, args.prepared, args.v5_bundle, args.offline_runner)
    print(json.dumps(dict(seed=result["seed"], checked_models=result["checked_models"],
                          qa=str(args.results / "final_qa.json")), ensure_ascii=False))


if __name__ == "__main__":
    main()
