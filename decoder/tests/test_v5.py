from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from decoder.contvar_mf import refresh_v5_qa
from decoder.contvar_mf.data import PairDataset
from decoder.contvar_mf.util import PACKAGE_ROOT, write_json
from decoder.contvar_mf.v5 import FEATURE_KEYS, select_rows


def test_v5_preserves_combination_and_all_explicit_feature_keys():
    keys = {column: f"repaired_{column}" for column in FEATURE_KEYS}
    combo = dict(sample_id="hard:test:0", family="hard", split="test", protein_id="P1", snp="A1G",
                 mutations="A1G;C2D", n_mutations="2", variant_key="P1_A1G;C2D", matched_go_id="GO:0000001",
                 label="LOF", label_idx="0", is_combinatorial="True", augmented="False",
                 match_source="goa_candidate", wt_status="ok", **keys)
    rows = [
        combo,
        dict(combo, sample_id="hard:test:1", label="GOF", label_idx="1"),
        dict(combo, sample_id="hard:test:2", augmented="True", match_source="broad_neutral_broadcast"),
    ]
    frame, report = select_rows(pd.DataFrame(rows), "hard", "test",
                                {"GO:0000001": {"namespace": "molecular_function"}})
    assert frame.label.tolist() == ["LOF", "GOF"]
    assert frame.mutations.tolist() == ["A1G;C2D"] * 2
    assert frame.is_combinatorial.tolist() == [True, True]
    assert frame[FEATURE_KEYS].iloc[0].to_dict() == keys
    assert report["evaluation_augmentation"] == 1
    store = SimpleNamespace(
        allow_combinatorial=True,
        go=SimpleNamespace(lookup=lambda ids: torch.ones(len(ids), 200)),
        maps={scale: {keys[f"wt_{scale}_key"]: 0, keys[f"var_{scale}_key"]: 1}
              for scale in ("global", "mut", "window")},
        global_vectors=torch.stack([torch.zeros(1280), torch.ones(1280)]),
        mut_vectors=torch.stack([torch.zeros(1280), torch.ones(1280)]),
        window_tokens=torch.stack([torch.zeros(7, 1280), torch.ones(7, 1280)]),
        window_masks=torch.ones(2, 7, dtype=torch.bool),
    )
    sample = PairDataset(None, store, "esim", frame)[0]
    assert sample["wt_window"].eq(0).all()
    assert sample["var_window"].eq(1).all()
    store.allow_combinatorial = False
    with pytest.raises(ValueError, match="Combinatorial records"):
        PairDataset(None, store, "esim", frame)


@pytest.mark.parametrize(("changed", "error", "legacy_suite"), [
    ("offline_run.py", "Source SHA-256 disagrees.*offline_run.py", False),
    ("model.py", "Source SHA-256 disagrees.*model.py", False),
    ("manifest.json", "Prepared manifest SHA-256 disagrees", False),
    pytest.param("manifest.json", "Prepared manifest SHA-256 disagrees", True,
                 id="legacy-suite-without-parse-seed"),
])
def test_refresh_v5_qa_retains_legacy_record_on_verification_failure(tmp_path, changed, error, legacy_suite):
    results = tmp_path / "run"
    snapshot = results / "code_snapshot"
    snapshot.mkdir(parents=True)
    hashes = {}
    for name in refresh_v5_qa.V5_SNAPSHOT_FILES:
        content = (PACKAGE_ROOT / name).read_bytes()
        if legacy_suite and name == "suite.py":
            content = (b"def verify_preparation(prepared):\n"
                       b"    raise AssertionError('Expected the manifest hash check first')\n")
        (snapshot / name).write_bytes(content)
        hashes[name] = sha256(content).hexdigest()
    runner = tmp_path / "offline_run.py"
    runner.write_bytes(b"raise RuntimeError('The pinned runner must not execute')\n")
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    manifest = prepared / "manifest.json"
    manifest.write_bytes(b"{}")
    plan = dict(format="contvar_mf_window7_v5_suite", device="cpu", settings={"seed": 42},
                provenance=dict(source_code_sha256=hashes,
                                offline_runner_sha256=sha256(runner.read_bytes()).hexdigest(),
                                prepared_manifest_sha256=sha256(manifest.read_bytes()).hexdigest()))
    write_json(results / "plan.json", plan)
    write_json(results / "summary.json", {"plan": plan})
    qa_path = results / "final_qa.json"
    write_json(qa_path, {"passed": True, "checked_models": 48, "seed": 42})
    old_qa = qa_path.read_bytes()
    paths = {"offline_run.py": runner, "model.py": snapshot / "model.py", "manifest.json": manifest}
    path = paths[changed]
    path.write_bytes(path.read_bytes() + b"\n")

    with pytest.raises(ValueError, match=error):
        refresh_v5_qa.refresh_v5_qa(results, prepared, tmp_path / "v5_bundle", runner)

    assert qa_path.read_bytes() == old_qa
    assert not list(results.glob("final_qa.json.*.tmp"))
