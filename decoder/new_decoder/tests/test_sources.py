"""Several frozen ESM sources as extra tokens: loading, preparation, training, prediction."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import h5py
import pytest
import torch

from decoder.new_decoder.config import (
    DEFAULT_PREPARED_DIR,
    REPO_ROOT,
    DataPaths,
    parse_sources,
    prepared_dir,
    scale_specs,
)
from decoder.new_decoder.data import FeatureStore, PairDataset, require_prepared_sources
from decoder.new_decoder.model import PairedGODecoder, load_decoder
from decoder.new_decoder.prepare import prepare
from decoder.new_decoder.prepare_all import prepare_all

BOTH = ("phase1", "raw")
SMALL = ("--width", "8", "--attention-heads", "2", "--threads", "1")


def run_command(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", *arguments],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        timeout=120,
        check=True,
    )


def test_source_selection_is_validated_and_canonical():
    assert parse_sources("raw,phase1") == ("phase1", "raw")
    assert parse_sources(["phase0", "raw"]) == ("phase0", "raw")
    for bad in ("", "phase2", "raw,raw", "phase1,,raw"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_sources(bad)


def test_default_scales_keep_the_historical_names_and_order():
    assert list(scale_specs(("phase1",))) == ["mut", "global"]
    assert scale_specs(BOTH) == {
        "mut": ("mut", "phase1"),
        "global": ("global", "phase1"),
        "mut_raw": ("mut", "raw"),
        "global_raw": ("global", "raw"),
    }
    assert prepared_dir(("phase1",)) == DEFAULT_PREPARED_DIR
    assert prepared_dir(("raw", "phase1")).name == "new_decoder_phase1+raw"
    paths = DataPaths(REPO_ROOT / "data")
    assert paths.global_h5 == paths.h5("phase1", "global")
    assert paths.h5("phase0", "mut").name == "phase3_seq_phase0_local.h5"


def test_each_scale_is_read_from_its_own_source_file(native_data, source_shifts):
    with FeatureStore(native_data["root"], ("phase1", "phase0", "raw")) as store:
        for level in ("mut", "global"):
            key = "P_easy_train_0_1" if level == "mut" else "P_easy_train_0"
            base = store.vector(level, key)
            suffixed = {s: store.vector(f"{level}_{s}", key) for s in ("phase0", "raw")}
            for source, shift in source_shifts.items():
                torch.testing.assert_close(suffixed[source], base + shift)
        with pytest.raises(ValueError, match="Unsupported pooled scale"):
            FeatureStore(native_data["root"]).vector("global_raw", "P_easy_train_0")


def test_pair_dataset_returns_every_scale_for_both_sides(native_data, tmp_path, source_shifts):
    prepared = tmp_path / "prepared"
    manifest = prepare_all(native_data["source"], native_data["root"], prepared, BOTH)
    assert manifest["sources"] == ["phase1", "raw"]
    audit = json.loads((prepared / "multiclass/audit.json").read_text())
    assert audit["sources"] == ["phase1", "raw"]
    assert set(audit["feature_sha256"]) == {"global", "local", "global@raw", "local@raw"}
    with FeatureStore(native_data["root"], BOTH) as store:
        dataset = PairDataset(
            prepared / "multiclass/hard_train.tsv", store, head="multiclass", sources=BOTH
        )
        item = dataset[0]
        for side in ("wt", "var"):
            assert list(item[side]) == ["mut", "global", "mut_raw", "global_raw"]
            for level in ("mut", "global"):
                torch.testing.assert_close(
                    item[side][f"{level}_raw"], item[side][level] + source_shifts["raw"]
                )
        store.preload([dataset])
        assert {scale for scale, _ in store.memory} == set(store.specs)


def test_row_missing_from_any_selected_source_is_excluded_not_filled(native_data, tmp_path):
    with h5py.File(native_data["root"] / "embeddings/phase3_seq_raw_global.h5", "a") as handle:
        del handle["P_hard_train_0_A1G"]
    default = prepare(native_data["source"], native_data["root"], tmp_path / "default")
    assert default["families"]["hard"]["splits"]["train"]["ready"] == 5
    both = prepare(native_data["source"], native_data["root"], tmp_path / "both", sources=BOTH)
    train = both["families"]["hard"]["splits"]["train"]
    assert train["ready"] == 3
    assert train["excluded"]["missing_or_invalid_embedding:var_global_key@raw"] == 2


def test_prepared_cohort_must_cover_the_requested_sources(native_data, tmp_path):
    prepared = tmp_path / "prepared"
    prepare_all(native_data["source"], native_data["root"], prepared, BOTH)
    # A baseline on the intersection cohort uses a subset of the prepared sources.
    require_prepared_sources(prepared / "multiclass", ("phase1",))
    require_prepared_sources(prepared / "multiclass", BOTH)
    with pytest.raises(ValueError, match="missing"):
        require_prepared_sources(prepared / "multiclass", ("phase0", "raw"))


def test_four_scale_model_attends_over_four_tokens():
    scales = ("mut", "global", "mut_raw", "global_raw")
    model = PairedGODecoder(
        scale_dims={s: 6 for s in scales}, go_dim=5, width=8, heads=2, head="multiclass"
    ).eval()
    wt = {s: torch.randn(3, 6) for s in scales}
    var = {s: torch.randn(3, 6) for s in scales}
    out = model(wt, var, torch.randn(3, 5))
    assert out["attention"]["wt"].shape == (3, 4)
    torch.testing.assert_close(out["attention"]["var"].sum(dim=1), torch.ones(3))


def test_two_source_train_predict_and_suite_commands(native_data, tmp_path):
    prepared = tmp_path / "prepared"
    prepare_all(native_data["source"], native_data["root"], prepared, BOTH)
    common = ("--data-root", str(native_data["root"]), "--data-dir", str(prepared))
    trained = tmp_path / "trained"
    run_command(
        "decoder.new_decoder.train",
        *common,
        "--sources",
        "raw,phase1",
        "--family",
        "hard",
        "--smoke",
        *SMALL,
        "--out",
        str(trained),
    )
    model, checkpoint = load_decoder(trained / "best.pt")
    assert checkpoint["sources"] == ["phase1", "raw"]
    assert list(model.spec["scale_dims"]) == ["mut", "global", "mut_raw", "global_raw"]
    assert json.loads((trained / "config.json").read_text())["sources"] == ["phase1", "raw"]
    inferred = tmp_path / "inferred"
    run_command(
        "decoder.new_decoder.predict",
        str(trained / "best.pt"),
        *common,
        "--family",
        "hard",
        "--split",
        "val",
        "--out",
        str(inferred),
    )
    results = json.loads((trained / "results.json").read_text())
    assert json.loads((inferred / "metrics.json").read_text()) == results["val"]
    suite = tmp_path / "suite"
    run_command(
        "decoder.new_decoder.suite",
        *common,
        "--sources",
        "phase1,raw",
        "--smoke",
        *SMALL,
        "--out",
        str(suite),
    )
    summary = json.loads((suite / "summary.json").read_text())
    assert summary["distinct_training_runs"] == 12
    assert summary["plan"]["sources"] == ["phase1", "raw"]


@pytest.mark.parametrize(
    "sources,scales",
    [
        ("phase0,raw", ["mut_phase0", "global_phase0", "mut_raw", "global_raw"]),
        (
            "raw,phase0,phase1",
            ["mut", "global", "mut_phase0", "global_phase0", "mut_raw", "global_raw"],
        ),
    ],
)
def test_sources_without_phase1_and_three_sources_train_and_predict(
    native_data, tmp_path, sources, scales
):
    chosen = parse_sources(sources)
    prepared = tmp_path / "prepared"
    prepare_all(native_data["source"], native_data["root"], prepared, chosen)
    audit = json.loads((prepared / "multiclass/audit.json").read_text())
    assert audit["sources"] == list(chosen)
    common = ("--data-root", str(native_data["root"]), "--data-dir", str(prepared))
    trained = tmp_path / "trained"
    run_command(
        "decoder.new_decoder.train",
        *common,
        "--sources",
        sources,
        "--family",
        "hard",
        "--smoke",
        *SMALL,
        "--out",
        str(trained),
    )
    model, checkpoint = load_decoder(trained / "best.pt")
    assert list(model.spec["scale_dims"]) == scales
    inferred = tmp_path / "inferred"
    run_command(
        "decoder.new_decoder.predict",
        str(trained / "best.pt"),
        *common,
        "--family",
        "hard",
        "--out",
        str(inferred),
    )
    results = json.loads((trained / "results.json").read_text())
    assert json.loads((inferred / "metrics.json").read_text()) == results["val"]


def test_single_source_baseline_runs_on_the_intersection_cohort(native_data, tmp_path):
    prepared = tmp_path / "prepared"
    prepare_all(native_data["source"], native_data["root"], prepared, BOTH)
    out = tmp_path / "baseline"
    run_command(
        "decoder.new_decoder.train",
        "--data-root",
        str(native_data["root"]),
        "--data-dir",
        str(prepared),
        "--family",
        "hard",
        "--smoke",
        *SMALL,
        "--out",
        str(out),
    )
    model, checkpoint = load_decoder(out / "best.pt")
    assert checkpoint["sources"] == ["phase1"]
    assert list(model.spec["scale_dims"]) == ["mut", "global"]
    # Checkpoints written before multi-source support carry no `sources`.
    del checkpoint["sources"]
    torch.save(checkpoint, tmp_path / "legacy.pt")
    inferred = tmp_path / "legacy_metrics"
    run_command(
        "decoder.new_decoder.predict",
        str(tmp_path / "legacy.pt"),
        "--data-root",
        str(native_data["root"]),
        "--data-dir",
        str(prepared),
        "--family",
        "hard",
        "--out",
        str(inferred),
    )
    results = json.loads((out / "results.json").read_text())
    assert json.loads((inferred / "metrics.json").read_text()) == results["val"]


def test_unknown_source_fails_before_artifact_creation(tmp_path):
    destination = tmp_path / "invalid"
    with pytest.raises(subprocess.CalledProcessError):
        run_command("decoder.new_decoder.train", "--sources", "phase2", "--out", str(destination))
    assert not destination.exists()
