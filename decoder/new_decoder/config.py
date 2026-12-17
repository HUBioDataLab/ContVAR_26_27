"""Repository-local defaults and the frozen-feature input contract.

Large inputs remain in the repository's existing ``data/`` directory. The
legacy ``data/go/`` location is supported for the original encoder package.
No paths depend on the shell's current working directory.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DECODER_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = REPO_ROOT / "data"
DEFAULT_SOURCE_DIR = DEFAULT_DATA_ROOT / "splits"
DEFAULT_PREPARED_DIR = DEFAULT_DATA_ROOT / "prepared" / "new_decoder"
DEFAULT_RUNS_DIR = DECODER_ROOT / "runs"
LABELS = ("LOF", "GOF", "NEUTRAL")
FAMILIES = ("easy", "hard")
SPLITS = ("train", "val", "test")
FEATURE_DIM = 1280
MAX_SEQUENCE_LENGTH = 1022
PARALLEL_THRESHOLD = 0.5
CHECKPOINT_FORMAT = "contvar_go_decoder_starter_v1"

# Frozen ESM-2 sources: name -> H5 file prefix under ``data/embeddings``. Each source
# provides the same two pooled levels with identical keys: ``mut`` (mutation-site
# residue, ``*_local.h5``) and ``global`` (mean-pooled sequence, ``*_global.h5``).
SOURCES = {
    "phase1": "phase3_seq_phase1",
    "phase0": "phase3_seq_phase0",
    "raw": "phase3_seq_raw",
}
LEVELS = ("mut", "global")
DEFAULT_SOURCES = ("phase1",)


def parse_sources(value: str | Iterable[str]) -> tuple[str, ...]:
    """Validate a source selection and return it in canonical SOURCES order.

    Canonical order keeps ``raw,phase1`` and ``phase1,raw`` the same model.
    """
    names = [v.strip() for v in value.split(",")] if isinstance(value, str) else list(value)
    if not names or any(n not in SOURCES for n in names) or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(
            f"Expected distinct sources from {', '.join(SOURCES)} (comma-separated), got {value!r}"
        )
    return tuple(s for s in SOURCES if s in names)


def scale_name(level: str, source: str) -> str:
    """phase1 keeps the historical ``mut``/``global`` names; others get a suffix."""
    return level if source == "phase1" else f"{level}_{source}"


def scale_specs(sources: Iterable[str]) -> dict[str, tuple[str, str]]:
    """Map each model scale to its (level, source); order fixes token order."""
    return {scale_name(level, s): (level, s) for s in parse_sources(sources) for level in LEVELS}


def prepared_dir(sources: Iterable[str]) -> Path:
    """Prepared cohorts depend on which sources must contain every key."""
    sources = parse_sources(sources)
    if sources == DEFAULT_SOURCES:
        return DEFAULT_PREPARED_DIR
    return DEFAULT_PREPARED_DIR.with_name(f"{DEFAULT_PREPARED_DIR.name}_{'+'.join(sources)}")


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    """Share identical optimizer/model defaults between single and suite CLIs."""
    parser.add_argument(
        "--sources",
        type=parse_sources,
        default=DEFAULT_SOURCES,
        help="Frozen ESM sources, comma-separated from: " + ", ".join(SOURCES),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")


def validate_training_arguments(args: argparse.Namespace) -> None:
    """Reject invalid options before creating output directories or loading data."""
    positive = (
        args.epochs,
        args.patience,
        args.batch_size,
        args.threads,
        args.width,
        args.attention_heads,
    )
    if min(positive) < 1 or args.width % args.attention_heads:
        raise ValueError(
            "Positive training limits and width divisible by attention heads are required"
        )
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if not 0 <= args.dropout < 1:
        raise ValueError("Dropout must be in [0, 1)")
    if not 0 <= args.seed < 2**32:
        raise ValueError("Seed must be in [0, 2**32)")
    value = getattr(args, "lambda_reverse", 0.0)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Reverse loss weight must be finite and nonnegative")


@dataclass(frozen=True)
class DataPaths:
    """Resolve pooled protein scales per ESM source, GO vectors and WT sequences."""

    root: Path = DEFAULT_DATA_ROOT

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))

    def h5(self, source: str, level: str) -> Path:
        """H5 path of one ESM source at one pooled level (``mut`` or ``global``)."""
        if source not in SOURCES or level not in LEVELS:
            raise ValueError(f"Unsupported feature source/level: {source}/{level}")
        suffix = "local" if level == "mut" else "global"
        return self.root / f"embeddings/{SOURCES[source]}_{suffix}.h5"

    @property
    def global_h5(self) -> Path:
        return self.h5("phase1", "global")

    @property
    def mutation_h5(self) -> Path:
        return self.h5("phase1", "mut")

    @property
    def go_embeddings(self) -> Path:
        repository_path = self.root / "embeddings/go_terms_embeddings_anc2vec.npz"
        legacy_path = self.root / "go/go_terms_embeddings_anc2vec.npz"
        if repository_path.is_file() or not legacy_path.is_file():
            return repository_path
        return legacy_path

    @property
    def sequences_json(self) -> Path:
        return self.root / "sequences/uniprot_dict.json"
