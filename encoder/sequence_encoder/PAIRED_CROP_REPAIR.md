# Paired crop extraction and incremental repair

The main extractor now uses `contvar-paired-crop-v2`. This changes embedding
**inference and lookup keys**, not encoder training, GO supervision or labels.

## What changed

Previously, several long-protein WT crops were written under the same protein ID.
The last write replaced the earlier WT global vector. A variant's mutation-centered
crop could therefore be compared with a different WT crop. For nearby multi-site
variants, WT site vectors could also come from individually centered crops while
VAR sites came from one group-centered crop.

The new implementation plans coordinates once and applies the exact same crop(s)
to WT and VAR. It applies all substitutions to the full sequence before slicing.
WT globals for different crops have different keys, e.g. `P55011__crop_1_1022`.
Context-specific mutation/window keys are recorded explicitly in the lookup table.
Mean summaries, `per_site`, `@position` outputs and validity masks are retained.
For distant sites, WT/VAR use the same list of crops and the same averaging rule.
**Distant mutations outside one crop still cannot interact through ESM attention.**

## Main extraction

`extract_multiscale_embeddings.py` calls `paired_embeddings.py`. Use a **new**
output prefix. Old H5 files cannot be resumed with the new protocol. New runs
check checkpoint SHA256, sequence/table hashes, crop settings and dimensions
before resuming. The `*_crop_cache.h5` intermediate avoids repeating completed
crop forwards after interruption. Keep it until the run has passed validation.
It consumes additional disk space for the float32 per-crop outputs.

Example for a fresh full extraction (no training):

```bash
python -u extract_multiscale_embeddings.py \
  --backbone "$BACKBONE" \
  --sequences_json "$SEQUENCES_JSON" \
  --dataset_dir "$V5_DATASET_DIR" \
  --out_prefix "$NEW_PREFIX" \
  --window_k 3 --center_long_sequences --batch_size 4 --cuda 6 --resume
```

Pass `--prepared_dir /path/to/existing/prepared` to also write a new
`{out_prefix}_prepared/` directory with corrected lookup columns and unchanged
labels/splits. `--prepared_out_dir` can select another new destination.

Read `*_lookup.tsv` for the `wt_global_key`, `var_global_key`, `wt_mut_key`,
`var_mut_key` and window keys. Never reconstruct them as just `protein_id` or
`protein_id_snp`. `mutations` is authoritative for combinatorial variants; `snp`
can describe only one constituent substitution. A raw-split extraction also emits
an input exclusion audit. A smoke test with `--limit` is not a complete dataset.
The training-and-extraction wrapper now defaults to a new `_paired_v2` directory;
**do not use that training wrapper to repair existing embeddings**.

## Separate repair of existing V5 artifacts

Use `run_repair_paired_server.sh`. Three explicit steps:

1. **plan**: read existing prepared tables, sequence JSON and H5 metadata. Select
   long proteins with multiple possible WT global crops or incompatible WT
   multi-site contexts; write a plan, pair manifest and corrected lookup tables.
2. **extract**: use the original trained checkpoint in `eval()`/`no_grad()` and
   recompute paired WT/VAR outputs only for the selected proteins' genotypes.
   Output goes into a separate `patch/` directory. Short/unselected vectors are
   reused. No labels, GO vectors or split assignments are changed.
3. **merge**: copy each original H5 into a new `merged.incomplete/` directory,
   add patch datasets without replacing any old datasets, audit every prepared
   global/site/window lookup for shape and finite values, check masks and repaired
   crop metadata, and verify row metadata/labels. Publish as `merged/` only after
   success. The original H5s and tables remain unchanged. No HDF5 external links
   are used: the merged H5s are standalone copies.

The selection is conservative: all genotypes of an ambiguous protein are repaired,
including those that happened to match the last WT write. Old H5 files did not
record resume order or per-vector crop coordinates. Therefore the selection is
larger than an audit assuming one specific last-write order.

On the local V5 prepared cohorts, both mean and distance modes select **632
proteins, 5,505 unique genotypes, 8,172 deduplicated crop forwards**. This is not
8,172 training samples. EASY/HARD overlap; row counts are not independent proteins.
The earlier mismatch audit's 628 proteins/3,576 genotypes counted inferred actual
mismatches under a fresh, fully ordered legacy extraction.

| Split | Original and final rows | Rows using repaired lookups |
|---|---:|---:|
| EASY train | 56,750 | 5,783 |
| EASY val | 6,353 | 689 |
| EASY test | 5,150 | 465 |
| HARD train | 56,217 | 5,676 |
| HARD val | 6,781 | 760 |
| HARD test | 6,752 | 742 |

`plan` detects whether source windows are 33 tokens or trimmed to 7. It keeps that
saved length. For trimmed sources, it uses `trimmed_from_k` to retain the original
crop routing radius. Do not combine the mean encoder's patch with distance outputs.
Run each mode separately with its own checkpoint and source H5s.

### Server commands

The standalone server bundle includes `prepared_v5_combinatorials/` copied from
the existing local prepared tables. It is the wrapper default. Alternatively, set
`PREPARED_DIR` to the directory containing **all six prepared tables** with lookup
columns, not `splits.../multiclass`.

```bash
conda activate contvar
cd ~/contvar_paired_crop_repair_v2
export CONTVAR_ROOT=/media/ubuntu/8TB/omertaha/contvar_phase3
export PREPARED_DIR="$PWD/prepared_v5_combinatorials"

bash run_repair_paired_server.sh mean plan
bash run_repair_paired_server.sh mean extract --cuda 6 --batch_size 4 --resume
bash run_repair_paired_server.sh mean merge
```

Optional independent second checkpoint:

```bash
bash run_repair_paired_server.sh distance plan
bash run_repair_paired_server.sh distance extract --cuda 6 --batch_size 4 --resume
bash run_repair_paired_server.sh distance merge
```

Defaults can be overridden with `SOURCE_PREFIX`, `SEQUENCES_JSON`, `BACKBONE` and
`REPAIR_OUT`. The server wrapper expects the checkpoint under the original path
stored in the old H5. New patch files record its SHA256. The old H5 only stored a
path and one layer's norm: these are checked but cannot cryptographically prove
which full historical weights generated the base vectors. Retain that original
checkpoint; replacing its contents defeats historical provenance.

The final mean output is:

```text
$CONTVAR_ROOT/runs/paired_crop_repair_v2_mean/merged/
├── embeddings/phase3_seq_phase1_{global,local,window}.h5
├── prepared/{easy,hard}_{train,val,test}.tsv
├── validation.json
└── provenance.json
```

Use **both** the new prepared lookup tables and the new H5s together. The new
prepared tables retain all original non-lookup columns, labels and row order.
GO embeddings stay in their existing NPZ; copy it separately if sharing a package.
Historical experiment loaders that rebuild keys or only parse `snp` are not V5
compatible; regenerating embeddings alone does not update those loaders.

`merged/validation.json` must contain `"status": "PASS"`. If merge fails, only
`merged.incomplete/` exists; it is not ready for training. Inspect that failure
before removing that separate staging copy and retrying. Never delete the base.
Allow disk space for a complete additional H5 copy, patch and crop cache. If CUDA
runs out of memory, rerun `extract --resume` with `--batch_size 1`.

After checking success and keeping the manifests, crop caches may be archived or
removed to save disk. Keep the standalone `merged/` results and their provenance.

## Validation performed locally

Network-free regression tests run the real paired forward, cache, writer and
repair/merge code with a deterministic small fake ESM. They cover independent
long-protein crops, nearby/distant multi-site alignment, boundary masks, unchanged
short-protein outputs, resume, wrong checkpoint rejection, immutable base files,
and preservation of labels and row counts. These tests do not measure biological
prediction quality. Full ESM extraction/validation must run on the server.

```bash
python -m pytest -q encoder/sequence_encoder/tests/test_paired_embeddings.py
```
