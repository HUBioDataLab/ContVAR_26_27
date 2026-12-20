# Pair-conditioned global attention pooling - alternative 3

This is an opt-in extension of our **sequence** encoder. Existing mean inference,
checkpoints and the First1022 share package are not overwritten.

**The default global readout is mean pooling.** Continue using the existing
`Drive_V5_First1022_Local_Window_ve_Combinatorial` package for decoder training.
Ordinary mean inference uses `run_first1022_server.sh mean`; no pooling-adapter
training is needed. The experimental runner and training CLI default to mean too.
To reproduce attention, explicitly set `GLOBAL_POOLING=pair_attention` for the
whole experimental workflow (or `--global_pooling pair_attention` for CLI training).
The experiment runner in mean mode still adapts the global projection head;
it is a separate control, not a prerequisite for using the existing mean package.

## What is implemented

For each mutated position `i`, compare aligned contextual WT/VAR residue outputs:

```text
c_i = MLP([H_WT[i]; H_VAR[i]; H_VAR[i] - H_WT[i]])
q   = LayerNorm(mean_i(c_i))

alpha_WT  = softmax(q dot shared_keys(H_WT)  / sqrt(query_dim))
alpha_VAR = softmax(q dot shared_keys(H_VAR) / sqrt(query_dim))

WT_global  = sum_i alpha_WT[i]  * H_WT[i]
VAR_global = sum_i alpha_VAR[i] * H_VAR[i]
```

The **same query and key-projection parameters** are used on both sides; the two
attention distributions can differ. Values stay in the raw ESM backbone space,
so exports remain **1280-D**. The global projection head is used for training,
not as the exported decoder feature. Zero-initialized key weights make the first
readout exactly reproduce mean pooling before optimization.

Multiple mutations are compared **per site before aggregation**. Their comparison
vectors are averaged to make the query invariant to the order of the mutation
string. This supports combinatorial inference without inventing single-site labels
for a multiple-mutant genotype. Current DMS training examples are single mutants;
generalization of this aggregation to multiple mutants must be evaluated.

## Initial training experiment

- Start from the existing `phase1_win7_mean/phase1_backbone_best.pt`.
- Keep **all ESM parameters frozen**, including the final layer norm, and use eval
  mode during residue extraction. No LoRA or last-eight-layer training is added.
- Cache float32 residue embeddings for DMS train/validation sequences once.
  For the current 9,595 unique prefixes the uncompressed payload is about
  **13.65 GiB**; the H5 uses LZF compression. This is an experiment cache, not a
  file to send to the decoder team.
- Train the new pooler and continue training the checkpoint's global projection
  head. Do not train or replace the original site/window heads.
- Each DMS positive and negative pair has its **own WT readout**. A standard
  three-vector triplet with one shared WT anchor would be inappropriate here:

```text
d_pos = distance(head(pool(WT, POS).WT), head(pool(WT, POS).VAR))
d_neg = distance(head(pool(WT, NEG).WT), head(pool(WT, NEG).VAR))
loss  = mean(relu(d_pos - d_neg + 0.3))
```

This retains the relative DMS distance-ranking objective. It does **not** directly
teach GO-specific LOF/GOF direction or assume that every DMS-positive is NEUTRAL.
The downstream decoder still learns the function-specific effect labels.

When attention is explicitly selected, the experiment completes the requested epochs (`--patience 0`) and
exports `last.pt`, independently of DMS validation performance. DMS validation
remains a diagnostic. A separate `best.pt` candidate uses validation head-space
AUROC, then lower validation margin loss for ties. Raw-readout AUROC is also reported: better projection-head
metrics alone do not establish that the 1280-D exported features improved.
The initial mean readout is a validation candidate. If `selected_epoch=0`, training
did not improve that DMS criterion; `best.pt` then remains the initial mean
readout. This does not replace the trained `last.pt` used by default. Compare
the exported features using downstream decoder validation; do not select on test.
Use `POOLING_CHECKPOINT=best` only for an explicitly named DMS-best comparison.

The current DMS input audit finds 93 train families, 4,650 positive / 4,650 negative
training records and 2 validation families (100 / 100 validation records). Split
key normalization is explicit; an unknown family never silently becomes train.
Protein IDs and identical WT sequences must be disjoint across DMS splits. Test
families do not enter the cache. These checks concern DMS splits; they do not
certify independence between historical encoder pretraining and every downstream
benchmark. The small validation-family count limits checkpoint-selection confidence.

## Files and compatibility

```text
pair_attention_pooling.py     # differentiable readout, packing and pair-margin loss
pair_attention_data.py        # DMS audit, frozen ESM encoding, checkpoint helpers
pair_attention_training.py    # one-time cache, training, validation, W&B
pair_attention_export.py      # pair-specific globals and a new share package
pair_attention_encoder.py     # CLI
run_pair_attention_server.sh  # server defaults, independent artifacts
```

All inputs use exactly residues `1..min(L,1022)`. No mutation-centered crop is
introduced. Any mutation beyond the prefix is rejected, never partially ignored.

WT global keys **must be pair-specific**, even for short proteins and two
substitutions at the same position. The export updates `wt_global_key` and
`var_global_key` in prepared tables. Consumers must read these columns instead of
reconstructing keys from a protein ID or one constituent SNP.

The exported package retains `embeddings_v5_win7_mean/` for existing decoder
compatibility. Here `mean` identifies the **source checkpoint's window training**,
not the new global pooling. `metadata/package_manifest.json` and the global H5
explicitly record `global_pooling=pair_attention`.

Only globals are re-extracted. Site/window H5s, Anc2Vec and sequence JSON are copied
and their SHA256s checked against the source package manifest. Site/window H5
attributes retain their original extraction provenance. Local windows remain
`[7,1280]`, center index 3, with the existing boundary masks and per-site arrays.
Labels, sample IDs, row order, splits, GO terms, local/window lookup keys and raw
biological genotypes are preserved. Deltas are computed downstream as VAR minus WT.

## Transfer from this Mac

Build a small, self-contained runtime bundle (no embeddings/checkpoint or Python
environment included):

```bash
cd /Users/nazazx/Desktop/Biyoinformatik
./gonderilecek_decoder_baslangic_v1/.venv/bin/python \
  ContVAR_26_27/encoder/sequence_encoder/build_pair_attention_bundle.py \
  --out_dir output/pair_attention_encoder_server_20261207
```

If that bundle already exists, use the existing verified bundle or choose a new
directory; the builder refuses to overwrite it.

The user runs the transfer, without `--delete` and without any Git operation:

```bash
rsync -av \
  /Users/nazazx/Desktop/Biyoinformatik/output/pair_attention_encoder_server_20261207/ \
  anzu:~/contvar_pair_attention_encoder/
```

## Run on Anzu

```bash
conda activate contvar
cd ~/contvar_pair_attention_encoder

# Explicit opt-in for this attention experiment (mean is the default).
export GLOBAL_POOLING=pair_attention

# Only if this environment lacks dependencies:
python -m pip install -r pair_attention_requirements.txt

# Checks inputs/checkpoint/cohort provenance; does not download/load an ESM model.
bash run_pair_attention_server.sh audit

# GPU: frozen ESM forwards once for the DMS corpus; disk cache can be resumed.
bash run_pair_attention_server.sh cache --cuda 6 --batch_size 4 --resume

# Only the small pooling module + global projection head are optimized.
bash run_pair_attention_server.sh train --cuda 6 --epochs 20 --batch_size 32

# GPU: new pair-specific globals for the complete prepared First1022 cohort.
bash run_pair_attention_server.sh extract --cuda 6 --batch_size 4 --resume

# CPU/disk: copy unchanged features, rebind global keys and verify all lookups.
bash run_pair_attention_server.sh export

# Optional re-verification after copying the new package elsewhere.
bash run_pair_attention_server.sh verify
```

Paths with the explicit attention setting above:

```text
BACKBONE:
  /media/ubuntu/8TB/omertaha/contvar_phase3/checkpoints/phase1_win7_mean/phase1_backbone_best.pt
BASE_PACKAGE:
  /media/ubuntu/8TB/omertaha/contvar_phase3/exports/Drive_V5_First1022_Local_Window_ve_Combinatorial
CACHE_DIR:
  /media/ubuntu/8TB/omertaha/contvar_phase3/runs/sequence_pair_attention_v1/dms_residue_cache
TRAIN_DIR:
  /media/ubuntu/8TB/omertaha/contvar_phase3/runs/sequence_pair_attention_v1/pair_attention_s42
WORK_DIR:
  /media/ubuntu/8TB/omertaha/contvar_phase3/runs/sequence_pair_attention_v1/inference_pair_attention_s42_last
EXPORT_DIR:
  /media/ubuntu/8TB/omertaha/contvar_phase3/exports/Drive_V5_First1022_pair_attention_s42_last
```

Override these environment variables if server paths differ. Extraction/export default to
`last.pt`; it also includes optimizer/RNG state for an interrupted run.
`POOLING_CHECKPOINT=best` selects the diagnostic candidate with separate output
paths. To resume an already-started run under the fixed-epoch protocol:

```bash
bash run_pair_attention_server.sh train --cuda 6 --resume --epochs 20 --patience 0
```

Cache/global-inference resume accepts only the same input and weight fingerprints.
Export requires a new destination and does not delete an old or incomplete export.
CPU and available Mac MPS devices are supported via `--cuda cpu` / `--cuda mps`.

## Logging and matched control

With attention explicitly selected, W&B uses project `contvar-encoder-pooling`,
run `encoder-pair_attention-s42`, with train margin loss and validation metrics.
Use `--no_wandb` for an offline local smoke run. No W&B run was created merely by
adding this code.

An optional matched **mean + global-head adaptation** control reuses the same
frozen DMS cache while training only the global head with the same distance loss:

```bash
GLOBAL_POOLING=mean bash run_pair_attention_server.sh train --cuda 6
```

This control is separate from both the unchanged historical mean checkpoint and
the pair-attention run. For a controlled downstream comparison, keep decoder,
cohort, training settings and seeds fixed, and only change the global input source.
Train the downstream decoder again with a fresh feature-cache directory. Do not
evaluate a decoder trained on the old mean globals as though the input readout
were unchanged.

## Local verification

Run these tests from the original encoder source directory; tests are not included
in the small runtime-only transfer bundle.

```bash
python -m pytest tests/test_pair_attention_encoder.py -q
```

Tests use tiny fake ESM models and temporary data: no weight downloads, GPU
training, source-package mutation, or production embedding generation. They cover
masked mean initialization, true query/key gradients, variant-conditioned WT
readouts, multisite permutation invariance, prefix boundaries, strict DMS splits,
cache/checkpoint resume provenance, pair-specific global keys and full export
with byte-identical site/window inputs.
