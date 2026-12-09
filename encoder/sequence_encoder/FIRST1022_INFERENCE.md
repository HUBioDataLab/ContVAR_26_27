# V5 inference with a fixed first-1022 prefix

This is an inference-only refresh using the existing `phase1_win7_mean`
checkpoint. It changes neither training weights nor GO
embeddings. It does not merge old crop H5s into the new outputs.

## Data and representation contract

- Remove the whole row if **any** mutation position is >1022, including
  combinatorial rows. Retain position 1022. Do not remove all other variants of
  that protein. Do not delete individual substitutions from a genotype.
- Preserve retained labels, sample IDs, order and split membership. Lookup keys
  are rebound to the fixed-prefix H5s, and `seen_in_train` is recalculated.
  GO indices/vocabularies stay stable; unused GO indices are allowed.
- Every WT/VAR forward uses residues 1..min(L,1022). WT global lookup is once
  again protein-specific because its prefix no longer depends on the mutation.
- Global: mean of valid residue embeddings, excluding BOS/EOS/padding. This
  represents the prefix for long proteins, not the complete protein.
- Mutation site: residue representation. For multiple sites, preserve the
  per-site arrays and the existing mean summary.
- Local context: exactly seven aligned offsets (-3..+3), mutation center index 3.
  At residues 1 or 1022 (or a shorter protein's end), leave missing positions
  zero with mask=False. Never shift the window inward or fill it from residues
  beyond 1022. WT/VAR masks must match. For multiple sites, summary windows are
  per-offset masked means; `per_site` and `per_site_mask` remain available.
- No ESM weights are updated. Only the mean checkpoint is extracted and exported.

## Prepare (local CPU)

```bash
python first1022_pipeline.py prepare \
  --source_package /path/to/Drive_V5_Local_Window_ve_Combinatorial_copy \
  --out_dir /path/to/new/inputs
```

Preparation also filters raw multiclass/parallel/cascade tables to the eligible
prepared rows. Existing raw pipeline exclusions remain excluded. Old auxiliary
FASTA/conflict/count files are not copied as if they described the new subset.
`metadata/input_manifest.json` records counts, exclusions and source hashes.
This inputs folder contains no protein H5s and is not yet a finished share package.

## Server inference and export

The self-contained handoff directory contains these scripts plus `inputs/`.
Set `SEQUENCES_JSON` to the original full sequence JSON. Its SHA256 must match the
file used during local preparation. Set `CONTVAR_ROOT` if the server root differs.
Defaults:

```text
SEQUENCES_JSON = $CONTVAR_ROOT/sequences/uniprot_dict_v4_full_168112.json
BACKBONE      = $CONTVAR_ROOT/checkpoints/phase1_win7_<mode>/phase1_backbone_best.pt
WORK_DIR      = $CONTVAR_ROOT/runs/first1022_v5
EXPORT_DIR    = $CONTVAR_ROOT/exports/Drive_V5_First1022_Local_Window_ve_Combinatorial
```

```bash
bash run_first1022_server.sh mean plan
bash run_first1022_server.sh mean extract --cuda 6 --batch_size 4 --resume
bash run_first1022_server.sh mean export
```

Use `--cuda cpu` or `--cuda mps` for supported local execution, though the ESM-2
650M full dataset refresh is intended for the server. `--resume` only accepts the
exact same input, checkpoint and representation configuration. New directories
keep old data safe.

The exporter validates the mean encoder before copying; large file copying/checksum
steps can take time. It emits a new package with the existing top-level layout:

```text
Drive_V5_First1022_Local_Window_ve_Combinatorial/
  README.md
  uniprot_dict.json
  go_terms_embeddings_anc2vec.npz
  prepared_v5_combinatorials/
  splits_v5_combinatorials_merged/
  embeddings_v5_win7_mean/      # global/local/window H5s
  metadata/                   # exclusions, SHA256, provenance, PACKAGE_READY
```

Resume caches remain in the server work directory and are not shared. Download
the export, then run:

```bash
python first1022_pipeline.py verify-package --package_dir /path/to/downloaded/package
```

Share only after this succeeds. Previous decoder scores were obtained on a
different cohort/representation and should not be treated as matched comparisons.
The older branch-specific `V5Bundle` ZIP loader may still require adaptation for
an extracted directory; these artifacts retain the table/H5 tensor contract.
