#!/usr/bin/env python3
"""Filter V5 by mutation position, infer fixed prefixes, and publish a new package.

No training, reshuffling, source H5 reuse, or modification of the source package.
Mutation coordinates are 1-based. Internal ranges are 0-based, half-open.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
import pandas as pd
import torch

import extract_multiscale_embeddings as api
import paired_embeddings as pe

PROTOCOL = 'contvar-fixed-first1022-v1'
TABLES = tuple(f'{f}_{s}.tsv' for f in ('easy', 'hard') for s in ('train', 'val', 'test'))
PREP = 'prepared_v5_combinatorials'
RAW = 'splits_v5_combinatorials_merged'
MODES = ('mean',)
LABELS = {'LOF': 0, 'GOF': 1, 'NEUTRAL': 2}


def read_table(path):
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)


def mutation(row):
    return row.get('mutations') or row.get('snp', '')


def identity(row):
    return row['protein_id'], mutation(row), row['matched_go_id'], row['label']


def parsed_positions(row):
    parsed = api.parse_mutation_spec(mutation(row))
    if parsed is None:
        raise ValueError(f'Malformed mutation: {row["protein_id"]}/{mutation(row)}')
    return parsed, [p for _, p, _ in parsed]


def label_counts(frame):
    return {k: int((frame.label == k).sum()) for k in LABELS}


def prefix_pairs(tables, sequences, max_len=1022, k=3):
    pairs = {}
    for frame in tables.values():
        for row in frame.to_dict('records'):
            key = (row['protein_id'], mutation(row))
            if key not in pairs:
                pairs[key] = pe.make_pair(*key, sequences[key[0]], max_len, k,
                                          center_long=False, contextual_keys=False)
    return list(pairs.values())


def pairs_from_inputs(inputs, sequences):
    return prefix_pairs({n: read_table(inputs/PREP/n) for n in TABLES}, sequences)


def prepare(source, destination, max_len=1022, k=3):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or source == destination:
        raise FileExistsError('Inputs destination must be a NEW directory')
    if not 0 <= k or 2*k+1 > max_len:
        raise ValueError('Invalid window/prefix length')
    sequences = api.load_sequences(source/'uniprot_dict.json')
    tables, excluded, summary, source_hashes = {}, [], {}, {}
    for name in TABLES:
        path = source/PREP/name
        source_hashes[str(path.relative_to(source))] = pe.file_sha(path)
        old = read_table(path)
        needed = {'sample_id', 'protein_id', 'label', 'label_idx', 'matched_go_id', 'is_combinatorial'}
        if not needed.issubset(old.columns):
            raise ValueError(f'Use prepared V5 tables, missing columns in {name}')
        if not old.sample_id.is_unique:
            raise ValueError(f'Duplicate sample_id in {name}')
        flags = []
        for row in old.to_dict('records'):
            parsed, positions = parsed_positions(row)
            pid = row['protein_id']
            if pid not in sequences or any(p > len(sequences[pid]) or sequences[pid][p-1] != wt
                                            for wt, p, _ in parsed):
                raise ValueError(f'Invalid prepared sequence/mutation: {pid}/{mutation(row)}')
            if int(row.get('n_mutations', len(parsed))) != len(parsed):
                raise ValueError('n_mutations disagrees with genotype')
            if (row['is_combinatorial'].lower() == 'true') != (len(parsed) > 1):
                raise ValueError('is_combinatorial disagrees with genotype')
            if int(row['label_idx']) != LABELS[row['label']]:
                raise ValueError('Label indices disagree with LOF=0, GOF=1, NEUTRAL=2')
            remove = max(positions) > max_len
            flags.append(remove)
            if remove:
                excluded.append(dict(table=name, sample_id=row['sample_id'], protein_id=pid,
                                     mutations=mutation(row), matched_go_id=row['matched_go_id'],
                                     label=row['label'], max_position=max(positions),
                                     reason=f'any_mutation_position_gt_{max_len}'))
        remove = pd.Series(flags, index=old.index, dtype=bool)
        new = old.loc[~remove].copy()
        tables[name] = new
        summary[name] = dict(original_rows=len(old), excluded_rows=int(remove.sum()), kept_rows=len(new),
                             excluded_by_label=label_counts(old.loc[remove]), kept_by_label=label_counts(new))
    pairs = prefix_pairs(tables, sequences, max_len, k)
    lookup = {(p['protein_id'], p['mutations']): p for p in pairs}
    for name, frame in tables.items():
        mapped = [lookup[(r['protein_id'], mutation(r))] for r in frame.to_dict('records')]
        for col in pe.KEY_COLUMNS:
            frame[col] = [p[col] for p in mapped]
        family = name.split('_')[0]
        train_terms = set(tables[f'{family}_train.tsv'].matched_go_id)
        if 'seen_in_train' in frame:
            frame['seen_in_train'] = frame.matched_go_id.isin(train_terms).map({True: 'True', False: 'False'})
    raw_tables = {}
    raw_summary = {}
    # Publish only eligible rows in raw multiclass/parallel/cascade split tables too.
    # Do not copy obsolete FASTAs, conflicts or count reports into the new package.
    for folder in ('multiclass', 'parallel', 'splits_cascade'):
        if not (source/RAW/folder).is_dir():
            raise FileNotFoundError(f'Missing source split folder: {source/RAW/folder}')
        for path in sorted((source/RAW/folder).glob('*.tsv')):
            family = 'easy' if 'easy' in path.stem else 'hard' if 'hard' in path.stem else None
            split = path.stem.split('_')[-1]
            if family is None or split not in ('train', 'val', 'test'):
                raise ValueError(f'Unrecognized raw split name: {path}')
            allowed = set(map(identity, tables[f'{family}_{split}.tsv'].to_dict('records')))
            old = read_table(path)
            keep = [identity(r) in allowed for r in old.to_dict('records')]
            new = old.loc[keep].copy()
            relative = str(path.relative_to(source))
            source_hashes[relative] = pe.file_sha(path)
            raw_tables[relative] = new
            raw_summary[relative] = dict(original_rows=len(old), kept_rows=len(new), excluded_rows=len(old)-len(new))
            if folder in ('multiclass', 'parallel'):
                if Counter(map(identity, new.to_dict('records'))) != Counter(map(identity, tables[f'{family}_{split}.tsv'].to_dict('records'))):
                    raise ValueError(f'Raw / prepared rows do not align: {path}')
    checkpoint_hashes = {}
    for mode in MODES:
        path = source/f'embeddings_v5_win7_{mode}'/'phase3_seq_phase1_global.h5'
        if path.exists():
            with h5py.File(path, 'r') as handle:
                sha = handle.attrs.get('patch_checkpoint_sha256') or handle.attrs.get('checkpoint_sha256')
                if sha:
                    checkpoint_hashes[mode] = str(sha)
    staging = destination.with_name(destination.name+'.incomplete')
    staging.mkdir(parents=True, exist_ok=False)
    (staging/PREP).mkdir()
    for name, frame in tables.items():
        frame.to_csv(staging/PREP/name, sep='\t', index=False)
    # Keep GO vector/index files unchanged; unused vocabulary entries are harmless.
    for name in ('easy_go_vocab.json', 'hard_go_vocab.json'):
        path = source/PREP/name
        if path.exists():
            shutil.copyfile(path, staging/PREP/name)
            source_hashes[str(path.relative_to(source))] = pe.file_sha(path)
    shutil.copyfile(source/'go_terms_embeddings_anc2vec.npz', staging/'go_terms_embeddings_anc2vec.npz')
    source_hashes['go_terms_embeddings_anc2vec.npz'] = pe.file_sha(source/'go_terms_embeddings_anc2vec.npz')
    for relative, frame in raw_tables.items():
        target = staging/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target, sep='\t', index=False)
    (staging/'metadata').mkdir()
    pd.DataFrame(excluded).to_csv(staging/'metadata/excluded_rows.tsv', sep='\t', index=False)
    pe.pair_frame(pairs).to_csv(staging/'metadata/first1022_lookup.tsv', sep='\t', index=False)
    manifest = dict(protocol=PROTOCOL, max_seq_len=max_len, window_radius_k=k,
                    source_package=str(source), sequence_sha256=pe.file_sha(source/'uniprot_dict.json'),
                    expected_checkpoint_sha256=checkpoint_hashes, tables=summary, raw_tables=raw_summary,
                    unique_genotypes=len(pairs), unique_proteins=len({p['protein_id'] for p in pairs}),
                    label_split_and_order_policy='Subset of original rows; no reshuffle/relabel/reindex of sample_id.',
                    changed_prepared_columns=list(pe.KEY_COLUMNS)+['seen_in_train'],
                    local_boundary_policy='Fixed centered offsets; zero outside [1,min(L,1022)] and mask=False; no shifting.',
                    combinatorial_policy='Drop whole row if any position >1022; keep full retained genotype; masked per-offset mean plus per_site.',
                    source_sha256=source_hashes,
                    files={str(p.relative_to(staging)): pe.file_sha(p) for p in sorted(staging.rglob('*')) if p.is_file()})
    pe.json_write(staging/'metadata/input_manifest.json', manifest)
    (staging/'README.md').write_text(package_readme())
    # Verify source files are still unchanged after all read/filter/copy operations.
    if any(pe.file_sha(source/name) != sha for name, sha in source_hashes.items()):
        raise ValueError('Source package changed during preparation')
    staging.rename(destination)
    for name, rec in summary.items():
        print(f'[{name}] original={rec["original_rows"]:,}; excluded={rec["excluded_rows"]:,}; kept={rec["kept_rows"]:,}')
    print(f'[INPUTS READY] {destination}; {len(pairs):,} genotypes. No inference/training was started.')
    return manifest


def package_readme():
    return '''# ContVAR V5 — First1022 encoder features

This dataset is a filtered copy of V5. Rows with ANY mutation position >1022 are
removed, including whole combinatorial genotypes. Remaining labels, sample IDs,
row order and train/validation/test assignments are preserved. GO indices retain
the supplied vocabulary; `seen_in_train` is refreshed after filtering.

WT and VAR are encoded on exactly residues 1..min(protein_length,1022), with the
same frozen Phase-1 checkpoint. Global = mean over these residue embeddings,
excluding BOS/EOS/padding. For long proteins this is a prefix summary, not a
whole-protein representation. This package uses only the existing
`phase1_win7_mean` checkpoint. Global pooling remains a residue-wise mean.

The `embeddings_v5_win7_mean` directory contains `phase3_seq_phase1_global.h5`, `_local.h5`
(mutation-site), and `_window.h5`. Protein features have dimension 1280; windows
have shape [7,1280]. Offsets are fixed at -3,-2,-1,0,+1,+2,+3. Missing positions at
either prefix boundary are zero-padded and have False availability masks. Do not
shift the window, wrap around, or include BOS/EOS. Use masks in attention/pooling.
The mutation center remains index 3. Even a long protein's residues after 1022
are unavailable to its right-edge window.

Retained combinatorial genotypes apply ALL substitutions before encoding the
same prefix. Global is pooled once; mutation-site vectors are averaged across
sites. Window summaries are per-offset masked means across sites. Unpooled
`per_site` and `per_site_mask` arrays are retained for more detailed models.
This aggregation does not explicitly model separate sites in the decoder.

Read all H5 lookups from the matching `prepared_v5_combinatorials` tables. Do not
mix these tables/features with the earlier mutation-centered crop package. Use
the unchanged Anc2Vec vectors in `go_terms_embeddings_anc2vec.npz`.
Labels: 0=LOF, 1=GOF, 2=NEUTRAL. Raw multiclass/parallel/cascade split tables are
aligned to eligible prepared rows; obsolete auxiliary FASTAs/reports are omitted.
`metadata` records exclusions, provenance, checksums and validation. A final
`metadata/PACKAGE_READY.json` is written only after the mean encoder passes validation.
'''


def check_inputs(inputs, sequences_path):
    inputs = Path(inputs)
    m = json.loads((inputs/'metadata/input_manifest.json').read_text())
    if m['protocol'] != PROTOCOL or m['max_seq_len'] != 1022 or m['window_radius_k'] != 3:
        raise ValueError('Wrong input protocol; expected First1022 and a 7-residue window')
    if pe.file_sha(sequences_path) != m['sequence_sha256']:
        raise ValueError('Sequence JSON differs from the one used for filtering')
    for name, sha in m['files'].items():
        if pe.file_sha(inputs/name) != sha:
            raise ValueError(f'Input changed after preparation: {name}')
    with np.load(inputs/'go_terms_embeddings_anc2vec.npz', allow_pickle=True) as archive:
        ids = [str(v) for v in archive['go_ids']]
        vectors = archive['embeddings']
        if vectors.shape != (len(ids), 200) or len(set(ids)) != len(ids) or not np.isfinite(vectors).all():
            raise ValueError('Invalid Anc2Vec IDs/vectors')
        available = set(ids)
    for family in ('easy', 'hard'):
        vocab_path = inputs/PREP/f'{family}_go_vocab.json'
        vocab = json.loads(vocab_path.read_text()) if vocab_path.exists() else None
        for split in ('train', 'val', 'test'):
            frame = read_table(inputs/PREP/f'{family}_{split}.tsv')
            if set(frame.matched_go_id)-available:
                raise ValueError('Prepared GO terms are missing Anc2Vec vectors')
            if vocab and 'go_idx' in frame:
                if frame.go_idx.astype(int).tolist() != [vocab[g] for g in frame.matched_go_id]:
                    raise ValueError('Prepared GO indices disagree with supplied vocabulary')
    return m


def plan(inputs, sequences_path):
    inputs = Path(inputs)
    m = check_inputs(inputs, sequences_path)
    sequences = api.load_sequences(sequences_path)
    pairs = pairs_from_inputs(inputs, sequences)
    report = dict(protocol=PROTOCOL, tables=m['tables'], unique_genotypes=len(pairs),
                  unique_proteins=len({p['protein_id'] for p in pairs}),
                  unique_prefix_forwards=len(pe.build_tasks(pairs, sequences)),
                  max_seq_len=1022, window_residues=7, encoder_training=False)
    print(json.dumps(report, indent=2))
    return m, sequences, pairs


def extract_mode(inputs, sequences_path, work, mode, checkpoint, device='cpu', batch_size=4, resume=False):
    inputs, work, checkpoint = Path(inputs), Path(work), Path(checkpoint)
    m, sequences, pairs = plan(inputs, sequences_path)
    sha = pe.file_sha(checkpoint)
    expected = m['expected_checkpoint_sha256'].get(mode)
    if expected and sha != expected:
        raise ValueError(f'{mode}: supplied checkpoint differs from the previous package')
    config = dict(protocol=PROTOCOL, mode=mode, checkpoint_sha256=sha,
                  sequences_sha256=m['sequence_sha256'], input_manifest_sha256=pe.file_sha(inputs/'metadata/input_manifest.json'),
                  max_seq_len=1022, window_k=3, center_long=False, pair_spec_sha256=pe.digest(pairs),
                  dtype='float16', esm_model='esm2_t33_650M_UR50D',
                  source_sha256={name: pe.file_sha(Path(__file__).parent/name) for name in
                                 ('first1022_pipeline.py', 'paired_embeddings.py', 'extract_multiscale_embeddings.py')})
    prefix = work/f'embeddings_v5_win7_{mode}'/'phase3_seq_phase1'
    if resume:
        config = resume_config(prefix, config)
    pe.extract(pairs, sequences, prefix, config, checkpoint, config['esm_model'],
               torch.device(api.pick_device(device)), batch_size, 3, 'float16', 1022, resume)
    for path in pe.paths(prefix).values():
        with h5py.File(path, 'a') as handle:
            handle.attrs.update(representation_protocol=PROTOCOL, center_long_sequences=False,
                                max_seq_len=1022, global_pooling='mean_over_first_min_L_1022_residues',
                                boundary_policy='zero_padding_and_boolean_mask', encoder_mode=mode,
                                combinatorial_reduction='mean_default_plus_per_site')
    verify_mode(inputs, sequences_path, work, mode)


def resume_config(prefix, config):
    """Allow a reporting-only wrapper update without invalidating mean features.

    The forward/writer code, checkpoint, inputs, pair plan and every numerical
    setting must still match. All H5 fingerprints remain the original ones.
    """
    cache_path = Path(f'{prefix}_crop_cache.h5')
    if not cache_path.exists():
        return config
    with h5py.File(cache_path, 'r') as handle:
        old = json.loads(handle.attrs['config_json'])
    old_sources = old.get('source_sha256', {})
    if set(old_sources) == set(config['source_sha256']):
        compatible = dict(config, source_sha256=dict(config['source_sha256']))
        compatible['source_sha256']['first1022_pipeline.py'] = old_sources['first1022_pipeline.py']
        if compatible == old:
            print('[RESUME] Prefix inference code/inputs/weights unchanged; keeping the existing cache fingerprint.')
            return old
    return config  # The extraction engine rejects any remaining fingerprint mismatch.


def verify_handles(handles, pairs, k=3):
    report = pe.validate_pairs(handles, pairs, k)
    checked = set()
    for pair in pairs:
        end = min(pair['sequence_length'], 1022)
        if pair['ranges'] != [(0, end)] or pair['groups'] != [pair['positions']]:
            raise ValueError('Non-prefix or multi-crop plan in First1022 outputs')
        expected = np.array([[1 <= pos+offset <= end for offset in range(-k,k+1)]
                             for pos in pair['positions']], dtype=bool)
        for side in ('wt', 'var'):
            key = pair[side+'_mut_key']
            if key in checked:
                continue
            hw = handles['window']
            mask, win = hw['mask/'+key][:], hw[key][:]
            if not np.array_equal(mask, expected.any(0)) or np.any(win[~mask] != 0):
                raise ValueError(f'Wrong boundary mask/padding: {key}')
            if pair['n_mutations'] > 1:
                ps, pm = hw['per_site/'+key][:], hw['per_site_mask/'+key][:]
                if not np.array_equal(pm, expected) or np.any(ps[~pm] != 0):
                    raise ValueError(f'Wrong per-site boundary masks/padding: {key}')
                reduced, reduced_mask = api.masked_mean_windows(ps, pm)
                if not np.allclose(win, reduced, rtol=2e-3, atol=2e-3):
                    raise ValueError(f'Combinatorial summary inconsistent with per_site arrays: {key}')
                if not np.array_equal(mask, reduced_mask):
                    raise ValueError(f'Combinatorial summary masks disagree: {key}')
            checked.add(key)
    return dict(status='PASS', protocol=PROTOCOL, **report, boundary_lookups_checked=len(checked))


def verify_mode(inputs, sequences_path, work, mode):
    inputs, work = Path(inputs), Path(work)
    m = check_inputs(inputs, sequences_path)
    sequences = api.load_sequences(sequences_path)
    pairs = pairs_from_inputs(inputs, sequences)
    prefix = work/f'embeddings_v5_win7_{mode}'/'phase3_seq_phase1'
    with ExitStack() as stack:
        handles = {kind: stack.enter_context(h5py.File(path, 'r')) for kind, path in pe.paths(prefix).items()}
        hashes = set()
        for handle in handles.values():
            if not handle.attrs.get('complete') or handle.attrs.get('representation_protocol') != PROTOCOL:
                raise ValueError('Incomplete or non-First1022 H5')
            if handle.attrs.get('center_long_sequences') or int(handle.attrs['max_seq_len']) != 1022:
                raise ValueError('Unexpected cropping configuration')
            hashes.add(str(handle.attrs['checkpoint_sha256']))
            config = json.loads(handle.attrs['config_json'])
            if config['input_manifest_sha256'] != pe.file_sha(inputs/'metadata/input_manifest.json') or config['mode'] != mode:
                raise ValueError('H5 / prepared input provenance mismatch')
        if len(hashes) != 1 or '' in hashes:
            raise ValueError('Mixed/missing encoder checkpoint hashes')
        sha = next(iter(hashes))
        if m['expected_checkpoint_sha256'].get(mode) not in (None, sha):
            raise ValueError('Checkpoint does not match the intended encoder')
        if int(handles['window'].attrs['window_radius_k']) != 3:
            raise ValueError('Expected window radius 3')
        report = verify_handles(handles, pairs)
        report.update(checkpoint_sha256=sha, embedding_dim=report['embedding_dim'])
        if report['embedding_dim'] != 1280:
            raise ValueError('Expected ESM-2 650M features of dimension 1280')
    (work/'metadata').mkdir(parents=True, exist_ok=True)
    pe.json_write(work/'metadata'/f'{mode}_validation.json', report)
    print(f'[PASS] {mode}: prefix, global/site/window/per_site, masks and input provenance')
    return report


def export(inputs, sequences_path, work, destination):
    inputs, work, destination = Path(inputs), Path(work), Path(destination)
    if destination.exists():
        raise FileExistsError('Share package must use a NEW directory')
    reports = {mode: verify_mode(inputs, sequences_path, work, mode) for mode in MODES}
    staging = destination.with_name(destination.name+'.incomplete')
    shutil.copytree(inputs, staging)
    shutil.copyfile(sequences_path, staging/'uniprot_dict.json')
    for mode in MODES:
        folder = staging/f'embeddings_v5_win7_{mode}'
        folder.mkdir()
        for kind, source in pe.paths(work/f'embeddings_v5_win7_{mode}'/'phase3_seq_phase1').items():
            print(f'[COPY] {mode}/{kind}', flush=True)
            shutil.copyfile(source, pe.paths(folder/'phase3_seq_phase1')[kind])
        shutil.copyfile(work/'metadata'/f'{mode}_validation.json', staging/'metadata'/f'{mode}_validation.json')
    checksums = {}
    for path in sorted(staging.rglob('*')):
        if path.is_file():
            print(f'[SHA256] {path.relative_to(staging)}', flush=True)
            checksums[str(path.relative_to(staging))] = dict(bytes=path.stat().st_size, sha256=pe.file_sha(path))
    pe.json_write(staging/'metadata/package_manifest.json', dict(protocol=PROTOCOL, encoders=list(MODES), files=checksums))
    staging.rename(destination)
    verify_package(destination)
    print(f'[PACKAGE READY] {destination}')


def verify_package(root):
    root = Path(root)
    ready = root/'metadata/PACKAGE_READY.json'
    if ready.exists():
        ready.unlink()
    m = json.loads((root/'metadata/package_manifest.json').read_text())
    if m['protocol'] != PROTOCOL:
        raise ValueError('Wrong package protocol')
    for name, info in m['files'].items():
        path = root/name
        if not path.is_file() or path.stat().st_size != info['bytes'] or pe.file_sha(path) != info['sha256']:
            raise ValueError(f'Package file missing/changed: {name}')
    reports = {mode: verify_mode(root, root/'uniprot_dict.json', root, mode) for mode in MODES}
    pe.json_write(ready, dict(status='PASS', protocol=PROTOCOL, encoders=reports))
    print('[PASS] package checksums and the First1022 mean encoder')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('prepare')
    q.add_argument('--source_package', type=Path, required=True)
    q.add_argument('--out_dir', type=Path, required=True)
    for name in ('plan', 'extract', 'verify', 'export'):
        q = sub.add_parser(name)
        q.add_argument('--input_dir', type=Path, required=True)
        q.add_argument('--sequences_json', type=Path, required=True)
        if name != 'plan':
            q.add_argument('--work_dir', type=Path, required=True)
        if name in ('extract', 'verify'):
            q.add_argument('--mode', choices=MODES, required=True)
        if name == 'extract':
            q.add_argument('--backbone', type=Path, required=True)
            q.add_argument('--cuda', default='cpu', help='cpu, mps, or CUDA index (e.g. 6)')
            q.add_argument('--batch_size', type=int, default=4)
            q.add_argument('--resume', action='store_true')
        if name == 'export':
            q.add_argument('--out_dir', type=Path, required=True)
    q = sub.add_parser('verify-package')
    q.add_argument('--package_dir', type=Path, required=True)
    a = p.parse_args()
    if a.command == 'prepare': prepare(a.source_package, a.out_dir)
    elif a.command == 'plan': plan(a.input_dir, a.sequences_json)
    elif a.command == 'extract': extract_mode(a.input_dir, a.sequences_json, a.work_dir, a.mode, a.backbone, a.cuda, a.batch_size, a.resume)
    elif a.command == 'verify': verify_mode(a.input_dir, a.sequences_json, a.work_dir, a.mode)
    elif a.command == 'export': export(a.input_dir, a.sequences_json, a.work_dir, a.out_dir)
    else: verify_package(a.package_dir)


if __name__ == '__main__':
    main()
