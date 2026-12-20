#!/usr/bin/env python3
"""Plan -> infer an incremental patch -> publish a separate validated merged copy.

Base H5 files and prepared tables are always opened read-only. No encoder training.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np
import pandas as pd
import torch

from paired_embeddings import (
    PROTOCOL, KINDS, KEY_COLUMNS, api, at_risk_proteins, digest, extract, file_sha,
    json_write, make_pair, pair_frame, paths, validate_pairs,
)

TABLES = [f'{family}_{split}.tsv' for family in ('easy', 'hard') for split in ('train', 'val', 'test')]


def source_signature(prefix):
    result = {}
    for kind, path in paths(prefix).items():
        if not path.is_file():
            raise FileNotFoundError(path)
        with h5py.File(path, 'r') as handle:
            if handle.attrs.get('paired_protocol') == PROTOCOL:
                raise ValueError('Base is already paired-v2. Use full extraction/its lookup manifest instead of legacy repair.')
            attrs = {key: (val.item() if isinstance(val, np.generic) else val)
                     for key, val in handle.attrs.items()}
            result[kind] = dict(path=str(path.resolve()), size=path.stat().st_size,
                                mtime_ns=path.stat().st_mtime_ns, attrs=attrs)
    # Deliberately not a full-file content hash: record this distinction in the plan.
    return result


def legacy_checkpoint_check(signature, checkpoint, esm_model, norm=None):
    checkpoint = Path(checkpoint).resolve()
    sha = file_sha(checkpoint)
    checks = []
    for kind, rec in signature.items():
        attrs = rec['attrs']
        if attrs.get('esm_model') != esm_model:
            raise ValueError(f'{kind}: ESM architecture differs from base')
        if attrs.get('checkpoint_sha256'):
            if attrs['checkpoint_sha256'] != sha:
                raise ValueError(f'{kind}: checkpoint SHA256 differs from base')
        else:
            expected = attrs.get('backbone_path', '')
            if Path(expected).resolve() != checkpoint:
                raise ValueError(f'{kind}: use the ORIGINAL checkpoint path recorded in H5: {expected}')
            if 'last_layer_k_proj_norm' not in attrs:
                raise ValueError(f'{kind}: legacy checkpoint fingerprint missing')
            if norm is not None and not np.isclose(norm, float(attrs['last_layer_k_proj_norm']), rtol=0, atol=2e-5):
                raise ValueError(f'{kind}: checkpoint norm differs; do not mix encoder versions')
        checks.append(kind)
    return dict(checked=checks, checkpoint_sha256=sha,
                legacy_limitation='Old H5 has no checkpoint SHA256. Original absolute path and stored layer norm are checked; these do not prove full historical weight identity.')


def prepare(args):
    if args.max_seq_len < 1:
        raise ValueError('--max_seq_len must be positive')
    prepared = Path(args.prepared_dir)
    sequences = api.load_sequences(args.sequences_json)
    signature = source_signature(args.source_prefix)
    window_attrs = signature['window']['attrs']
    k = int(window_attrs['window_radius_k'])
    planning_k = int(window_attrs.get('trimmed_from_k', k))
    if int(window_attrs.get('window_len', 2*k+1)) != 2*k+1:
        raise ValueError('Base window metadata is inconsistent')
    if any(not rec['attrs'].get('center_long_sequences', False) for rec in signature.values()):
        raise ValueError('This repair expects legacy mutation-centered long-sequence outputs')
    for name in ('backbone_path', 'esm_model', 'last_layer_k_proj_norm'):
        if len({str(rec['attrs'].get(name)) for rec in signature.values()}) != 1:
            raise ValueError(f'Mixed base H5 provenance: {name}')
    with h5py.File(paths(args.source_prefix)['window'], 'r') as handle:
        first = next((obj for obj in handle.values() if isinstance(obj, h5py.Dataset)), None)
        if first is None:
            raise ValueError('Empty base window H5')
        dtype = str(first.dtype)
    tables, pairs_by_id, input_hashes = {}, {}, {}
    required = {'protein_id', 'wt_global_key', 'var_global_key', 'wt_mut_key', 'var_mut_key'}
    for name in TABLES:
        path = prepared / name
        frame = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
        if not required.issubset(frame.columns):
            raise ValueError(f'{name}: use PREPARED tables containing lookup columns, not raw split tables')
        tables[name] = frame
        input_hashes[name] = file_sha(path)
        for column, fallback in [('wt_window_key', 'wt_mut_key'), ('var_window_key', 'var_mut_key'),
                                 ('wt_local_key', 'wt_mut_key')]:
            if column not in frame:
                frame[column] = frame[fallback]
        for row in frame.to_dict('records'):
            pid = row['protein_id']
            mut = row.get('mutations') or row.get('snp', '')
            if pid not in sequences:
                raise ValueError(f'Prepared row has no WT sequence: {pid}')
            key = (pid, mut)
            if key not in pairs_by_id:
                pairs_by_id[key] = make_pair(pid, mut, sequences[pid], args.max_seq_len, planning_k)
    pairs = list(pairs_by_id.values())
    risky = at_risk_proteins(pairs, sequences, args.max_seq_len)
    selected = [p for p in pairs if p['protein_id'] in risky]
    # Unselected rows keep EXACT original lookup strings; selected rows use v2 keys.
    table_summary = {}
    for name, frame in tables.items():
        flags = frame['protein_id'].isin(risky)
        table_summary[name] = dict(rows=len(frame), repair_rows=int(flags.sum()))
        for idx in frame.index[flags]:
            row = frame.loc[idx]
            pair = pairs_by_id[(row['protein_id'], row.get('mutations') or row.get('snp', ''))]
            for col in KEY_COLUMNS:
                frame.loc[idx, col] = pair[col]
    config = dict(protocol=PROTOCOL, base_files=signature,
                  base_fingerprint_policy='absolute paths, sizes, mtimes and H5 attributes; not full H5 SHA256',
                  prepared_sha256=input_hashes, sequences_sha256=file_sha(args.sequences_json),
                  max_seq_len=args.max_seq_len, planning_k=planning_k, window_k=k, dtype=dtype,
                  esm_model=signature['global']['attrs']['esm_model'],
                  selected_pairs_sha256=digest(selected))
    summary = dict(total_unique_pairs=len(pairs), repair_proteins=len(risky),
                   repair_unique_pairs=len(selected), tables=table_summary,
                   saved_window_radius=k, crop_planning_radius=planning_k,
                   multi_crop_pairs=sum(len(p['ranges']) > 1 for p in selected),
                   selection='All pairs of long proteins with ambiguous legacy WT global crops or mismatched multi-site WT contexts. Includes possibly correct last-write rows because the old resume order is not recorded.',
                   labels_splits_rows_changed=False,
                   limitation='Matched distant crops do not model interactions between sites outside the same crop.')
    for rec in signature.values():
        recorded_sequence_path = Path(rec['attrs'].get('sequences_json', '/nonexistent'))
        if recorded_sequence_path.is_file() and file_sha(recorded_sequence_path) != config['sequences_sha256']:
            raise ValueError('Provided sequence JSON differs from the file at the legacy recorded sequence path')
    # Count actual deduplicated forward passes without retaining task strings.
    from paired_embeddings import build_tasks
    task_pairs = [dict(pair) for pair in selected]
    summary['unique_crop_forwards'] = len(build_tasks(task_pairs, sequences))
    return sequences, signature, tables, selected, config, summary


def save_plan(out, tables, selected, config, summary):
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / 'repair_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text())['config'] != config:
        raise ValueError('Existing repair directory belongs to different inputs. Choose a new --out_dir.')
    json_write(plan_path, dict(config=config, summary=summary))
    pair_frame(selected).to_csv(out / 'repair_pairs.tsv', sep='\t', index=False)
    target = out / 'prepared'
    target.mkdir(exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(target / name, sep='\t', index=False)
    print(json.dumps(summary, indent=2))
    print(f'[PLAN] {plan_path}')


def validate_prepared(handles, tables, k, repaired):
    # Full shape/numeric audit, deduplicated across EASY and HARD rows.
    seen = set()
    dimension = None
    for name, frame in tables.items():
        for row in frame.to_dict('records'):
            for side in ('wt', 'var'):
                for kind, col, ndim in [('global', side+'_global_key', 1),
                                         ('local', side+'_mut_key', 1),
                                         ('window', side+'_mut_key', 2)]:
                    key = row[col]
                    if (kind, key) in seen:
                        continue
                    if key not in handles[kind]:
                        raise ValueError(f'{name}: missing {kind}/{key}')
                    arr = handles[kind][key][:]
                    if arr.ndim != ndim or not np.isfinite(arr).all():
                        raise ValueError(f'Invalid {kind}/{key}')
                    dimension = arr.shape[-1] if dimension is None else dimension
                    if arr.shape[-1] != dimension or (kind == 'window' and arr.shape[0] != 2*k+1):
                        raise ValueError(f'Dimension mismatch: {kind}/{key}')
                    seen.add((kind, key))
                mk = row[side+'_mut_key']
                if ('mask', mk) not in seen:
                    mask = handles['window'][f'mask/{mk}'][:]
                    if mask.shape != (2*k+1,) or not mask[k]:
                        raise ValueError(f'Missing/invalid center mask: {mk}')
                    seen.add(('mask', mk))
                mutations = api.parse_mutation_spec(row.get('mutations') or row.get('snp', ''))
                if mutations is None:
                    raise ValueError('Malformed mutations in a prepared row')
                if len(mutations) > 1:
                    for kind, name, shape in [
                        ('local', f'per_site/{mk}', (len(mutations), dimension)),
                        ('window', f'per_site/{mk}', (len(mutations), 2*k+1, dimension)),
                        ('window', f'per_site_mask/{mk}', (len(mutations), 2*k+1)),
                    ]:
                        if (kind, name) not in seen:
                            arr = handles[kind][name][:]
                            if arr.shape != shape or not np.isfinite(arr).all():
                                raise ValueError(f'Invalid combinatorial array: {kind}/{name}')
                            if 'per_site_mask/' in name and not arr[:, k].all():
                                raise ValueError(f'Invalid combinatorial center masks: {name}')
                            seen.add((kind, name))
            if not np.array_equal(handles['window']['mask/'+row['wt_mut_key']][:],
                                  handles['window']['mask/'+row['var_mut_key']][:]):
                raise ValueError(f'{name}: WT/VAR window masks differ')
    context_report = validate_pairs(handles, repaired, k)
    return dict(rows=sum(len(f) for f in tables.values()), unique_arrays_checked=len(seen),
                repaired_context_validation=context_report, status='PASS')


def merge(args, tables, selected, config, summary):
    out = Path(args.out_dir)
    marker = out / 'patch_ready.json'
    if not marker.is_file():
        raise ValueError('Run extract successfully before merge')
    ready = json.loads(marker.read_text())
    if ready['plan_sha256'] != digest(config):
        raise ValueError('Patch/input plan mismatch')
    destination, staging = out / 'merged', out / 'merged.incomplete'
    if destination.exists() or staging.exists():
        raise FileExistsError('Merged destination/staging already exists. Do not overwrite; select a new output or inspect the incomplete copy.')
    patch_prefix = out / 'patch' / 'phase3_seq_phase1'
    for path in paths(patch_prefix).values():
        with h5py.File(path, 'r') as handle:
            if not handle.attrs.get('complete') or handle.attrs.get('fingerprint') != ready['patch_fingerprint']:
                raise ValueError(f'Incomplete or incompatible patch: {path}')
    staging.mkdir()
    (staging / 'embeddings').mkdir()
    prefix = staging / 'embeddings' / 'phase3_seq_phase1'
    for kind, dest in paths(prefix).items():
        source = paths(args.source_prefix)[kind]
        print(f'[COPY] base {kind} -> NEW merged file', flush=True)
        shutil.copyfile(source, dest)
        with h5py.File(dest, 'a') as handle, h5py.File(paths(patch_prefix)[kind], 'r') as patch:
            def copy_dataset(name, obj):
                if not isinstance(obj, h5py.Dataset):
                    return
                if name in handle:
                    raise ValueError(f'Patch collides with a legacy key: {kind}/{name}')
                parent, _, leaf = name.rpartition('/')
                group = handle.require_group(parent) if parent else handle
                patch.copy(obj, group, name=leaf)
            patch.visititems(copy_dataset)
            handle.attrs['paired_repair_protocol'] = PROTOCOL
            handle.attrs['repair_plan_sha256'] = digest(config)
            handle.attrs['patch_checkpoint_sha256'] = ready['checkpoint_sha256']
            handle.attrs['base_provenance_json'] = json.dumps(config['base_files'][kind])
            handle.attrs['complete'] = False
    # Detect source changes during a potentially large copy.
    if source_signature(args.source_prefix) != config['base_files']:
        raise ValueError('Base H5 changed while merging; staged copy has NOT been published')
    with ExitStack() as stack:
        handles = {kind: stack.enter_context(h5py.File(path, 'a')) for kind, path in paths(prefix).items()}
        report = validate_prepared(handles, tables, config['window_k'], selected)
        for handle in handles.values():
            handle.attrs['complete'] = True
    # Preserve original columns and values apart from lookup columns.
    target = staging / 'prepared'
    target.mkdir()
    for name, frame in tables.items():
        original = pd.read_csv(Path(args.prepared_dir) / name, sep='\t', dtype=str, keep_default_na=False)
        nonkeys = [col for col in original.columns if col not in KEY_COLUMNS]
        if not original[nonkeys].equals(frame[nonkeys]) or len(frame) != len(original):
            raise ValueError('Unexpected change to labels, split membership or row metadata')
        frame.to_csv(target / name, sep='\t', index=False)
    json_write(staging / 'validation.json', report)
    json_write(staging / 'provenance.json', dict(config=config, patch=ready, summary=summary))
    staging.rename(destination)
    print(f'[READY] {destination}')
    print('[INPUTS] use merged/prepared together with merged/embeddings; keep GO embeddings unchanged')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('plan', 'extract', 'merge'))
    parser.add_argument('--prepared_dir', required=True)
    parser.add_argument('--sequences_json', required=True)
    parser.add_argument('--source_prefix', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--backbone')
    parser.add_argument('--max_seq_len', type=int, default=1022)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--cuda', default=None, help='GPU index, cuda:N, mps or cpu')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    sequences, signature, tables, selected, config, summary = prepare(args)
    save_plan(Path(args.out_dir), tables, selected, config, summary)
    if args.step == 'plan':
        return
    if not selected:
        raise ValueError('No risky contexts found; nothing to repair')
    if args.step == 'merge':
        merge(args, tables, selected, config, summary)
        return
    if not args.backbone or not Path(args.backbone).is_file():
        raise ValueError('extract needs the SAME existing trained --backbone, not a newly trained checkpoint')
    proof = legacy_checkpoint_check(signature, args.backbone, config['esm_model'])
    print('[PROVENANCE] ' + proof['legacy_limitation'], flush=True)
    patch_config = dict(config, checkpoint_sha256=proof['checkpoint_sha256'])
    out = Path(args.out_dir)
    marker = out / 'patch_ready.json'
    if marker.exists():
        marker.unlink()  # this NEW repair marker only; failed reruns cannot look ready
    extract(selected, sequences, out / 'patch' / 'phase3_seq_phase1', patch_config,
            args.backbone, config['esm_model'], torch.device(api.pick_device(args.cuda)),
            args.batch_size, config['window_k'], config['dtype'], args.max_seq_len, args.resume,
            base_validator=lambda norm: legacy_checkpoint_check(signature, args.backbone, config['esm_model'], norm))
    if source_signature(args.source_prefix) != signature:
        raise ValueError('Base files changed during extraction')
    json_write(marker, dict(plan_sha256=digest(config), patch_fingerprint=digest(patch_config),
                           checkpoint_sha256=proof['checkpoint_sha256'], legacy_check=proof))
    print('[PATCH READY] Next: run merge on CPU with the same path arguments.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError, KeyError) as exc:
        sys.exit(f'[ERROR] {exc}')
