"""Shared crop planner and writer for full extraction and incremental repair.

Coordinates are 0-based, half-open in metadata; mutation positions remain 1-based.
This module never changes labels/splits and never trains encoder parameters.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

import extract_multiscale_embeddings as api
tqdm = api.tqdm

PROTOCOL = 'contvar-paired-crop-v2'
KINDS = ('global', 'local', 'window')
KEY_COLUMNS = ('wt_global_key', 'var_global_key', 'wt_mut_key', 'var_mut_key',
               'wt_local_key', 'wt_window_key', 'var_window_key')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def paths(prefix):
    return {kind: Path(f'{prefix}_{kind}.h5') for kind in KINDS}


def json_write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def crop_plan(seq, positions, max_len=1022, planning_k=16, center_long=True):
    """Same plan for both genotypes, including multiplicities in multi-crop means."""
    if not positions or len(set(positions)) != len(positions):
        raise ValueError('Mutation positions must be nonempty and unique')
    if not all(1 <= p <= len(seq) for p in positions):
        raise ValueError('Mutation outside full sequence')
    if len(seq) <= max_len or not center_long:
        ranges = [(0, min(len(seq), max_len))]
        groups = [list(positions)]
    elif api.positions_fit_in_single_crop(positions, max_len, planning_k):
        cropped, start = api.crop_sequence_around_positions(seq, positions, max_len, True)
        ranges, groups = [(start, start + len(cropped))], [list(positions)]
    else:
        ranges, groups = [], []
        for pos in positions:
            cropped, start = api.crop_sequence_around_positions(seq, [pos], max_len, True)
            ranges.append((start, start + len(cropped)))
            groups.append([pos])
    for (start, end), group in zip(ranges, groups):
        if not all(start < p <= end for p in group):
            raise ValueError('Mutation not covered; enable --center_long_sequences')
    return ranges, groups


def make_pair(pid, mutations, seq, max_len=1022, planning_k=16, center_long=True,
              contextual_keys=True):
    parsed = api.parse_mutation_spec(mutations)
    if parsed is None:
        raise ValueError(f'{pid}: malformed or repeated mutation positions: {mutations}')
    if any(p > len(seq) or seq[p - 1] != wt for wt, p, _ in parsed):
        raise ValueError(f'{pid}/{mutations}: WT residue or position mismatch')
    positions = [p for _, p, _ in parsed]
    ranges, groups = crop_plan(seq, positions, max_len, planning_k, center_long)
    token = digest({'positions': positions, 'ranges': ranges, 'groups': groups})[:20]
    old_wt = pid + '_' + ';'.join(map(str, positions))
    var = f'{pid}_{mutations}'
    # Short proteins retain the existing public key contract.
    contextual = contextual_keys and len(seq) > max_len
    if contextual:
        if len(ranges) == 1:
            start, end = ranges[0]
            wt_g = f'{pid}__crop_{start + 1}_{end}'
        else:
            wt_g = f'{pid}__paired_{token}'
        wt_m = f'{old_wt}__paired_{token}'
        var_g = var_m = f'{var}__paired_{token}'
    else:
        wt_g, wt_m, var_g, var_m = pid, old_wt, var, var
    return dict(protein_id=pid, mutations=mutations, variant_key=var,
                positions=positions, ranges=ranges, groups=groups,
                n_mutations=len(positions), sequence_length=len(seq),
                wt_global_key=wt_g, var_global_key=var_g,
                wt_mut_key=wt_m, var_mut_key=var_m, wt_local_key=wt_m,
                wt_window_key=wt_m, var_window_key=var_m)


def at_risk_proteins(pairs, sequences, max_len=1022):
    """Repair every pair of an ambiguous protein, independent of old resume order.

    Also include shared multi-site contexts that differ from legacy WT site crops.
    The earlier 628-protein audit counted mismatches assuming a particular last
    write; this conservative set does not assume which write survived.
    """
    single_ranges = {}
    risky = set()
    for pair in pairs:
        pid = pair['protein_id']
        if len(sequences[pid]) <= max_len:
            continue
        observed = single_ranges.setdefault(pid, set())
        for pos in pair['positions']:
            c, start = api.crop_sequence_around_positions(sequences[pid], [pos], max_len, True)
            legacy_range = (start, start + len(c))
            observed.add(legacy_range)
            assigned = next(r for r, group in zip(pair['ranges'], pair['groups']) if pos in group)
            if tuple(assigned) != legacy_range:
                risky.add(pid)
        if len(observed) > 1:
            risky.add(pid)
    return risky


def pair_frame(pairs):
    records = []
    for pair in pairs:
        row = {k: v for k, v in pair.items() if k not in ('positions', 'ranges', 'groups')}
        row['positions_1based'] = json.dumps(pair['positions'])
        row['crop_ranges_0based'] = json.dumps(pair['ranges'])
        row['multi_crop'] = len(pair['ranges']) > 1
        records.append(row)
    return pd.DataFrame(records)


def build_tasks(pairs, sequences):
    tasks = {}
    for pair in pairs:
        pid, var = pair['protein_id'], pair['variant_key']
        for side in ('wt', 'var'):
            seq = sequences[pid] if side == 'wt' else api.apply_mutations(
                sequences[pid], api.parse_mutation_spec(pair['mutations']))
            sequence_id = pid if side == 'wt' else var
            ids = []
            for span, positions in zip(pair['ranges'], pair['groups']):
                key = digest([side, sequence_id, span])
                ids.append(key)
                if key not in tasks:
                    tasks[key] = dict(key=key, sequence=seq, span=span, positions=set())
                tasks[key]['positions'].update(positions)
            pair[side + '_tasks'] = ids
    for task in tasks.values():
        task['positions'] = sorted(task['positions'])
    return tasks


def task_complete(group, task, k):
    if not group.attrs.get('complete', False):
        return False
    if not all(name in group for name in ('positions', 'global', 'sites', 'windows', 'masks')):
        return False
    if list(group['positions'][:]) != task['positions']:
        return False
    n = len(task['positions'])
    d = group['global'].shape[0]
    return (group['sites'].shape == (n, d) and group['windows'].shape == (n, 2*k+1, d)
            and group['masks'].shape == (n, 2*k+1))


def put(handle, key, array, pair, role):
    if key in handle:
        # Keys may be shared by several pairs, but never by different crop ranges.
        old = handle[key]
        ranges = json.dumps(pair['ranges'])
        if old.attrs.get('crop_ranges_0based') != ranges or old.shape != array.shape:
            raise ValueError(f'Context/key collision: {key}')
        return
    ds = handle.create_dataset(key, data=array)
    ds.attrs['crop_ranges_0based'] = json.dumps(pair['ranges'])
    ds.attrs['paired_protocol'] = PROTOCOL
    ds.attrs['role'] = role


def write_side(handles, cache, pair, side, k, dtype):
    globs, sites, wins, masks = [], [], [], []
    by_pos = {}
    for task_id, wanted in zip(pair[side + '_tasks'], pair['groups']):
        rec = cache[task_id]
        globs.append(rec['global'][:])
        index = {int(p): i for i, p in enumerate(rec['positions'][:])}
        for pos in wanted:
            i = index[pos]
            by_pos[pos] = (rec['sites'][i], rec['windows'][i], rec['masks'][i])
    for pos in pair['positions']:
        s, w, m = by_pos[pos]
        sites.append(s); wins.append(w); masks.append(m)
    sites, wins, masks = np.stack(sites), np.stack(wins), np.stack(masks).astype(bool)
    mean_win, mean_mask = api.masked_mean_windows(wins, masks)
    gkey, mkey = pair[side + '_global_key'], pair[side + '_mut_key']
    hg, hl, hw = (handles[t] for t in KINDS)
    put(hg, gkey, np.mean(globs, axis=0).astype(np.float32), pair, side)
    put(hl, mkey, sites.mean(axis=0).astype(np.float32), pair, side)
    put(hw, mkey, mean_win.astype(dtype), pair, side)
    put(hw.require_group('mask'), mkey, mean_mask, pair, side)
    if len(sites) > 1:
        put(hl.require_group('per_site'), mkey, sites.astype(np.float32), pair, side)
        put(hw.require_group('per_site'), mkey, wins.astype(dtype), pair, side)
        put(hw.require_group('per_site_mask'), mkey, masks, pair, side)
        for pos, s, w, m in zip(pair['positions'], sites, wins, masks):
            key = f'{mkey}@{pos}'
            put(hl, key, s.astype(np.float32), pair, side)
            put(hw, key, w.astype(dtype), pair, side)
            put(hw.require_group('mask'), key, m, pair, side)


def validate_pairs(handles, pairs, k, require_context=True):
    """Validate every unique lookup, not just a sampled batch or key presence."""
    checked = set()
    dim = None
    for pair in pairs:
        masks = []
        for side in ('wt', 'var'):
            g, m = pair[side + '_global_key'], pair[side + '_mut_key']
            entries = [('global', g, 1), ('local', m, 1), ('window', m, 2),
                       ('window', f'mask/{m}', 1)]
            if pair['n_mutations'] > 1:
                entries += [('local', f'per_site/{m}', 2),
                            ('window', f'per_site/{m}', 3),
                            ('window', f'per_site_mask/{m}', 2)]
            for kind, key, ndim in entries:
                handle = handles[kind]
                if key not in handle:
                    raise ValueError(f'Missing {kind} lookup: {key}')
                ds = handle[key]
                if require_context and ds.attrs.get('crop_ranges_0based') != json.dumps(pair['ranges']):
                    raise ValueError(f'WT/VAR crop metadata mismatch: {kind}/{key}')
                if (kind, key) in checked:
                    continue
                arr = ds[:]
                if arr.ndim != ndim or not np.isfinite(arr).all():
                    raise ValueError(f'Invalid shape/numeric data: {kind}/{key}')
                if 'mask/' not in key and 'per_site_mask/' not in key:
                    dim = arr.shape[-1] if dim is None else dim
                    if arr.shape[-1] != dim:
                        raise ValueError(f'Inconsistent embedding dimension: {key}')
                if kind == 'window' and arr.shape[-1 if arr.dtype == bool else -2] != 2*k+1:
                    raise ValueError(f'Inconsistent window length: {key}')
                if '/per_site/' in '/' + key or key.startswith('per_site_mask/'):
                    if arr.shape[0] != pair['n_mutations']:
                        raise ValueError(f'Wrong number of mutation sites: {key}')
                checked.add((kind, key))
            masks.append(handles['window'][f'mask/{m}'][:])
            if pair['n_mutations'] > 1:
                ps = handles['window'][f'per_site_mask/{m}'][:]
                if not ps[:, k].all():
                    raise ValueError(f'Mutation site has invalid mask: {m}')
        if not np.array_equal(*masks):
            raise ValueError(f'WT/VAR masks differ: {pair["variant_key"]}')
        if not masks[0][k]:
            raise ValueError('Mutation-site center mask is invalid')
        if pair['n_mutations'] > 1:
            if not np.array_equal(handles['window']['per_site_mask/' + pair['wt_mut_key']][:],
                                  handles['window']['per_site_mask/' + pair['var_mut_key']][:]):
                raise ValueError('WT/VAR per-site masks differ')
    return {'pairs': len(pairs), 'unique_arrays_checked': len(checked), 'embedding_dim': dim}


def extract(pairs, sequences, prefix, config, checkpoint, esm_model, device,
            batch_size=4, k=16, dtype='float16', max_len=1022, resume=False,
            model_loader=None, base_validator=None):
    """Deduplicated crop cache permits interruption/resume without changing contexts."""
    if batch_size < 1 or k < 0 or 2*k+1 > max_len:
        raise ValueError('Invalid batch size/window radius/max sequence length')
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = digest(config)
    outputs = paths(prefix)
    cache_path = Path(f'{prefix}_crop_cache.h5')
    for path in [*outputs.values(), cache_path]:
        if path.exists():
            if not resume:
                raise FileExistsError(f'Refusing to overwrite {path}; use --resume for this same plan')
            with h5py.File(path, 'r') as handle:
                if handle.attrs.get('fingerprint') != fingerprint:
                    raise ValueError(f'Resume provenance mismatch: {path}')
    tasks = build_tasks(pairs, sequences)
    loader = model_loader or api.load_esm2_model
    model, alphabet = loader(esm_model)
    if model_loader is None:
        model = api.load_backbone_if_given(model, checkpoint, device)
    model = model.to(device).eval()
    norm = float(model.layers[-1].self_attn.k_proj.weight.detach().float().norm())
    if base_validator:
        base_validator(norm)
    print(f'[MODEL] inference only; checkpoint SHA256={config.get("checkpoint_sha256")}')
    print(f'[PLAN] {len(pairs):,} paired genotypes; {len(tasks):,} unique crop forwards')
    with ExitStack() as stack:
        handles = {kind: stack.enter_context(h5py.File(path, 'a')) for kind, path in outputs.items()}
        cache = stack.enter_context(h5py.File(cache_path, 'a'))
        for handle in [*handles.values(), cache]:
            handle.attrs['fingerprint'] = fingerprint
            handle.attrs['paired_protocol'] = PROTOCOL
            handle.attrs['config_json'] = json.dumps(config, sort_keys=True)
            handle.attrs['checkpoint_sha256'] = config.get('checkpoint_sha256', '')
            handle.attrs['esm_model'] = esm_model
            handle.attrs['backbone_path'] = str(checkpoint) if checkpoint else 'raw_esm'
            handle.attrs['last_layer_k_proj_norm'] = norm
            handle.attrs['complete'] = False
        handles['window'].attrs.update(window_radius_k=k, window_len=2*k+1,
                                       center_index=k, embed_dim=model.embed_dim)
        remaining = [t for t in tasks.values() if t['key'] not in cache or not task_complete(cache[t['key']], t, k)]
        remaining.sort(key=lambda t: t['span'][1] - t['span'][0])
        for start in tqdm(range(0, len(remaining), batch_size), desc='Paired crop inference'):
            chunk = remaining[start:start+batch_size]
            batch = [(t['key'], t['sequence'], t['positions']) for t in chunk]
            gs, ss, ws, ms = api.forward_multiscale_batch(
                model, alphabet.get_batch_converter(), alphabet, batch, device,
                max_len, k, crop_ranges=[t['span'] for t in chunk])
            for i, task in enumerate(chunk):
                key = task['key']
                if key in cache:
                    del cache[key]
                rec = cache.create_group(key)
                for name, arr in [('positions', task['positions']), ('global', gs[i]),
                                  ('sites', ss[i]), ('windows', ws[i]), ('masks', ms[i])]:
                    rec.create_dataset(name, data=arr)
                rec.attrs['complete'] = True
            cache.flush()
        # Assembly is restarted safely after an interruption; incomplete output keys
        # are deleted only inside these new protocol outputs, never in base H5s.
        for handle in handles.values():
            for key in list(handle):
                del handle[key]
        for pair in tqdm(pairs, desc='Assembling paired lookups'):
            for side in ('wt', 'var'):
                write_side(handles, cache, pair, side, k, np.dtype(dtype))
        report = validate_pairs(handles, pairs, k)
        for handle in [*handles.values(), cache]:
            handle.attrs['complete'] = True
        json_write(f'{prefix}_validation.json', report)
    pair_frame(pairs).to_csv(f'{prefix}_lookup.tsv', sep='\t', index=False)
    print(f'[PASS] {report}')
    return report


def run_main(args):
    if args.jobs != 'both':
        raise ValueError('Paired extraction requires --jobs both; partial WT-only files cannot be marked paired-ready')
    if args.window_k < 0 or args.max_seq_len < 1:
        raise ValueError('Invalid extraction dimensions')
    sequences = api.load_sequences(args.sequences_json)
    _, _, variants, audit = api.collect_jobs(Path(args.dataset_dir), sequences,
                                           args.max_seq_len, args.center_long_sequences)
    pairs = [make_pair(pid, mut, sequences[pid], args.max_seq_len, args.window_k,
                       args.center_long_sequences) for _, pid, mut, _ in variants]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError('--limit must be positive')
        pairs = pairs[:args.limit]
        audit['smoke_test_only'] = True
    if not pairs:
        raise ValueError('No valid variant pairs to extract')
    config = dict(protocol=PROTOCOL, checkpoint_sha256=file_sha(args.backbone) if args.backbone else 'raw_esm',
                  sequences_sha256=file_sha(args.sequences_json), dataset_sha256={
                      name: file_sha(Path(args.dataset_dir) / name) for name in audit['tsv_files']},
                  max_seq_len=args.max_seq_len, planning_k=args.window_k, window_k=args.window_k,
                  dtype=args.window_dtype, center_long=args.center_long_sequences,
                  esm_model=args.esm_model, pair_spec_sha256=digest(pairs))
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    extract(pairs, sequences, args.out_prefix, config, args.backbone, args.esm_model,
            torch.device(api.pick_device(args.cuda)), args.batch_size, args.window_k,
            args.window_dtype, args.max_seq_len, args.resume)
    json_write(f'{args.out_prefix}_input_audit.json', audit)
    if args.prepared_dir:
        if args.limit is not None:
            raise ValueError('A smoke-test subset cannot rebind full prepared tables')
        rebind_prepared(args.prepared_dir, args.prepared_out_dir or f'{args.out_prefix}_prepared', pairs)
    print(f'[LOOKUPS] {args.out_prefix}_lookup.tsv (required for decoder input keys)')


def rebind_prepared(source_dir, output_dir, pairs):
    """Publish new decoder tables only when every original row has a paired lookup."""
    source, target = Path(source_dir), Path(output_dir)
    if target.exists() or target.resolve() == source.resolve():
        raise FileExistsError('Prepared output must be a NEW directory')
    lookup = {(p['protein_id'], p['mutations']): p for p in pairs}
    tables = {}
    for family in ('easy', 'hard'):
        for split in ('train', 'val', 'test'):
            name = f'{family}_{split}.tsv'
            frame = pd.read_csv(source/name, sep='\t', dtype=str, keep_default_na=False)
            mappings = []
            for row in frame.to_dict('records'):
                key = (row['protein_id'], row.get('mutations') or row.get('snp', ''))
                if key not in lookup:
                    raise ValueError(f'{name}: no new paired lookup for {key}')
                mappings.append(lookup[key])
            for col in KEY_COLUMNS:
                frame[col] = [p[col] for p in mappings]
            tables[name] = frame
    staging = target.with_name(target.name + '.incomplete')
    staging.mkdir(parents=True, exist_ok=False)
    for name, frame in tables.items():
        frame.to_csv(staging/name, sep='\t', index=False)
    staging.rename(target)
    print(f'[PREPARED] {target}; labels, row order and splits retained')
