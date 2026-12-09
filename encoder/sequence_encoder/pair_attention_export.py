"""Pair-specific global extraction and a new decoder-compatible First1022 package.

The backbone is frozen, so original site/window H5s are copied byte-for-byte.
Only global readouts and their two prepared-table lookup columns are replaced.
"""
from __future__ import annotations
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
import pandas as pd
import torch

import pair_attention_data as data
from pair_attention_pooling import PairAttentionPooler, PROTOCOL, read_pairs
import extract_multiscale_embeddings as api
import first1022_pipeline as first
import paired_embeddings as paired

PACKAGE_PROTOCOL = 'contvar-fixed-first1022-pair-attention-v1'
FOLDER = 'embeddings_v5_win7_mean'  # Existing decoder contract; mean names the SOURCE checkpoint's window training.
FILES = dict(global_='phase3_seq_phase1_global.h5', local='phase3_seq_phase1_local.h5', window='phase3_seq_phase1_window.h5')


def read_source(root, expected_backbone=None):
    root = Path(root).resolve()
    ready = json.loads((root/'metadata/PACKAGE_READY.json').read_text())
    manifest = json.loads((root/'metadata/package_manifest.json').read_text())
    if ready.get('status') != 'PASS' or ready.get('protocol') != first.PROTOCOL or manifest.get('protocol') != first.PROTOCOL:
        raise ValueError('Use the validated fixed-first1022 mean package as the input; not a crop package')
    sequences = api.load_sequences(root/'uniprot_dict.json')
    if data.sha(root/'uniprot_dict.json') != manifest['files']['uniprot_dict.json']['sha256']:
        raise ValueError('Source sequences differ from their manifest')
    tables = {}
    for name in first.TABLES:
        path = root/first.PREP/name
        if data.sha(path) != manifest['files'][f'{first.PREP}/{name}']['sha256']:
            raise ValueError(f'Source prepared table changed: {name}')
        frame = first.read_table(path)
        if frame.empty or not frame.sample_id.is_unique:
            raise ValueError(f'Empty table or duplicate sample IDs: {name}')
        tables[name] = frame
    backbones = set()
    for name in FILES.values():
        with h5py.File(root/FOLDER/name, 'r') as h:
            if (not h.attrs.get('complete') or h.attrs.get('representation_protocol') != first.PROTOCOL
                    or int(h.attrs.get('max_seq_len', 0)) != 1022 or bool(h.attrs.get('center_long_sequences', True))):
                raise ValueError(f'Input H5 is not a complete fixed-prefix representation: {name}')
            backbones.add(str(h.attrs.get('checkpoint_sha256')))
    if len(backbones) != 1 or (expected_backbone is not None and backbones != {expected_backbone}):
        raise ValueError('The adapter backbone and source site/window backbone must be identical')
    return tables, sequences, manifest, backbones.pop()


def build_pairs(tables, sequences):
    pairs, original = {}, {}
    for name, frame in tables.items():
        for row in frame.to_dict('records'):
            pid, mut = row['protein_id'], first.mutation(row)
            parsed = api.parse_mutation_spec(mut)
            if parsed is None or pid not in sequences:
                raise ValueError(f'Invalid genotype: {pid}/{mut}')
            parsed = sorted(parsed, key=lambda s: s[1])
            canonical = ';'.join(f'{w}{p}{v}' for w, p, v in parsed)
            seq = sequences[pid]
            if any(p > min(len(seq), 1022) or seq[p-1] != w or w == v for w, p, v in parsed):
                raise ValueError(f'Invalid/out-of-prefix mutation: {pid}/{mut}')
            if int(row.get('n_mutations', len(parsed))) != len(parsed):
                raise ValueError('Mutation count disagrees with genotype')
            key = (pid, canonical)
            token = data.digest([pid, canonical])[:24]
            item = dict(protein_id=pid, mutations=canonical, positions=[p-1 for _, p, _ in parsed],
                        wt_global_key=f'{pid}__pairq_{token}__wt', var_global_key=f'{pid}__pairq_{token}__var')
            pairs[key] = item
            original[(pid, mut)] = key
    return list(pairs.values()), {k: pairs[v] for k, v in original.items()}


def verification_pairs(tables, sequences):
    out = {}
    for frame in tables.values():
        for row in frame.to_dict('records'):
            key = (row['protein_id'], first.mutation(row))
            if key not in out:
                pair = paired.make_pair(*key, sequences[key[0]], max_len=1022, planning_k=3,
                                        center_long=False, contextual_keys=False)
                for col in paired.KEY_COLUMNS:
                    pair[col] = row[col]
                out[key] = pair
    return list(out.values())


def adapter_from_checkpoint(path, device):
    ckpt = data.load_checkpoint(path)
    if ckpt.get('protocol') != PROTOCOL or ckpt.get('frozen_backbone') is not True:
        raise ValueError('Expected a frozen-backbone pair-pooling adapter checkpoint')
    mode = ckpt.get('global_pooling')
    if mode == 'pair_attention':
        pooler = PairAttentionPooler(**ckpt['pooler_config']).to(device)
        pooler.load_state_dict(ckpt['global_pooler_state_dict'], strict=True)
        pooler.eval()
    elif mode == 'mean':
        pooler = None
    else:
        raise ValueError('Unrecognized pooling in adapter checkpoint')
    return pooler, ckpt


def extract(args, model_loader=None):
    device = data.choose_device(args.cuda)
    pooler, adapter = adapter_from_checkpoint(args.adapter, device)
    if data.sha(args.backbone) != adapter['backbone_sha256']:
        raise ValueError('Backbone checkpoint differs from the adapter training source')
    tables, sequences, manifest, backbone_sha = read_source(args.base_package, adapter['backbone_sha256'])
    pairs, _ = build_pairs(tables, sequences)
    config = dict(protocol=PACKAGE_PROTOCOL, backbone_sha256=backbone_sha, adapter_sha256=data.sha(args.adapter),
                  source_manifest_sha256=data.sha(Path(args.base_package)/'metadata/package_manifest.json'),
                  pair_plan_sha256=data.digest(pairs), global_pooling=adapter['global_pooling'], max_seq_len=1022,
                  pooler_source_sha256=data.sha(Path(__file__).with_name('pair_attention_pooling.py')),
                  runtime_source_sha256=data.sha(Path(data.__file__)),
                  esm_loader_sha256=data.sha(data.HERE/'phase_0_go_pretrained/go_model.py'),
                  torch_version=str(torch.__version__),
                  export_source_sha256=data.sha(Path(__file__)), inference_precision='float32_no_autocast')
    fingerprint = data.digest(config)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    path = work/'global_pair_attention.h5'
    if path.exists():
        if not args.resume:
            raise FileExistsError('Global output exists; use --resume with identical inputs/weights')
        with h5py.File(path, 'r') as h:
            if h.attrs.get('fingerprint') != fingerprint:
                raise ValueError('Global inference resume provenance mismatch')
    grouped = defaultdict(list)
    for p in pairs:
        grouped[p['protein_id']].append(p)
    with h5py.File(path, 'a') as h:
        h.attrs.update(fingerprint=fingerprint, config_json=json.dumps(config, sort_keys=True), complete=False,
                       representation_protocol=PACKAGE_PROTOCOL, checkpoint_sha256=backbone_sha,
                       adapter_sha256=config['adapter_sha256'], global_pooling=adapter['global_pooling'],
                       max_seq_len=1022, center_long_sequences=False, embedding_dim=adapter['embedding_dim'])
        def complete(pair):
            for side in ('wt', 'var'):
                key = pair[side+'_global_key']
                if key not in h:
                    return False
                ds = h[key]
                if not ds.attrs.get('complete'):
                    return False
                if ds.shape != (adapter['embedding_dim'],) or not np.isfinite(ds[:]).all():
                    raise ValueError(f'Invalid resumed global vector: {key}')
            return True
        remaining = {pid: [p for p in ps if not complete(p)] for pid, ps in grouped.items()}
        remaining = {pid: ps for pid, ps in remaining.items() if ps}
        if remaining:
            model, alphabet, base = data.load_frozen_esm(args.backbone, device, loader=model_loader)
            if model.embed_dim != adapter['embedding_dim']:
                raise ValueError('Adapter and backbone embedding dimension mismatch')
            del base
            done, total = 0, sum(len(ps) for ps in remaining.values())
            print(f'[EXTRACT] {total:,} remaining genotypes; WT encoded once per protein; fixed prefix', flush=True)
            for pid in sorted(remaining):
                wtseq = sequences[pid][:1022]
                w = data.encode_residues(model, alphabet, [wtseq], device, 1)[0]
                ps = remaining[pid]
                for start in range(0, len(ps), args.batch_size):
                    chunk = ps[start:start+args.batch_size]
                    variants = [api.apply_mutations(wtseq, api.parse_mutation_spec(p['mutations'])) for p in chunk]
                    vs = data.encode_residues(model, alphabet, variants, device, args.batch_size)
                    with torch.no_grad():
                        gw, gv = read_pairs(pooler, [w]*len(chunk), vs, [p['positions'] for p in chunk], device)
                    for i, pair in enumerate(chunk):
                        for side, values in (('wt', gw), ('var', gv)):
                            key, arr = pair[side+'_global_key'], values[i].detach().cpu().numpy().astype(np.float32)
                            if not np.isfinite(arr).all():
                                raise ValueError('Non-finite global attention output')
                            if key in h:
                                if h[key].shape != arr.shape:
                                    raise ValueError('Incomplete global shape mismatch')
                                h[key][...] = arr
                            else:
                                h.create_dataset(key, data=arr)
                            h[key].attrs.update(complete=True, crop_ranges_0based=json.dumps([[0, len(wtseq)]]),
                                                role=side, protein_id=pid, mutations=pair['mutations'])
                    h.flush()
                    done += len(chunk)
                    if done == total or done % 100 < args.batch_size:
                        print(f'[EXTRACT] {done:,}/{total:,}', flush=True)
        for p in pairs:
            if not complete(p):
                raise ValueError('An output pair is incomplete')
        h.attrs['complete'] = True
    pd.DataFrame(pairs).assign(positions_1based=lambda x:x.positions.map(lambda a:json.dumps([p+1 for p in a]))).drop(columns='positions').to_csv(work/'global_lookup.tsv', sep='\t', index=False)
    report = dict(status='PASS', config=config, fingerprint=fingerprint, pairs=len(pairs), embedding_dim=adapter['embedding_dim'],
                  adapter_selected_epoch=adapter['epoch'], output=str(path), output_sha256=data.sha(path))
    data.write_json(work/'global_validation.json', report)
    print(f'[GLOBAL PASS] {len(pairs):,} complete pairs -> {path}', flush=True)
    return report


def copy_checked(source, target, expected_sha):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if data.sha(target) != expected_sha:
        raise ValueError(f'Copied source file differs from the input manifest: {source}')


def export_package(args):
    source, out, work = Path(args.base_package).resolve(), Path(args.package_out).resolve(), Path(args.work_dir)
    if out == source or source in out.parents or out in source.parents or out.exists():
        raise FileExistsError('Export requires a NEW directory separate from the original package')
    staging = out.with_name(out.name+'.incomplete')
    if staging.exists():
        raise FileExistsError('An incomplete export exists; preserve it and choose a new output directory')
    validation = json.loads((work/'global_validation.json').read_text())
    if validation.get('status') != 'PASS' or data.sha(work/'global_pair_attention.h5') != validation['output_sha256']:
        raise ValueError('Global output has not passed validation or changed after extraction')
    if validation['config']['adapter_sha256'] != data.sha(args.adapter):
        raise ValueError('The adapter differs from the extraction run')
    tables, sequences, source_manifest, backbone_sha = read_source(source, validation['config']['backbone_sha256'])
    if data.sha(source/'metadata/package_manifest.json') != validation['config']['source_manifest_sha256']:
        raise ValueError('Source package changed since global extraction')
    pairs, mapping = build_pairs(tables, sequences)
    if data.digest(pairs) != validation['config']['pair_plan_sha256']:
        raise ValueError('Prepared cohort differs from global extraction')
    staging.mkdir(parents=True)
    # Copy immutable local/window outputs; all checksums are verified against the source manifest.
    for rel in (f'{FOLDER}/{FILES["local"]}', f'{FOLDER}/{FILES["window"]}',
                'go_terms_embeddings_anc2vec.npz', 'uniprot_dict.json'):
        print(f'[COPY] {rel}', flush=True)
        copy_checked(source/rel, staging/rel, source_manifest['files'][rel]['sha256'])
    for directory in (first.PREP, first.RAW):
        for path in sorted((source/directory).rglob('*')):
            if not path.is_file() or path.name == '.DS_Store':
                continue
            rel = str(path.relative_to(source))
            if rel not in source_manifest['files']:
                raise ValueError(f'Unmanifested source table: {rel}')
            copy_checked(path, staging/rel, source_manifest['files'][rel]['sha256'])
            if path.suffix == '.tsv':
                frame = first.read_table(path)
                # Raw multiclass/parallel files may have no embedding keys at all.
                for side in ('wt', 'var'):
                    col = side+'_global_key'
                    if col in frame:
                        frame[col] = [mapping[(r['protein_id'], first.mutation(r))][col] for r in frame.to_dict('records')]
                frame.to_csv(staging/rel, sep='\t', index=False)
    global_dst = staging/FOLDER/FILES['global_']
    copy_checked(work/'global_pair_attention.h5', global_dst, validation['output_sha256'])
    metadata = staging/'metadata'
    metadata.mkdir()
    shutil.copyfile(work/'global_lookup.tsv', metadata/'global_lookup.tsv')
    data.write_json(metadata/'global_validation.json', validation)
    shutil.copyfile(source/'metadata/package_manifest.json', metadata/'source_first1022_package_manifest.json')
    shutil.copyfile(source/'metadata/input_manifest.json', metadata/'source_first1022_input_manifest.json')
    shutil.copyfile(args.adapter, metadata/'pooling_adapter.pt')
    (staging/'README.md').write_text(package_readme())
    unchanged = {rel: source_manifest['files'][rel]['sha256'] for rel in
        (f'{FOLDER}/{FILES["local"]}', f'{FOLDER}/{FILES["window"]}', 'go_terms_embeddings_anc2vec.npz', 'uniprot_dict.json')}
    checksums = {str(p.relative_to(staging)):dict(bytes=p.stat().st_size, sha256=data.sha(p))
                 for p in sorted(staging.rglob('*')) if p.is_file()}
    data.write_json(metadata/'package_manifest.json', dict(protocol=PACKAGE_PROTOCOL, global_pooling=validation['config']['global_pooling'],
        backbone_sha256=backbone_sha, adapter_sha256=data.sha(args.adapter), source_package=str(source),
        source_manifest_sha256=validation['config']['source_manifest_sha256'], unchanged_files=unchanged,
        changed_prepared_columns=['wt_global_key', 'var_global_key'], files=checksums))
    verify_package(staging)
    staging.rename(out)
    print(f'[PACKAGE READY] {out}; source package unchanged', flush=True)
    return out


def verify_package(root):
    root = Path(root)
    manifest = json.loads((root/'metadata/package_manifest.json').read_text())
    if manifest.get('protocol') != PACKAGE_PROTOCOL:
        raise ValueError('Not a pair-attention export; original mean packages must use their own validator')
    # This package is ours, not the source. Invalidate a stale PASS before checking.
    data.write_json(root/'metadata/PACKAGE_READY.json', dict(status='CHECKING', protocol=PACKAGE_PROTOCOL))
    for rel, rec in manifest['files'].items():
        print(f'[VERIFY PACKAGE] {rel}', flush=True)
        p = root/rel
        if not p.is_file() or p.stat().st_size != rec['bytes'] or data.sha(p) != rec['sha256']:
            raise ValueError(f'Package checksum mismatch: {rel}')
    for rel, expected in manifest['unchanged_files'].items():
        if manifest['files'][rel]['sha256'] != expected:
            raise ValueError(f'A supposedly unchanged source feature was modified: {rel}')
    tables = {name:first.read_table(root/first.PREP/name) for name in first.TABLES}
    sequences = api.load_sequences(root/'uniprot_dict.json')
    _, mapping = build_pairs(tables, sequences)
    for frame in tables.values():
        for r in frame.to_dict('records'):
            p = mapping[(r['protein_id'], first.mutation(r))]
            if any(r[s+'_global_key'] != p[s+'_global_key'] for s in ('wt', 'var')):
                raise ValueError('Prepared global keys are not pair-specific')
    with ExitStack() as stack:
        handles = {kind:stack.enter_context(h5py.File(root/FOLDER/f'phase3_seq_phase1_{kind}.h5', 'r'))
                   for kind in ('global', 'local', 'window')}
        if not handles['global'].attrs.get('complete') or handles['global'].attrs.get('representation_protocol') != PACKAGE_PROTOCOL:
            raise ValueError('Incomplete or mismatched global H5')
        print('[VERIFY LOOKUPS] global/site/window, boundary masks and per-site arrays', flush=True)
        report = first.verify_handles(handles, verification_pairs(tables, sequences))
    report.update(status='PASS', protocol=PACKAGE_PROTOCOL, global_pooling=manifest['global_pooling'],
                  unchanged_site_window_go_sequences=True)
    data.write_json(root/'metadata/PACKAGE_READY.json', report)
    print(f'[VERIFY PASS] {report}', flush=True)
    return report


def package_readme():
    return '''# ContVAR First1022 - pair-conditioned global pooling experiment

WT and VAR use the same frozen phase1_win7_mean ESM backbone and residues
1..min(L,1022). Global pooling is described by metadata/package_manifest.json.
For pair_attention, each mutated site contributes MLP([WT_i; VAR_i; VAR_i-WT_i]);
their mean forms one common query. Shared key projections read WT and VAR
separately. Values are raw residue embeddings; outputs remain 1280-D, without
projection-head normalization. Attention weights may differ between the two sides.
Global features depend on the COMPLETE protein-variant pair, including for WT.

Use prepared_v5_combinatorials/*.tsv and their wt_global_key/var_global_key.
Never reconstruct WT global keys from protein IDs. Mutation-site/window keys,
labels, GO terms, row order, split membership and biological samples are retained.
Global keys alone change. Retained combinatorial variants apply every mutation
within the same prefix; each site is compared before order-invariant aggregation.

embeddings_v5_win7_mean/ is retained for existing decoder compatibility. Here
"mean" names the SOURCE checkpoint's local-window training, NOT global pooling.
_global.h5 is newly extracted; _local.h5 (mutation-site) and _window.h5 (7x1280,
mask/per_site/per_site_mask) are unchanged byte copies of the mean baseline.
Their original H5 attributes describe their source extraction, not the new global
readout. The package manifest and global H5 identify the new global protocol.
Anc2Vec remains 200-D. The projection head trained with DMS is not exported as
the decoder's global feature; it only supplies the training objective.

No GO effect labels were used to train the pooler. DMS supervision ranks
positive WT-variant distances below negative distances; it does not directly
teach GO-specific LOF/GOF direction. The decoder still learns that task.
metadata/pooling_adapter.pt records the learned readout and selected epoch.
An epoch-0 selection means adaptation did not beat the initial mean readout.
Use pair_attention_encoder.py verify --package_out THIS_DIRECTORY for validation.
The original mean package and backbone checkpoint were not overwritten.
'''
