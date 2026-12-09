"""Strict DMS preparation and frozen ESM residue-cache helpers for pair pooling."""
from __future__ import annotations
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MAX_LEN = 1022


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_dms(triplet, split, reference, proteins, out_dir):
    """Canonicalize declared family keys; never silently assign an unknown family to train."""
    module = load_module('pair_attention_dms_data', HERE/'phase_1_dms_fine_tuning/dms_data.py')
    raw = json.loads(Path(triplet).read_text())
    declared = json.loads(Path(split).read_text())
    if 'family_to_split' not in declared or 'family_to_protein_id' not in declared:
        raise ValueError('Use the current protein-disjoint family-level dms_protein_split.json')
    normalized = defaultdict(list)
    for k, role in declared['family_to_split'].items():
        normalized[module.normalize_name(k)].append((k, role))
    canonical = {'family_to_split': {}, 'family_to_protein_id': {}}
    for family in raw:
        key = module.normalize_name(family) + '_wt_model'
        hits = normalized.get(key, [])
        if len(hits) != 1:
            raise ValueError(f'Missing/ambiguous declared DMS split: {family}')
        old, role = hits[0]
        pid = declared['family_to_protein_id'].get(old)
        if not pid or role not in ('train', 'val', 'test'):
            raise ValueError(f'Unresolved protein/split for {family}')
        canonical['family_to_split'][key] = role
        canonical['family_to_protein_id'][key] = pid
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    canonical_path = out_dir/'canonical_dms_split.json'
    write_json(canonical_path, canonical)
    capture = io.StringIO()
    with redirect_stdout(capture):
        families, skipped = module.build_phase1_families(str(triplet), str(reference), str(canonical_path), proteins_csv=str(proteins))
    if skipped or capture.getvalue().strip():
        raise ValueError(f'DMS loader warnings/skips require review: {skipped}; {capture.getvalue()}')
    records, sequences, role_pids, role_sequences = [], {}, defaultdict(set), defaultdict(set)
    counts = Counter()
    excluded = []
    for family, fam in families.items():
        key = module.normalize_name(family) + '_wt_model'
        role = canonical['family_to_split'][key]
        pid = canonical['family_to_protein_id'][key]
        wt = fam['wt_sequence']
        role_pids[role].add(pid)
        role_sequences[role].add(wt)
        if role == 'test':
            continue  # No test sequences or labels enter the training cache.
        for positive, suffix in ((True, 'positives'), (False, 'negatives')):
            for entry in fam[f'{role}_{suffix}']:
                var, pos = entry['sequence'], int(entry['position0'])
                mutation = entry['mutation']
                if (len(wt) != len(var) or not 0 <= pos < len(wt)
                        or [i for i, (a, b) in enumerate(zip(wt, var)) if a != b] != [pos]
                        or wt[pos] != mutation[0] or var[pos] != mutation[-1]):
                    raise ValueError(f'Invalid DMS sequence/position: {family}/{mutation}')
                if pos >= MAX_LEN:
                    excluded.append(dict(family=family, mutation=mutation, reason='mutation_beyond_prefix'))
                    continue
                w, v = wt[:MAX_LEN], var[:MAX_LEN]
                wk, vk = digest(w), digest(v)
                sequences[wk], sequences[vk] = w, v
                records.append(dict(family=family, protein_id=pid, split=role, label=int(positive),
                                    wt_key=wk, var_key=vk, positions=[pos], mutation=mutation))
                counts[f'{role}_{suffix}'] += 1
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if role_pids[a] & role_pids[b] or role_sequences[a] & role_sequences[b]:
            raise ValueError(f'DMS protein or identical-WT overlap: {a}/{b}')
    labels = {}
    for r in records:
        key = (r['wt_key'], r['var_key'])
        if key in labels and labels[key] != r['label']:
            raise ValueError('Contradictory DMS labels for an identical sequence pair')
        labels[key] = r['label']
    groups = defaultdict(lambda: defaultdict(int))
    for r in records:
        groups[(r['split'], r['family'])][r['label']] += 1
    if not any(s == 'train' and x[0] and x[1] for (s, _), x in groups.items()):
        raise ValueError('No train family has both DMS positive and negative variants')
    if not counts['val_positives'] or not counts['val_negatives']:
        raise ValueError('Validation needs both DMS classes')
    if not any(s == 'val' and x[0] and x[1] for (s, _), x in groups.items()):
        raise ValueError('At least one validation family needs both DMS classes for within-family ranking')
    files = dict(triplet=triplet, split=split, reference=reference, proteins=proteins)
    audit = dict(status='PASS', counts=dict(counts), families=len(families),
                 train_families=sum(s == 'train' and bool(x[0] and x[1]) for (s, _), x in groups.items()),
                 val_families=sorted(f for s, f in groups if s == 'val'),
                 unique_prefixes=len(sequences), max_seq_len=MAX_LEN, excluded=excluded,
                 input_sha256={k: sha(p) for k, p in files.items()},
                 dms_loader_sha256=sha(HERE/'phase_1_dms_fine_tuning/dms_data.py'),
                 warnings=['DMS positives/negatives supervise relative effect, not GO-specific LOF/GOF direction.'])
    if len(audit['val_families']) < 5:
        audit['warnings'].append('Few validation assay families: checkpoint selection may have high variance.')
    write_json(out_dir/'dms_audit.json', audit)
    return records, sequences, audit


def load_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def load_frozen_esm(checkpoint, device, loader=None):
    ckpt = load_checkpoint(checkpoint)
    if 'esm_state_dict' not in ckpt or 'global_head_state_dict' not in ckpt:
        raise ValueError('Expected the trained Phase-1 backbone + global head checkpoint')
    name = ckpt.get('esm_model_name', 'esm2_t33_650M_UR50D')
    if loader is None:
        module = load_module('pair_attention_go_model', HERE/'phase_0_go_pretrained/go_model.py')
        loader = module.load_esm2_model
    model, alphabet = loader(name)
    model.load_state_dict(ckpt['esm_state_dict'], strict=True)
    model.requires_grad_(False)
    model.to(device).eval()
    return model, alphabet, ckpt


def encode_residues(model, alphabet, sequences, device, batch_size=4):
    """No autocast: match existing float32 First1022 backbone inference."""
    if batch_size < 1 or any(not s or len(s) > MAX_LEN for s in sequences):
        raise ValueError('Encode nonempty, already-truncated prefixes only')
    out = []
    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            chunk = sequences[start:start+batch_size]
            _, _, tokens = alphabet.get_batch_converter()([(str(i), s) for i, s in enumerate(chunk)])
            result = model(tokens.to(device), repr_layers=[model.num_layers], return_contacts=False)
            h = result['representations'][model.num_layers]
            for i, seq in enumerate(chunk):
                x = h[i, 1:1+len(seq)].detach().float()
                if x.shape != (len(seq), model.embed_dim) or not torch.isfinite(x).all():
                    raise ValueError('Invalid ESM residue output')
                out.append(x.cpu())
    return out


def choose_device(value):
    if value in ('cpu', 'mps'):
        if value == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('MPS is unavailable')
        return torch.device(value)
    if value in (None, 'auto'):
        return torch.device('cuda:0' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    name = str(value) if str(value).startswith('cuda:') else f'cuda:{value}'
    device = torch.device(name)
    if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
        raise RuntimeError(f'Unavailable GPU: {name}')
    return device
