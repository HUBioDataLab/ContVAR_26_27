#!/usr/bin/env python3
"""
Read a small paired batch (Global + Mutation-Site + Optional Local Window + Optional Combinatorial per_site)
without loading the full H5 files into RAM.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

DECODER_DIR = Path(__file__).resolve().parent
REPO_ROOT = DECODER_DIR.parent
DATA_DIR = REPO_ROOT / 'data'
sys.path.insert(0, str(DECODER_DIR))


def load_batch(family='hard', split='train', n=4, window_k: int | None = None, dataset_version: str = 'auto',
               prepared_dir=None, embedding_dir=None, go_embeddings=None):
    import h5py
    import numpy as np
    import pandas as pd
    import common_io as io

    if family not in ('easy', 'hard') or split not in ('train', 'val', 'test') or n < 1:
        raise ValueError('Invalid family, split or batch size')

    embedding_dir = Path(embedding_dir) if embedding_dir else DATA_DIR / 'embeddings'
    if prepared_dir:
        prep_dir = Path(prepared_dir)
    elif dataset_version == 'v5' or (dataset_version == 'auto' and (DATA_DIR / 'prepared_v5_combinatorials').exists()):
        prep_dir = DATA_DIR / 'prepared_v5_combinatorials'
    elif (DATA_DIR / 'prepared_full_all_proteins').exists():
        prep_dir = DATA_DIR / 'prepared_full_all_proteins'
    else:
        prep_dir = DATA_DIR / 'prepared'

    frame = pd.read_csv(prep_dir / f'{family}_{split}.tsv', sep='\t').head(n)
    if frame.empty:
        raise ValueError('No prepared rows found.')

    arrays = {}
    per_site_info = []
    for kind, filename, mappings in (
        ('global', 'phase3_seq_phase1_global.h5', {'WT_global': 'wt_global_key', 'VAR_global': 'var_global_key'}),
        ('mutation-site', 'phase3_seq_phase1_local.h5', {'WT_mut': 'wt_mut_key', 'VAR_mut': 'var_mut_key'}),
    ):
        with h5py.File(embedding_dir / filename, 'r') as handle:
            for name, column in mappings.items():
                arrays[name] = np.stack([handle[key][:] for key in frame[column]]).astype(np.float32)
                if arrays[name].shape != (len(frame), 1280) or not np.isfinite(arrays[name]).all():
                    raise ValueError(f'Invalid {kind} batch: {name}')
            if kind == 'mutation-site' and 'per_site' in handle:
                ps_grp = handle['per_site']
                for wt_k, var_k in zip(frame['wt_mut_key'], frame['var_mut_key']):
                    if var_k in ps_grp:
                        per_site_info.append({
                            'var_key': var_k,
                            'WT_mut_per_site': ps_grp[wt_k][:].astype(np.float32) if wt_k in ps_grp else None,
                            'VAR_mut_per_site': ps_grp[var_k][:].astype(np.float32),
                        })

    window_path = embedding_dir / 'phase3_seq_phase1_window.h5'
    if window_path.exists():
        with h5py.File(window_path, 'r') as handle:
            saved_k = int(handle.attrs.get('window_radius_k', 16))
            center = int(handle.attrs.get('center_index', saved_k))
            use_k = saved_k if window_k is None else min(window_k, saved_k)
            sl = slice(center - use_k, center + use_k + 1)
            for name, column in (('WT_window', 'wt_mut_key'), ('VAR_window', 'var_mut_key')):
                arrays[name] = np.stack([handle[key][sl] for key in frame[column]]).astype(np.float32)
            arrays['WINDOW_mask'] = np.stack([handle['mask'][key][sl] for key in frame['wt_mut_key']]).astype(bool)
            arrays['DELTA_window'] = arrays['VAR_window'] - arrays['WT_window']

    go_path = Path(go_embeddings) if go_embeddings else DATA_DIR / 'embeddings/go_terms_embeddings_anc2vec.npz'
    arrays['GO'] = io.load_go(go_path, frame['matched_go_id'].tolist())
    arrays['DELTA_mut'] = arrays['VAR_mut'] - arrays['WT_mut']
    arrays['DELTA_global'] = arrays['VAR_global'] - arrays['WT_global']
    arrays['labels'] = frame['label_idx'].to_numpy(dtype=np.int64)
    if per_site_info:
        arrays['combinatorial_per_site'] = per_site_info
    return frame, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=('easy', 'hard'), default='hard')
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='train')
    parser.add_argument('--n', type=int, default=4)
    parser.add_argument('--window_k', type=int, default=None, help='Optional sub-window radius k <= saved_k')
    parser.add_argument('--dataset_version', choices=('auto', 'v4', 'v5'), default='auto')
    parser.add_argument('--prepared_dir', type=Path, help='For repair: merged/prepared')
    parser.add_argument('--embedding_dir', type=Path, help='For repair: merged/embeddings')
    parser.add_argument('--go_embeddings', type=Path, help='Existing unchanged Anc2Vec NPZ')
    args = parser.parse_args()
    frame, arrays = load_batch(
        args.family, args.split, args.n, window_k=args.window_k, dataset_version=args.dataset_version,
        prepared_dir=args.prepared_dir, embedding_dir=args.embedding_dir, go_embeddings=args.go_embeddings
    )
    cols = [c for c in ('sample_id', 'protein_id', 'mutations', 'snp', 'n_mutations', 'matched_go_id', 'label', 'label_idx') if c in frame.columns]
    print(frame[cols].to_string(index=False))
    for name, array in arrays.items():
        if name == 'combinatorial_per_site':
            print(f'combinatorial_per_site: {len(array)} multi-mutation record(s) with unpooled [m, 1280] arrays')
        else:
            print(f'{name}: shape={array.shape}, dtype={array.dtype}')
    print('Labels: 0=LOF, 1=GOF, 2=NEUTRAL. No training was started.')


if __name__ == '__main__':
    main()
