"""Network-free regression tests for the real paired forward/writer/repair path."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import extract_multiscale_embeddings as api
import paired_embeddings as pe
import repair_paired_embeddings as repair


class FakeAlphabet:
    prepend_bos = append_eos = True
    padding_idx = 0

    def get_batch_converter(self):
        def convert(entries):
            tokens = torch.zeros((len(entries), max(len(s) for _, s in entries)+2), dtype=torch.long)
            for i, (_, seq) in enumerate(entries):
                tokens[i, 0] = 30
                tokens[i, 1:len(seq)+1] = torch.tensor([ord(c)-64 for c in seq])
                tokens[i, len(seq)+1] = 31
            return [e[0] for e in entries], [e[1] for e in entries], tokens
        return convert


class FakeModel(torch.nn.Module):
    num_layers = 1
    embed_dim = 3

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.layers[0].self_attn = torch.nn.Module()
        self.layers[0].self_attn.k_proj = torch.nn.Linear(1, 1, bias=False)
        self.layers[0].self_attn.k_proj.weight.data.fill_(1)
        self.calls = 0

    def forward(self, tokens, **kwargs):
        self.calls += len(tokens)
        vals = tokens.float()
        context = vals.sum(dim=1, keepdim=True).expand_as(vals)
        pos = torch.arange(tokens.shape[1]).float().expand_as(vals)
        return {'representations': {1: torch.stack((vals, context, pos), dim=-1)}}


def infer(tmp_path, pairs, seqs, resume=False, config=None, model=None):
    model = model or FakeModel()
    config = config or {'checkpoint_sha256': 'fixture', 'protocol': pe.PROTOCOL}
    prefix = tmp_path / 'features'
    pe.extract(pairs, seqs, prefix, config, None, 'fixture', torch.device('cpu'),
               batch_size=2, k=1, dtype='float32', max_len=8, resume=resume,
               model_loader=lambda _: (model, FakeAlphabet()))
    return prefix, model


def pairs_fixture():
    seqs = {'LONG': 'AAAACCCCDDDDEEEE', 'SHORT': 'AAAAAA'}
    pairs = [pe.make_pair('LONG', mut, seqs['LONG'], 8, 1)
             for mut in ('A2V', 'E15V', 'C6V;D9V', 'A2V;E15V')]
    pairs += [pe.make_pair('SHORT', mut, seqs['SHORT'], 8, 1)
              for mut in ('A1V', 'A2V;A3V')]
    return seqs, pairs


def test_shared_context_not_protein_only_key(tmp_path):
    seqs, pairs = pairs_fixture()
    prefix, model = infer(tmp_path, pairs, seqs)
    with h5py.File(pe.paths(prefix)['global']) as hg:
        assert 'LONG' not in hg
        assert pairs[0]['wt_global_key'] != pairs[1]['wt_global_key']
        assert not np.array_equal(hg[pairs[0]['wt_global_key']][:], hg[pairs[1]['wt_global_key']][:])
        assert 'SHORT' in hg  # short-protein compatibility
    with h5py.File(pe.paths(prefix)['window']) as hw:
        for pair in pairs:
            a, b = hw[pair['wt_mut_key']], hw[pair['var_mut_key']]
            assert a.attrs['crop_ranges_0based'] == b.attrs['crop_ranges_0based']
            assert np.array_equal(hw['mask/'+pair['wt_mut_key']][:], hw['mask/'+pair['var_mut_key']][:])
    # Shared midpoint for the two nearby sites, not two independent WT crops.
    near = pairs[2]
    assert len(near['ranges']) == 1
    assert len(pairs[3]['ranges']) == 2  # distant multi-site: matched multi-crop
    assert json.loads(Path(f'{prefix}_validation.json').read_text())['pairs'] == 6


def test_short_pair_matches_original_forward(tmp_path):
    seq = 'ACDEAA'
    pair = pe.make_pair('P', 'A1V;A6V', seq, 8, 1)
    prefix, _ = infer(tmp_path, [pair], {'P': seq})
    model, alpha = FakeModel(), FakeAlphabet()
    gs, ss, ws, ms = api.forward_multiscale_batch(model, alpha.get_batch_converter(), alpha,
        [('p', seq, [1, 6])], torch.device('cpu'), 8, 1, center_long=True)
    with h5py.File(pe.paths(prefix)['global']) as hg, h5py.File(pe.paths(prefix)['local']) as hl, h5py.File(pe.paths(prefix)['window']) as hw:
        np.testing.assert_array_equal(hg['P'][:], gs[0])
        np.testing.assert_array_equal(hl['P_1;6'][:], ss[0].mean(0))
        np.testing.assert_array_equal(hw['per_site/P_1;6'][:], ws[0])
        assert not hw['per_site_mask/P_1;6'][0, 0]
        assert not hw['per_site_mask/P_1;6'][1, -1]


def test_resume_does_not_repeat_crop_forwards_or_allow_mixing(tmp_path):
    seqs, pairs = pairs_fixture()
    prefix, _ = infer(tmp_path, pairs, seqs)
    model = FakeModel()
    infer(tmp_path, pairs, seqs, resume=True, model=model)
    assert model.calls == 0
    with pytest.raises(ValueError, match='provenance mismatch'):
        infer(tmp_path, pairs, seqs, resume=True, config={'checkpoint_sha256': 'DIFFERENT'})
    with pytest.raises(FileExistsError):
        infer(tmp_path, pairs, seqs)
    # Interrupted task/cache is re-run; a complete cache entry is reused.
    with h5py.File(f'{prefix}_crop_cache.h5', 'a') as cache:
        cache[next(iter(cache))].attrs['complete'] = False
    model = FakeModel()
    infer(tmp_path, pairs, seqs, resume=True, model=model)
    assert model.calls == 1


def test_bad_positions_and_explicit_crop_guard():
    assert api.parse_mutation_spec('A0V') is None
    assert api.parse_mutation_spec('A2V;A2C') is None
    with pytest.raises(ValueError, match='WT residue'):
        pe.make_pair('P', 'C2A', 'AAAA')
    with pytest.raises(ValueError, match='outside its explicit crop'):
        api.forward_multiscale_batch(FakeModel(), FakeAlphabet().get_batch_converter(),
            FakeAlphabet(), [('p', 'AAAA', [4])], torch.device('cpu'), 8, 1,
            crop_ranges=[(0, 2)])


def make_legacy(tmp_path):
    seqs, pairs = pairs_fixture()
    original = tmp_path / 'base'
    original.mkdir()
    prefix = original / 'phase3_seq_phase1'
    ckpt = tmp_path / 'original_checkpoint.pt'
    ckpt.write_bytes(b'fixture checkpoint, not loaded')
    for kind, path in pe.paths(prefix).items():
        with h5py.File(path, 'w') as handle:
            handle.attrs.update(esm_model='fixture', backbone_path=str(ckpt.resolve()),
                center_long_sequences=True, last_layer_k_proj_norm=1.)
            if kind == 'window':
                handle.attrs.update(window_radius_k=1, window_len=3, center_index=1)
            for pair in pairs:
                pid, var = pair['protein_id'], pair['variant_key']
                wt_m = pid + '_' + ';'.join(map(str, pair['positions']))
                for key in ([pid, var] if kind == 'global' else [wt_m, var]):
                    if key not in handle:
                        handle.create_dataset(key, data=np.ones((3, 3) if kind == 'window' else (3,), dtype='float32'))
                        if kind == 'window':
                            handle.require_group('mask').create_dataset(key, data=[True]*3)
                        if kind != 'global' and pair['n_mutations'] > 1:
                            shape = (pair['n_mutations'], 3, 3) if kind == 'window' else (pair['n_mutations'], 3)
                            handle.require_group('per_site').create_dataset(key, data=np.ones(shape, dtype='float32'))
                            if kind == 'window':
                                handle.require_group('per_site_mask').create_dataset(
                                    key, data=np.ones((pair['n_mutations'], 3), dtype=bool))
    prep = tmp_path / 'prepared'
    prep.mkdir()
    for name in repair.TABLES:
        rows = []
        for i, pair in enumerate(pairs):
            pid, var = pair['protein_id'], pair['variant_key']
            wt_m = pid + '_' + ';'.join(map(str, pair['positions']))
            rows.append(dict(sample_id=f'{name}:{i}', protein_id=pid, mutations=pair['mutations'],
                             snp=pair['mutations'].split(';')[0], label='LOF', label_idx='0',
                             wt_global_key=pid, var_global_key=var, wt_mut_key=wt_m, var_mut_key=var,
                             wt_local_key=wt_m))
        pd.DataFrame(rows).to_csv(prep/name, sep='\t', index=False)
    seq_path = tmp_path / 'sequences.json'
    seq_path.write_text(json.dumps(seqs))
    return SimpleNamespace(prepared_dir=str(prep), sequences_json=str(seq_path), source_prefix=str(prefix),
                           out_dir=str(tmp_path/'repair'), max_seq_len=8, backbone=str(ckpt))


def test_incremental_repair_merge_preserves_inputs_labels_and_counts(tmp_path):
    args = make_legacy(tmp_path)
    hashes = {kind: pe.file_sha(path) for kind, path in pe.paths(args.source_prefix).items()}
    seqs, signature, tables, selected, config, summary = repair.prepare(args)
    assert summary['repair_proteins'] == 1
    assert len(selected) == 4
    out = Path(args.out_dir)
    repair.save_plan(out, tables, selected, config, summary)
    proof = repair.legacy_checkpoint_check(signature, args.backbone, 'fixture', 1.)
    patch_config = dict(config, checkpoint_sha256=proof['checkpoint_sha256'])
    pe.extract(selected, seqs, out/'patch'/'phase3_seq_phase1', patch_config,
               args.backbone, 'fixture', torch.device('cpu'), k=1, max_len=8,
               dtype='float32', model_loader=lambda _: (FakeModel(), FakeAlphabet()))
    pe.json_write(out/'patch_ready.json', dict(plan_sha256=pe.digest(config),
        patch_fingerprint=pe.digest(patch_config), checkpoint_sha256=proof['checkpoint_sha256']))
    repair.merge(args, tables, selected, config, summary)
    assert {kind: pe.file_sha(path) for kind, path in pe.paths(args.source_prefix).items()} == hashes
    for name in repair.TABLES:
        old = pd.read_csv(Path(args.prepared_dir)/name, sep='\t')
        new = pd.read_csv(out/'merged'/'prepared'/name, sep='\t')
        assert len(old) == len(new)
        assert old[['sample_id', 'label', 'label_idx', 'mutations']].equals(new[['sample_id', 'label', 'label_idx', 'mutations']])
        assert new.loc[new.protein_id == 'SHORT', 'wt_global_key'].eq('SHORT').all()
        assert new.wt_window_key.notna().all()
    with h5py.File(out/'merged'/'embeddings'/'phase3_seq_phase1_global.h5') as handle:
        np.testing.assert_array_equal(handle['SHORT'][:], [1, 1, 1])
        assert selected[0]['wt_global_key'] in handle
    assert json.loads((out/'merged'/'validation.json').read_text())['status'] == 'PASS'
    with pytest.raises(FileExistsError):
        repair.merge(args, tables, selected, config, summary)


def test_legacy_wrong_checkpoint_is_rejected(tmp_path):
    args = make_legacy(tmp_path)
    signature = repair.source_signature(args.source_prefix)
    with pytest.raises(ValueError, match='norm differs'):
        repair.legacy_checkpoint_check(signature, args.backbone, 'fixture', 2.)
    other = tmp_path/'other.pt'
    other.write_bytes(b'wrong checkpoint')
    with pytest.raises(ValueError, match='ORIGINAL checkpoint path'):
        repair.legacy_checkpoint_check(signature, other, 'fixture')


def test_full_extraction_prepared_binding_uses_explicit_keys(tmp_path):
    args = make_legacy(tmp_path)
    seqs = api.load_sequences(args.sequences_json)
    _, pairs = pairs_fixture()
    destination = tmp_path/'new_prepared'
    pe.rebind_prepared(args.prepared_dir, destination, pairs)
    for name in repair.TABLES:
        old = pd.read_csv(Path(args.prepared_dir)/name, sep='\t')
        new = pd.read_csv(destination/name, sep='\t')
        assert old[['sample_id', 'label', 'mutations']].equals(new[['sample_id', 'label', 'mutations']])
        assert new.loc[0, 'wt_global_key'] == pairs[0]['wt_global_key']
        assert new.wt_window_key.notna().all()
    with pytest.raises(ValueError, match='no new paired lookup'):
        pe.rebind_prepared(args.prepared_dir, tmp_path/'must_not_publish', pairs[:1])
    assert not (tmp_path/'must_not_publish').exists()
