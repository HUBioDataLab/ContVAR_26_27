"""Network-free tests of attention semantics, optimization, and the real export path."""
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import sys

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import pair_attention_data as data
import pair_attention_training as training
import pair_attention_export as export
from pair_attention_pooling import PairAttentionPooler, ProjectionHead, pack_pairs, read_pairs, pair_margin_loss
import paired_embeddings as pe
import first1022_pipeline as first
from test_paired_embeddings import FakeAlphabet, FakeModel


class Fake8(FakeModel):
    embed_dim = 8

    def forward(self, tokens, **kwargs):
        x = super().forward(tokens, **kwargs)['representations'][1]
        return {'representations': {1: x.repeat(1, 1, 3)[..., :8]}}


def fake_loader(_):
    return Fake8(), FakeAlphabet()


def test_initial_mean_masking_pair_conditioning_and_site_permutation():
    torch.manual_seed(12)
    pool = PairAttentionPooler(8, 4, 12)
    w = torch.randn(2, 6, 8)
    v = w + torch.randn_like(w)*0.3
    mask = torch.tensor([[True]*6, [True]*4+[False]*2])
    w[1, 4:] = float('nan')
    v[1, 4:] = float('nan')
    positions = torch.tensor([[0, 5], [2, -20]])
    sites = torch.tensor([[True, True], [True, False]])
    gw, gv, aw, av = pool(w, v, mask, positions, sites, return_weights=True)
    assert torch.allclose(gw[0], w[0].mean(0))
    assert torch.allclose(gw[1], w[1, :4].mean(0))
    assert torch.allclose(gv[1], v[1, :4].mean(0))
    assert torch.allclose(aw.sum(1), torch.ones(2))
    assert torch.equal(aw[~mask], torch.zeros(2))
    with torch.no_grad():
        pool.key_projection.weight.normal_(std=.5)
    a = pool(w, v, mask, positions, sites)
    b = pool(w, v, mask, positions.flip(1), sites.flip(1))
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(a, b))
    altered = v.clone()
    altered[0, 0] += torch.arange(8)*2
    c = pool(w, altered, mask, positions, sites)
    assert not torch.allclose(a[0][0], c[0][0])  # WT readout depends on its VAR partner.
    identical = pool(w, w, mask, positions, sites)
    assert torch.equal(*identical)
    with pytest.raises(ValueError, match='outside encoded prefix'):
        pool(w, v, mask, torch.tensor([[0, 6], [2, 0]]), sites)
    with pytest.raises(ValueError, match='Repeated mutation'):
        pool(w, v, mask, torch.tensor([[0, 0], [2, 0]]), sites)
    with pytest.raises(ValueError, match='padded residue'):
        pool(w, v, mask, torch.tensor([[0, 5], [5, 0]]), sites)


def test_pooler_query_and_keys_receive_gradients_and_projection_reload():
    torch.manual_seed(5)
    pool = PairAttentionPooler(8, 4, 12)
    head = ProjectionHead([8, 6, 4])
    clone = ProjectionHead.from_state_dict(head.state_dict())
    assert torch.equal(head(torch.ones(1, 8)), clone(torch.ones(1, 8)))
    optimizer = torch.optim.AdamW(pool.parameters(), lr=.01)
    w, v = torch.randn(2, 5, 8), torch.randn(2, 5, 8)
    mask, pos, sm = torch.ones(2, 5, dtype=torch.bool), torch.tensor([[1], [2]]), torch.ones(2, 1, dtype=torch.bool)
    for _ in range(2):
        optimizer.zero_grad()
        gw, gv = pool(w, v, mask, pos, sm)
        loss = (gw*torch.arange(8)).sum() + (gv.square()).sum()
        loss.backward()
        optimizer.step()
    assert pool.key_projection.weight.grad.abs().sum() > 0
    assert pool.site_comparison[1].weight.grad.abs().sum() > 0
    loss, dp, dn = pair_margin_loss(head, (gw, gv), (gw*0.8, gv*1.1))
    assert torch.allclose(loss, torch.relu(dp-dn+.3).mean())


def dms_fixture(tmp_path):
    folder = tmp_path/'dms'
    folder.mkdir()
    specs = [('train_assay_P00001', 'P00001', 'train', 'AAAAAA', 'A'),
             ('val_assay_P00002', 'P00002', 'val', 'CCCCCCC', 'C'),
             ('test_assay_P00003', 'P00003', 'test', 'DDDDDD', 'D')]
    raw, split, reference = {}, {'family_to_split': {}, 'family_to_protein_id': {}}, []
    for family, pid, role, wt, aa in specs:
        raw[family] = {'positives':[{'mutation':aa+'1V'}, {'mutation':aa+'3V'}],
                       'negatives':[{'mutation':aa+'2W'}, {'mutation':aa+'4W'}]}
        key = family.lower()+'_wt_model'
        split['family_to_split'][key] = role
        split['family_to_protein_id'][key] = pid
        reference.append(dict(DMS_id=family, DMS_filename=family+'.csv', target_seq=wt))
    (folder/'triplet.json').write_text(json.dumps(raw))
    (folder/'split.json').write_text(json.dumps(split))
    with (folder/'reference.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=['DMS_id','DMS_filename','target_seq'])
        w.writeheader(); w.writerows(reference)
    (folder/'proteins.csv').write_text('File_Name,Sequence\n')
    return dict(triplet_json=folder/'triplet.json', split_json=folder/'split.json',
                reference_csv=folder/'reference.csv', proteins_csv=folder/'proteins.csv')


def checkpoint_fixture(tmp_path):
    ckpt = tmp_path/'base.pt'
    torch.manual_seed(7)
    torch.save(dict(esm_state_dict=Fake8().state_dict(), esm_model_name='fixture', esm_dim=8,
        window_k=3, window_pool='mean', global_head_state_dict=ProjectionHead([8,6,4,4]).state_dict(),
        local_head_state_dict=ProjectionHead([8,4,4]).state_dict(),
        window_head_state_dict=ProjectionHead([8,4,4]).state_dict()), ckpt)
    return ckpt


def test_strict_dms_unknown_split_and_exact_prefix_tokenization(tmp_path):
    paths = dms_fixture(tmp_path)
    records, seqs, audit = data.load_dms(*paths.values(), tmp_path/'audit')
    assert audit['counts'] == dict(train_positives=2, train_negatives=2, val_positives=2, val_negatives=2)
    assert all(r['split'] != 'test' for r in records)
    assert data.digest('DDDDDD') not in seqs
    split = json.loads(paths['split_json'].read_text())
    split['family_to_split'].pop('train_assay_p00001_wt_model')
    paths['split_json'].write_text(json.dumps(split))
    with pytest.raises(ValueError, match='Missing/ambiguous'):
        data.load_dms(*paths.values(), tmp_path/'bad_audit')
    model, alpha = fake_loader('fixture')
    model.requires_grad_(False).eval()
    x, y = data.encode_residues(model, alpha, ['AAAA', 'AC'], torch.device('cpu'), batch_size=2)
    assert x.shape == (4, 8) and y.shape == (2, 8)
    assert x[:, 0].tolist() == [1., 1., 1., 1.]  # Neither BOS=30 nor EOS=31.
    with pytest.raises(ValueError):
        data.encode_residues(model, alpha, ['A'*1023], torch.device('cpu'))


def cache_and_train(tmp_path, mode='pair_attention'):
    paths = dms_fixture(tmp_path)
    base = checkpoint_fixture(tmp_path)
    before = data.sha(base)
    cache = tmp_path/'cache'
    args = SimpleNamespace(**paths, backbone=base, cache_dir=cache, batch_size=2, cuda='cpu', resume=False)
    training.cache_dms(args, model_loader=fake_loader)
    args.resume = True
    training.cache_dms(args, model_loader=lambda _:pytest.fail('Completed cache must not reload ESM'))
    cfg = SimpleNamespace(cache_dir=cache, out_dir=tmp_path/f'train_{mode}', global_pooling=mode,
        query_dim=4, hidden_dim=12, lr_pooler=.01, lr_head=.01, weight_decay=.01,
        margin=.3, epochs=3, patience=5, batch_size=2, seed=42, cuda='cpu', resume=False,
        no_wandb=True, wandb_project='unused', run_name=None)
    training.train(cfg)
    assert data.sha(base) == before
    return base, cache, cfg


@pytest.mark.parametrize('mode', ['pair_attention', 'mean'])
def test_real_cache_training_checkpoint_and_resume(tmp_path, mode):
    base, cache, args = cache_and_train(tmp_path, mode)
    state = data.load_checkpoint(Path(args.out_dir)/'last.pt')
    assert state['optimization_steps'] == 3
    assert state['frozen_backbone'] and 'esm_state_dict' not in state
    assert state['config']['local_and_window_heads_updated'] is False
    if mode == 'pair_attention':
        assert state['global_pooler_state_dict']['key_projection.weight'].abs().sum() > 0
    args.resume, args.epochs = True, 4
    training.train(args)
    assert data.load_checkpoint(Path(args.out_dir)/'last.pt')['optimization_steps'] == 4
    args.margin = .4
    with pytest.raises(ValueError, match='resume provenance'):
        training.train(args)
    with (cache/'dataset.json').open('a') as f:f.write(' ')
    with pytest.raises(ValueError, match='cache changed'):
        training.verify_cache(cache)


def test_wandb_payload_records_actual_pooling_and_raw_readout_metric(tmp_path, monkeypatch):
    _, cache, args = cache_and_train(tmp_path)
    events, configs = [], []
    run = SimpleNamespace(summary={}, log=lambda event:events.append(event), finish=lambda:None)
    def init(**kwargs):
        configs.append(kwargs)
        return run
    monkeypatch.setitem(sys.modules, 'wandb', SimpleNamespace(init=init))
    args.out_dir = tmp_path/'with_wandb'
    args.no_wandb = False
    args.epochs = 1
    training.train(args)
    assert configs[0]['config']['global_pooling']=='pair_attention'
    assert configs[0]['config']['frozen_backbone'] is True
    assert 'PairAttention_Global/Validation/raw_readout_auroc' in events[0]
    assert 'PairAttention_Global/selected_epoch' in run.summary


def test_fixed_epoch_training_keeps_last_even_if_dms_validation_worsens(tmp_path, monkeypatch):
    _, _, args = cache_and_train(tmp_path)
    initial = json.loads((Path(args.out_dir)/'initial_validation.json').read_text())
    calls = []
    def flat_validation(*_args):
        calls.append(1)
        return {**initial, 'auroc_g': 0.9 if len(calls) == 1 else 0.1}
    monkeypatch.setattr(training, 'evaluate', flat_validation)
    args.out_dir = tmp_path/'fixed_epochs'
    args.epochs, args.patience = 7, 0
    summary = training.train(args)
    assert summary['selected_epoch'] == 0  # DMS-best remains a diagnostic candidate.
    assert summary['final_epoch'] == 7
    last = data.load_checkpoint(Path(args.out_dir)/'last.pt')
    assert last['epoch'] == 7 and last['optimization_steps'] == 7
    assert last['global_pooler_state_dict']['key_projection.weight'].abs().sum() > 0


def base_package_fixture(tmp_path, checkpoint):
    root = tmp_path/'mean_package'
    (root/first.PREP).mkdir(parents=True)
    sequences = {'P00001':'A'*1200}
    (root/'uniprot_dict.json').write_text(json.dumps(sequences))
    np.savez(root/'go_terms_embeddings_anc2vec.npz', go_ids=np.array(['GO:1']), embeddings=np.ones((1,200),np.float32))
    muts = ['A1V','A1W','A2V;A1022V','A1022V']
    pairs = [pe.make_pair('P00001', m, sequences['P00001'], 1022, 3, False, False) for m in muts]
    for name in first.TABLES:
        fam, sp = name[:-4].split('_')
        rows = [dict(sample_id=f'{fam}:{sp}:{i}', family=fam, split=sp, protein_id='P00001', mutations=m,
                     snp=m.split(';')[0], n_mutations=len(m.split(';')), label='LOF', label_idx=0,
                     matched_go_id='GO:1', is_combinatorial=';' in m, **{k:p[k] for k in pe.KEY_COLUMNS})
                for i, (m, p) in enumerate(zip(muts, pairs))]
        frame = pd.DataFrame(rows)
        frame.to_csv(root/first.PREP/name, sep='\t', index=False)
        for folder in ('multiclass','parallel','splits_cascade'):
            d=root/first.RAW/folder;d.mkdir(parents=True,exist_ok=True)
            frame.to_csv(d/name, sep='\t', index=False)
    for fam in ('easy','hard'):(root/first.PREP/f'{fam}_go_vocab.json').write_text('{"GO:1":0}')
    prefix = root/export.FOLDER/'phase3_seq_phase1'
    pe.extract(pairs, sequences, prefix, dict(checkpoint_sha256=data.sha(checkpoint)), None, 'fixture',
        torch.device('cpu'), batch_size=2, k=3, max_len=1022, model_loader=fake_loader)
    for path in pe.paths(prefix).values():
        with h5py.File(path, 'a') as h:h.attrs.update(representation_protocol=first.PROTOCOL,
            max_seq_len=1022, center_long_sequences=False, complete=True)
    (root/'metadata').mkdir()
    data.write_json(root/'metadata/input_manifest.json', {'protocol':first.PROTOCOL})
    data.write_json(root/'metadata/PACKAGE_READY.json', {'status':'PASS','protocol':first.PROTOCOL})
    files = {str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=data.sha(p)) for p in root.rglob('*') if p.is_file()}
    data.write_json(root/'metadata/package_manifest.json', {'protocol':first.PROTOCOL,'files':files})
    return root


def test_complete_export_pair_keys_boundaries_multisite_unchanged_inputs_and_resume(tmp_path):
    base, cache, train_args = cache_and_train(tmp_path)
    package = base_package_fixture(tmp_path, base)
    before = {str(p):data.sha(p) for p in package.rglob('*') if p.is_file()}
    args = SimpleNamespace(base_package=package, backbone=base, adapter=Path(train_args.out_dir)/'last.pt',
                           work_dir=tmp_path/'inference', batch_size=2, cuda='cpu', resume=False)
    report = export.extract(args, model_loader=fake_loader)
    assert report['pairs'] == 4
    tables, sequences, _, _ = export.read_source(package, data.sha(base))
    pairs, mapping = export.build_pairs(tables, sequences)
    assert mapping[('P00001','A1V')]['wt_global_key'] != mapping[('P00001','A1W')]['wt_global_key']
    assert len({p['wt_global_key'] for p in pairs}) == 4
    args.resume = True
    export.extract(args, model_loader=lambda _:pytest.fail('Completed extraction must not reload ESM'))
    args.package_out = tmp_path/'attention_package'
    export.export_package(args)
    ready = export.verify_package(args.package_out)
    assert ready['status']=='PASS' and ready['embedding_dim']==8
    for name in first.TABLES:
        old = first.read_table(package/first.PREP/name)
        new = first.read_table(args.package_out/first.PREP/name)
        cols = [c for c in old if c not in ('wt_global_key','var_global_key')]
        pd.testing.assert_frame_equal(old[cols], new[cols])
    for scale in ('local','window'):
        rel = Path(export.FOLDER)/f'phase3_seq_phase1_{scale}.h5'
        assert data.sha(package/rel)==data.sha(args.package_out/rel)
    assert before == {str(p):data.sha(p) for p in package.rglob('*') if p.is_file()}
    with h5py.File(args.package_out/export.FOLDER/export.FILES['window'], 'r') as h:
        assert h['mask/P00001_1022'][:].tolist()==[True,True,True,True,False,False,False]
        assert h['per_site/P00001_2;1022'].shape==(2,7,8)
    with pytest.raises(FileExistsError):export.export_package(args)
    (args.package_out/'go_terms_embeddings_anc2vec.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum mismatch'):export.verify_package(args.package_out)
    # Neither old mean keys nor out-of-prefix sites may be silently reused.
    frame=tables[first.TABLES[0]].copy()
    frame.loc[0,'mutations']='A1V;A1023W';frame.loc[0,'n_mutations']='2'
    with pytest.raises(ValueError,match='out-of-prefix'):export.build_pairs({'x':frame},sequences)
