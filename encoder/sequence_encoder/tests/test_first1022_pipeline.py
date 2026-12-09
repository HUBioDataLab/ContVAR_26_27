"""Boundary, filtering and full package checks without downloading ESM weights."""
from pathlib import Path
import json
import shutil
import sys

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import first1022_pipeline as pipeline
import paired_embeddings as pe
from test_paired_embeddings import FakeAlphabet, FakeModel


class Fake1280(FakeModel):
    embed_dim = 1280

    def forward(self, tokens, **kwargs):
        base = super().forward(tokens, **kwargs)['representations'][1]
        return {'representations': {1: base.repeat(1,1,427)[:,:,:1280]}}


def source_fixture(tmp_path):
    source = tmp_path/'source'; (source/pipeline.PREP).mkdir(parents=True)
    seqs = {'LONG': 'A'*1200, 'SHORT': 'AAAA'}
    (source/'uniprot_dict.json').write_text(json.dumps(seqs))
    np.savez(source/'go_terms_embeddings_anc2vec.npz', go_ids=np.array(['GO:1','GO:2']), embeddings=np.ones((2,200)))
    mutations = ['A1V', 'A1022V', 'A5V;A1022V', 'A5V;A1023V', 'A1V']
    for name in pipeline.TABLES:
        rows = []
        for i, mut in enumerate(mutations):
            pid = 'SHORT' if i == 4 else 'LONG'
            rows.append(dict(sample_id=f'{name}:{i}', protein_id=pid, mutations=mut, snp=mut,
                             matched_go_id='GO:2' if i==3 else 'GO:1', label='LOF', label_idx='0',
                             n_mutations=str(len(mut.split(';'))), is_combinatorial=str(';' in mut),
                             seen_in_train='True', wt_global_key='old_crop', var_global_key='old_crop_var'))
        frame = pd.DataFrame(rows)
        frame.to_csv(source/pipeline.PREP/name, sep='\t', index=False)
        for folder in ('multiclass', 'parallel', 'splits_cascade'):
            target = source/pipeline.RAW/folder/name
            target.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(target, sep='\t', index=False)
    for family in ('easy','hard'):
        (source/pipeline.PREP/f'{family}_go_vocab.json').write_text('{"GO:1":0,"GO:2":1}')
    return source


def test_filter_whole_genotypes_preserve_splits_and_prepare_prefix_keys(tmp_path):
    source = source_fixture(tmp_path); target = tmp_path/'inputs'
    before = {str(p):pe.file_sha(p) for p in source.rglob('*') if p.is_file()}
    manifest = pipeline.prepare(source, target)
    assert manifest['unique_genotypes'] == 4
    for name in pipeline.TABLES:
        old = pipeline.read_table(source/pipeline.PREP/name)
        new = pipeline.read_table(target/pipeline.PREP/name)
        assert list(new.sample_id) == list(old.sample_id.iloc[[0,1,2,4]])
        assert 'A5V;A1023V' not in set(new.mutations)
        assert new.wt_global_key.tolist() == ['LONG','LONG','LONG','SHORT']
        for col in ['protein_id','mutations','label','label_idx','matched_go_id','is_combinatorial']:
            assert new[col].tolist() == old[col].iloc[[0,1,2,4]].tolist()
        assert manifest['tables'][name]['excluded_by_label']['LOF'] == 1
    assert before == {str(p):pe.file_sha(p) for p in source.rglob('*') if p.is_file()}
    with pytest.raises(FileExistsError): pipeline.prepare(source, target)


def test_fixed_prefix_inference_edges_multi_site_export_and_tamper_detection(tmp_path):
    source = source_fixture(tmp_path); inputs = tmp_path/'inputs'; work = tmp_path/'work'
    pipeline.prepare(source, inputs)
    seqs = pipeline.api.load_sequences(source/'uniprot_dict.json')
    pairs = pipeline.pairs_from_inputs(inputs, seqs)
    assert next(p for p in pairs if p['mutations']=='A1022V')['ranges'] == [(0,1022)]
    for mode in pipeline.MODES:
        config = {'protocol':pipeline.PROTOCOL, 'mode':mode, 'checkpoint_sha256':mode,
                  'input_manifest_sha256':pe.file_sha(inputs/'metadata/input_manifest.json')}
        prefix = work/f'embeddings_v5_win7_{mode}'/'phase3_seq_phase1'
        pe.extract(pairs, seqs, prefix, config, None, 'fixture', torch.device('cpu'),
                   batch_size=2, k=3, dtype='float16', max_len=1022,
                   model_loader=lambda _: (Fake1280(), FakeAlphabet()))
        for path in pe.paths(prefix).values():
            with h5py.File(path,'a') as h:
                h.attrs.update(representation_protocol=pipeline.PROTOCOL,
                               center_long_sequences=False,max_seq_len=1022)
        pipeline.verify_mode(inputs, source/'uniprot_dict.json', work, mode)
        with h5py.File(pe.paths(prefix)['window'],'r') as h:
            assert h['mask/LONG_1'][:].tolist() == [False,False,False,True,True,True,True]
            assert h['mask/LONG_1022'][:].tolist() == [True,True,True,True,False,False,False]
            assert np.all(h['LONG_1022'][4:] == 0)
            assert h['per_site/LONG_5;1022'].shape == (2,7,1280)
            assert h['per_site_mask/LONG_5;1022'][1].tolist() == [True,True,True,True,False,False,False]
        with h5py.File(pe.paths(prefix)['global'],'r') as h:
            # Position channels average 1..1022, not BOS/EOS or a centered crop.
            assert np.isclose(h['LONG'][2],511.5)
        with pytest.raises(ValueError,match='Resume provenance mismatch'):
            pe.extract(pairs, seqs, prefix,dict(config,mode='wrong'),None,'fixture',torch.device('cpu'),
                       k=3,max_len=1022,resume=True,model_loader=lambda _: (Fake1280(),FakeAlphabet()))
    package = tmp_path/'package'
    pipeline.export(inputs, source/'uniprot_dict.json', work, package)
    assert json.loads((package/'metadata/PACKAGE_READY.json').read_text())['status']=='PASS'
    assert set(json.loads((package/'metadata/PACKAGE_READY.json').read_text())['encoders']) == {'mean'}
    assert not (package/'embeddings_v5_win7_distance').exists()
    pipeline.verify_package(package)
    with h5py.File(package/'embeddings_v5_win7_mean/phase3_seq_phase1_window.h5','a') as h:
        h['LONG_1022'][6] = 1
    with pytest.raises(ValueError,match='missing/changed'):
        pipeline.verify_package(package)
    assert not (package/'metadata/PACKAGE_READY.json').exists()


def test_input_changes_block_planning(tmp_path):
    source = source_fixture(tmp_path); inputs = tmp_path/'inputs'
    pipeline.prepare(source,inputs)
    path = inputs/pipeline.PREP/'easy_train.tsv'
    path.write_text(path.read_text().replace('A1022V','A1023V'))
    with pytest.raises(ValueError,match='Input changed'):
        pipeline.plan(inputs,source/'uniprot_dict.json')


def test_resume_keeps_mean_cache_for_wrapper_only_changes_but_not_forward_or_input_changes(tmp_path):
    prefix = tmp_path/'features'
    old = dict(protocol=pipeline.PROTOCOL, mode='mean', checkpoint_sha256='weights',
               input_manifest_sha256='inputs', max_seq_len=1022, window_k=3,
               source_sha256={'first1022_pipeline.py':'old-wrapper',
                              'paired_embeddings.py':'writer', 'extract_multiscale_embeddings.py':'forward'})
    with h5py.File(f'{prefix}_crop_cache.h5','w') as h:
        h.attrs['config_json'] = json.dumps(old)
    new = dict(old, source_sha256=dict(old['source_sha256'], **{'first1022_pipeline.py':'mean-only-wrapper'}))
    assert pipeline.resume_config(prefix,new) == old
    changed_input = dict(new,input_manifest_sha256='different-inputs')
    assert pipeline.resume_config(prefix,changed_input) == changed_input
    changed_forward = dict(new,source_sha256=dict(new['source_sha256'], **{'extract_multiscale_embeddings.py':'changed'}))
    assert pipeline.resume_config(prefix,changed_forward) == changed_forward
