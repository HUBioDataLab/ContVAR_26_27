from pathlib import Path
import json
import shutil
import sys

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import package_corrected_drive as pack
import paired_embeddings as pe
from test_paired_embeddings import FakeAlphabet, FakeModel, make_legacy, pairs_fixture


def test_trim_preserves_crop_metadata_and_all_window_layouts(tmp_path):
    source,dest=tmp_path/'source.h5',tmp_path/'trimmed.h5'
    with h5py.File(source,'w') as handle:
        handle.attrs.update(window_radius_k=16,window_len=33,center_index=16,complete=True)
        for key,arr in [('P',np.arange(99).reshape(33,3)),('mask/P',np.ones(33,dtype=bool)),
                        ('per_site/P',np.arange(198).reshape(2,33,3)),('per_site_mask/P',np.ones((2,33),dtype=bool))]:
            parent,_,leaf=key.rpartition('/')
            group=handle.require_group(parent) if parent else handle
            ds=group.create_dataset(leaf,data=arr)
            ds.attrs['crop_ranges_0based']='[[100, 1122]]'
    original=pe.file_sha(source)
    pack.trim_window(source,dest,3)
    assert pe.file_sha(source)==original
    with h5py.File(source,'r') as a,h5py.File(dest,'r') as b:
        np.testing.assert_array_equal(b['P'][:],a['P'][13:20])
        np.testing.assert_array_equal(b['per_site/P'][:],a['per_site/P'][:,13:20,:])
        assert b['mask/P'].shape==(7,) and b['per_site_mask/P'].shape==(2,7)
        for key in ('P','mask/P','per_site/P','per_site_mask/P'):
            assert b[key].attrs['crop_ranges_0based']=='[[100, 1122]]'
        assert b.attrs['center_index']==3 and b.attrs['complete']
    with pytest.raises(FileExistsError):pack.trim_window(source,dest,3)


def test_export_and_local_verification_publish_only_valid_copies(tmp_path):
    inputs=tmp_path/'inputs';inputs.mkdir()
    args=make_legacy(inputs)
    seqs,pairs=pairs_fixture()
    sources=[]
    for mode in ('mean','distance'):
        repair=tmp_path/mode;merged=repair/'merged';(merged/'embeddings').mkdir(parents=True)
        prefix=merged/'embeddings'/'phase3_seq_phase1'
        pe.extract(pairs,seqs,prefix,{'checkpoint_sha256':mode},None,'fixture',torch.device('cpu'),
                   k=1,dtype='float32',max_len=8,model_loader=lambda _:(FakeModel(),FakeAlphabet()))
        for path in pe.paths(prefix).values():
            with h5py.File(path,'a') as h:h.attrs['patch_checkpoint_sha256']=mode
        pe.rebind_prepared(args.prepared_dir,merged/'prepared',pairs)
        pe.json_write(merged/'validation.json',{'status':'PASS'})
        pe.json_write(merged/'provenance.json',{'config':{'sequences_sha256':pe.file_sha(args.sequences_json)},
                                              'patch':{'checkpoint_sha256':mode}})
        pe.pair_frame(pairs).to_csv(repair/'repair_pairs.tsv',sep='\t',index=False)
        sources.append(merged)
    originals={str(p):pe.file_sha(p) for source in sources for p in source.rglob('*.h5')}
    exported=tmp_path/'exported'
    pack.build_export(*sources,exported,k=0)
    assert originals=={name:pe.file_sha(name) for name in originals}
    with h5py.File(exported/'embeddings_v5_win7_mean/phase3_seq_phase1_window.h5') as h:
        assert h.attrs['window_radius_k']==0
        assert h[pairs[0]['wt_mut_key']].shape==(1,3)
    # Mimic the separate local copy of unchanged shared assets.
    shutil.copyfile(args.sequences_json,exported/'uniprot_dict.json')
    np.savez(exported/'go_terms_embeddings_anc2vec.npz',embeddings=np.ones((1,200)))
    raw=exported/'splits_v5_combinatorials_merged';raw.mkdir();(raw/'placeholder.tsv').write_text('raw\n')
    names=['uniprot_dict.json','go_terms_embeddings_anc2vec.npz','splits_v5_combinatorials_merged/placeholder.tsv']
    pe.json_write(exported/'shared_assets_manifest.json',{'files':{name:{'bytes':(exported/name).stat().st_size,
        'sha256':pe.file_sha(exported/name)} for name in names}})
    (exported/'DOWNLOAD_PENDING.txt').write_text('Pending')
    pack.verify_package(exported)
    assert json.loads((exported/'PACKAGE_READY.json').read_text())['status']=='PASS'
    assert not (exported/'DOWNLOAD_PENDING.txt').exists()
    (raw/'placeholder.tsv').write_text('CHANGED')
    with pytest.raises(ValueError,match='missing/changed'):
        pack.verify_package(exported)
    assert not (exported/'PACKAGE_READY.json').exists()


def test_unfinished_merge_is_not_exported(tmp_path):
    for name in ('mean','distance'):
        folder=tmp_path/name;folder.mkdir()
        pe.json_write(folder/'validation.json',{'status':'FAIL'})
    with pytest.raises(ValueError,match='has not passed'):
        pack.build_export(tmp_path/'mean',tmp_path/'distance',tmp_path/'out')
    assert not (tmp_path/'out').exists()
