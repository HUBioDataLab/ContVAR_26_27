"""Frozen-base gradients, merged checkpoint compatibility, and matched stage exports."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import lora_esm as lora
import encoder_stage_comparison as stages
import first1022_pipeline as fp
import paired_embeddings as pe
from test_paired_embeddings import FakeAlphabet
from test_first1022_pipeline import Fake1280, source_fixture


class TinyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn=nn.Module()
        for key in ('q_proj','k_proj','v_proj','out_proj'):
            setattr(self.self_attn,key,nn.Linear(5,5))
    def forward(self,x):
        a=self.self_attn
        return x+.03*torch.tanh(a.out_proj(a.q_proj(x)+a.k_proj(x)+a.v_proj(x)))


class TinyESM(nn.Module):
    num_layers=33
    embed_dim=5
    def __init__(self):
        super().__init__()
        self.embed_tokens=nn.Embedding(32,5)
        self.layers=nn.ModuleList([TinyLayer() for _ in range(33)])
        self.emb_layer_norm_after=nn.LayerNorm(5)
    def forward(self,tokens,**_):
        x=self.embed_tokens(tokens)
        x=x+x.mean(1,keepdim=True)
        for layer in self.layers: x=layer(x)
        return {'representations':{33:self.emb_layer_norm_after(x)}}


def trainer(monkeypatch):
    # Only the optional progress renderer is stubbed; trainer/loss/checkpoint code is real.
    if importlib.util.find_spec("tqdm") is None:
        monkeypatch.setitem(sys.modules,"tqdm",SimpleNamespace(tqdm=lambda x,**_:x))
    spec=importlib.util.spec_from_file_location('lora_actual_trainer',ROOT/'phase_1_dms_fine_tuning/phase1_dms_backbone_finetune.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def test_lora_is_initially_identical_and_only_qv_adapters_receive_updates(tmp_path,monkeypatch):
    torch.manual_seed(4)
    base=TinyESM();model=deepcopy(base);t=trainer(monkeypatch)
    config=lora.inject_lora(model,8,rank=2,dropout=0)
    tokens=FakeAlphabet().get_batch_converter()([('w','AAAAA'),('p','VAAAA'),('n','AAACA')])[2]
    torch.testing.assert_close(base(tokens)['representations'][33],model(tokens)['representations'][33])
    trainable={n for n,p in model.named_parameters() if p.requires_grad}
    assert len(trainable)==32
    assert all(n.endswith(('.lora_A','.lora_B')) and int(n.split('.')[1])>=25 for n in trainable)
    assert config['trainable_backbone_parameters']==8*2*(5+5)*2
    frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
    heads=[t.ProjectionHead(5,4,deep=(i==0)) for i in range(3)]
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad]+
                         [p for h in heads for p in h.parameters()],lr=.02)
    for step in range(2):
        pooled,r=t.encode_sequences(model,FakeAlphabet(),['AAAAA','VAAAA','AAACA'],'cpu',1022)
        g=nn.TripletMarginLoss(margin=10)(heads[0](pooled[:1]),heads[0](pooled[1:2]),heads[0](pooled[2:]))
        pairs=t.gather_local_pairs(heads[1],r[:1],r[1:2],r[2:],[0],[3])
        wp=t.gather_window_pairs(heads[2],r[:1],r[1:2],r[2:],[0],[3],3,'mean',2)
        losses=[g,t.local_contrastive_loss(*pairs,1,'cpu'),t.local_contrastive_loss(*wp,1,'cpu')]
        for loss in losses:
            grad=torch.autograd.grad(loss,model.layers[-1].self_attn.v_proj.lora_B,retain_graph=True)[0]
            assert grad.abs().sum()>0 and torch.isfinite(grad).all()
        opt.zero_grad();(sum(losses)/3).backward();opt.step()
    for n,p in model.named_parameters():
        if n in frozen:
            assert p.grad is None
            torch.testing.assert_close(p,frozen[n],rtol=0,atol=0)
    assert model.layers[-1].self_attn.v_proj.lora_A.grad.abs().sum()>0
    model.eval();base.load_state_dict(lora.merged_state_dict(model),strict=True);base.eval()
    torch.testing.assert_close(base(tokens)['representations'][33],model(tokens)['representations'][33],rtol=1e-5,atol=1e-6)
    assert set(base.state_dict())==set(lora.merged_state_dict(model))
    args=SimpleNamespace(out_dim=4,esm_model='fixture',last_trainable_layers=8,
                         window_k=3,window_pool='mean',window_tau=2,select_by='auroc_mean3',
                         finetune_mode='lora',adaptation_config=config,seed=42,training_provenance={})
    path=tmp_path/'lora.pt';t.save_phase1_checkpoint(path,model,*heads,args,1,{'auroc_mean3':.6})
    ckpt=torch.load(path,weights_only=True)
    assert ckpt['lora_merged'] and len(ckpt['lora_adapter_state_dict'])==32
    plain=TinyESM();plain.load_state_dict(ckpt['esm_state_dict'],strict=True)
    assert model.layers[-1].self_attn.q_proj.lora_B.requires_grad  # Saving did not merge in place.


def test_adapter_injection_preserves_head_rng_and_rejects_wrong_target_count():
    model=TinyESM();before=torch.get_rng_state().clone();lora.inject_lora(model,8)
    assert torch.equal(before,torch.get_rng_state())
    with pytest.raises(ValueError):lora.inject_lora(TinyESM(),34)
    with pytest.raises(ValueError):lora.inject_lora(model,8)


@pytest.mark.parametrize('mode',['lora','last_layers'])
def test_actual_training_entry_point_saves_loadable_checkpoint(tmp_path,monkeypatch,mode):
    t=trainer(monkeypatch)
    torch.manual_seed(7);model=TinyESM();original=deepcopy(model.state_dict())
    checkpoint=tmp_path/'phase0.pt';torch.save({'esm_state_dict':original},checkpoint)
    monkeypatch.setattr(t,'load_esm2_model',lambda _:(model,FakeAlphabet()))
    entry_pos=dict(mutation='A1V',sequence='VAAAA',position0=0)
    entry_neg=dict(mutation='A4C',sequence='AAACA',position0=3)
    families={'fixture':dict(wt_sequence='AAAAA',train_positives=[entry_pos],train_negatives=[entry_neg],
                             val_positives=[entry_pos],val_negatives=[entry_neg])}
    monkeypatch.setattr(t,'build_phase1_families',lambda *a,**k:(families,[]))
    out=tmp_path/'trained'
    args=['trainer','--backbone',str(checkpoint),'--out_dir',str(out),'--finetune_mode',mode,
          '--triplet_json',str(checkpoint),'--reference_csv',str(checkpoint),
          '--proteins_csv',str(checkpoint),'--split_json',str(checkpoint),
          '--epochs','2','--batch_size','1','--out_dim','4','--seed','42','--cuda','cpu','--no_wandb']
    monkeypatch.setattr(sys,'argv',args);t.main()
    c=torch.load(out/'phase1_backbone_best.pt',weights_only=True)
    assert c['adaptation']['method']==mode and c['seed']==42
    assert c['training_provenance']['phase0_checkpoint']==pe.file_sha(checkpoint)
    TinyESM().load_state_dict(c['esm_state_dict'],strict=True)
    if mode=='lora':
        assert c['lora_merged']
        for name,value in model.state_dict().items():
            if name.endswith(('.lora_A','.lora_B')):continue
            old_name=name.replace('.base.','.')
            torch.testing.assert_close(value,original[old_name],rtol=0,atol=0)


def stage_fixture(tmp_path):
    source=source_fixture(tmp_path);base=tmp_path/'base'
    fp.prepare(source,base);shutil.copyfile(source/'uniprot_dict.json',base/'uniprot_dict.json')
    cp0=tmp_path/'phase0.pt';cp1=tmp_path/'phase1.pt';cpl=tmp_path/'lora.pt'
    state=Fake1280().state_dict();torch.save({'esm_state_dict':state},cp0)
    payload=dict(esm_state_dict=state,window_k=3,window_pool='mean')
    payload.update({k:{'weight':torch.ones(1)} for k in
                    ('global_head_state_dict','local_head_state_dict','window_head_state_dict')})
    torch.save(payload,cp1)
    payload.update(lora_merged=True,adaptation=dict(method='lora',last_layers=8,target_modules=['q_proj','v_proj']),
                   training_provenance={'phase0_checkpoint':pe.file_sha(cp0)})
    torch.save(payload,cpl)
    return SimpleNamespace(base_package=base,work_dir=tmp_path/'work',export_dir=tmp_path/'exports',
                           phase0_checkpoint=cp0,phase1_checkpoint=cp1,phase1_lora_checkpoint=cpl,
                           cuda='cpu',batch_size=2,resume=False)


def test_all_four_stages_preserve_cohort_keys_masks_and_export_different_features(tmp_path):
    a=stage_fixture(tmp_path);shared={str(p):pe.file_sha(p) for p in a.base_package.rglob('*') if p.is_file()}
    originals={n:fp.read_table(a.base_package/fp.PREP/n) for n in fp.TABLES}
    class OffsetModel(Fake1280):
        def __init__(self,offset):super().__init__();self.offset=offset
        def forward(self,tokens,**kwargs):
            r=super().forward(tokens,**kwargs)
            r['representations'][1]+=self.offset
            return r
    globals_=[];cohorts=[]
    for i,stage in enumerate(stages.STAGES):
        r=stages.extract(a,stage,model_loader=lambda _,i=i:(OffsetModel(i),FakeAlphabet()))
        cohorts.append(r['config']['cohort_sha256'])
        package=stages.export(a,stage)
        stages.verify_package(package)
        for n,old in originals.items():
            new=fp.read_table(package/fp.PREP/n)
            assert new.equals(old)
            assert pe.file_sha(package/fp.PREP/n)==pe.file_sha(a.base_package/fp.PREP/n)
        with h5py.File(package/stages.FEATURES.parent/'phase3_seq_phase1_global.h5') as h:
            globals_.append(h['LONG'][:])
        with h5py.File(package/stages.FEATURES.parent/'phase3_seq_phase1_window.h5') as h:
            assert h['per_site/LONG_5;1022'].shape==(2,7,1280)
            assert np.all(h['LONG_1022'][4:]==0)
        with pytest.raises(FileExistsError):stages.export(a,stage)
    assert len(set(cohorts))==1
    assert all(not np.array_equal(globals_[0],x) for x in globals_[1:])
    assert shared=={str(p):pe.file_sha(p) for p in a.base_package.rglob('*') if p.is_file()}
    # Corrupt a copied label: checksums must reject it, rather than silently changing the cohort.
    target=a.export_dir/'Drive_V5_First1022_esm_raw_mean'/fp.PREP/'easy_train.tsv'
    target.write_text(target.read_text().replace('LOF','GOF'))
    with pytest.raises(ValueError,match='checksum'):stages.verify_package(target.parents[1])


def test_resume_rejects_another_stage_and_lora_rejects_another_parent(tmp_path):
    a=stage_fixture(tmp_path)
    stages.extract(a,'esm_raw',model_loader=lambda _:(Fake1280(),FakeAlphabet()))
    a.resume=True
    # A different model's raw weights cannot resume the same feature cache.
    def changed(_):
        m=Fake1280();m.layers[0].self_attn.k_proj.weight.data.add_(1)
        return m,FakeAlphabet()
    with pytest.raises(ValueError,match='provenance'):stages.extract(a,'esm_raw',model_loader=changed)
    with pytest.raises(ValueError,match='different Phase 0'):
        stages.validate_checkpoint(a.phase1_lora_checkpoint,'phase1_lora',a.phase1_checkpoint)
    with pytest.raises(ValueError,match='Phase 1'):stages.validate_checkpoint(a.phase1_checkpoint,'phase0')
