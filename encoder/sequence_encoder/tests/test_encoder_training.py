"""Exercise actual trainer function definitions without ESM downloads or W&B.

AST loading only skips top-level CLI/dependency imports. Function bodies are not
rewritten. These are implementation tests, not a replay of a historical GPU run.
"""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_paired_embeddings import FakeAlphabet


def trainer_functions():
    names = {'ProjectionHead', 'freeze_esm_except_last_n', 'collate_triplets',
             'encode_sequences', '_normalize_positions', 'extract_mut_site_vec',
             'pool_local_window', 'gather_local_pairs', 'gather_window_pairs',
             'local_contrastive_loss', 'save_phase1_checkpoint'}
    ns = dict(torch=torch, nn=nn, F=F, np=np)
    for file, selected in [(ROOT/'phase_0_go_pretrained/go_model.py', {'tokenize_sequences'}),
                           (ROOT/'phase_1_dms_fine_tuning/phase1_dms_backbone_finetune.py', names)]:
        tree = ast.parse(file.read_text())
        body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in selected]
        assert {n.name for n in body} == selected
        exec(compile(ast.Module(body=body, type_ignores=[]), str(file), 'exec'), ns)
    return ns


class TinyBackbone(nn.Module):
    num_layers = 33
    embed_dim = 5

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 5, padding_idx=0)
        self.layers = nn.ModuleList([nn.Linear(5, 5) for _ in range(33)])
        self.emb_layer_norm_after = nn.LayerNorm(5)

    def forward(self, tokens, **kwargs):
        h = self.embed_tokens(tokens)
        valid = (tokens != 0).unsqueeze(-1)
        context = (h*valid).sum(1, keepdim=True)/valid.sum(1, keepdim=True)
        h = h + context
        for layer in self.layers:
            h = h + .05*torch.tanh(layer(h))
        h = self.emb_layer_norm_after(h)
        return {'representations': {33: h}}


def test_tokenization_pooling_and_mutation_index_are_aligned():
    ns = trainer_functions()
    class TokenValueModel:
        num_layers = 1
        def __call__(self, tokens, **kwargs):
            return {'representations': {1: tokens.float().unsqueeze(-1)}}
    pooled, residues = ns['encode_sequences'](TokenValueModel(), FakeAlphabet(), ['ACD', 'VV'], 'cpu', 1022)
    torch.testing.assert_close(pooled[:, 0], torch.tensor([(1+3+4)/3, 22.]))
    assert [len(x) for x in residues] == [3, 2]
    assert ns['extract_mut_site_vec'](residues[0], 1).item() == 3
    assert ns['extract_mut_site_vec'](residues[0], 3) is None


@pytest.mark.parametrize('mode', ['mean', 'distance'])
def test_window_is_seven_residues_including_center_and_handles_termini(mode):
    ns = trainer_functions()
    x = torch.arange(10.).unsqueeze(-1)
    for pos in [0, 5, 9]:
        start, end = max(0, pos-3), min(10, pos+4)
        w = torch.ones(end-start) if mode == 'mean' else torch.exp(-torch.abs(torch.arange(start,end)-pos)/2.)
        expected = (x[start:end, 0]*w).sum()/w.sum()
        actual = ns['pool_local_window'](x, pos, 3, mode, 2.)
        torch.testing.assert_close(actual[0], expected)
    assert ns['pool_local_window'](x, -1, 3, mode) is None


def test_positive_and_negative_pairs_use_their_own_wt_positions():
    ns = trainer_functions()
    wt = torch.arange(10.).unsqueeze(-1)
    pos, neg = wt+100, wt+200
    local = ns['gather_local_pairs'](nn.Identity(), [wt], [pos], [neg], [2], [8])
    assert [x.item() for x in local] == [2, 102, 8, 208]
    windows = ns['gather_window_pairs'](nn.Identity(), [wt], [pos], [neg], [2], [8], 1, 'mean', 2.)
    assert [x.item() for x in windows] == [2, 102, 8, 208]


def test_contrastive_gradient_pulls_positive_and_pushes_near_negative():
    loss_fn = trainer_functions()['local_contrastive_loss']
    anchor = torch.tensor([[0., 0.]])
    positive = torch.tensor([[.3, 0.]], requires_grad=True)
    negative = torch.tensor([[.2, 0.]], requires_grad=True)
    loss = loss_fn(anchor, positive, anchor, negative, 1., 'cpu')
    loss.backward()
    assert torch.isfinite(loss)
    assert positive.grad[0, 0] > 0  # gradient descent reduces positive distance
    assert negative.grad[0, 0] < 0  # gradient descent increases negative distance


@pytest.mark.parametrize('mode', ['mean', 'distance'])
def test_each_head_backpropagates_to_trainable_backbone_and_frozen_layers_stay_fixed(mode):
    torch.manual_seed(11)
    ns = trainer_functions()
    model = TinyBackbone()
    ns['freeze_esm_except_last_n'](model, 8)
    before = {name: p.detach().clone() for name,p in model.named_parameters()}
    pooled, residues = ns['encode_sequences'](model, FakeAlphabet(), ['AAAAA', 'VAAAA', 'AAACA'], 'cpu', 1022)
    heads = [ns['ProjectionHead'](5, 4, deep=(i==0)) for i in range(3)]
    global_loss = nn.TripletMarginLoss(margin=2.5)(heads[0](pooled[:1]), heads[0](pooled[1:2]), heads[0](pooled[2:]))
    local_pairs = ns['gather_local_pairs'](heads[1], residues[:1], residues[1:2], residues[2:], [0], [3])
    window_pairs = ns['gather_window_pairs'](heads[2], residues[:1], residues[1:2], residues[2:], [0], [3], 3, mode, 2.)
    losses = [global_loss, ns['local_contrastive_loss'](*local_pairs, 1., 'cpu'),
              ns['local_contrastive_loss'](*window_pairs, 1., 'cpu')]
    target = model.layers[-1].weight
    for loss in losses:
        grad = torch.autograd.grad(loss, target, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] +
                                 [p for head in heads for p in head.parameters()], lr=.01)
    optimizer.zero_grad()
    (sum(losses)/3).backward()
    optimizer.step()
    changed = []
    for name,p in model.named_parameters():
        if p.requires_grad:
            changed.append(not torch.equal(before[name], p))
        else:
            assert p.grad is None
            assert torch.equal(before[name], p)
    assert any(changed)
    for i, layer in enumerate(model.layers):
        assert all(p.requires_grad == (i>=25) for p in layer.parameters())


def test_checkpoint_contains_three_heads_and_training_settings(tmp_path):
    ns = trainer_functions()
    heads = [ns['ProjectionHead'](5, 4) for _ in range(3)]
    args = SimpleNamespace(out_dim=4, esm_model='fixture', last_trainable_layers=8,
                           window_k=3, window_pool='mean', window_tau=2., select_by='auroc_mean3')
    path = tmp_path/'checkpoint.pt'
    ns['save_phase1_checkpoint'](path, TinyBackbone(), *heads, args, 2, {'auroc_mean3': .7})
    payload = torch.load(path, map_location='cpu', weights_only=True)
    assert payload['window_k'] == 3 and payload['window_pool'] == 'mean'
    assert payload['epoch'] == 2
    for key in ('esm_state_dict', 'global_head_state_dict', 'local_head_state_dict', 'window_head_state_dict'):
        assert payload[key] and all(torch.isfinite(x).all() for x in payload[key].values())


def test_saved_checkpoint_audit_detects_nonfinite_weights_and_wrong_freeze_history(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('training_integrity', ROOT/'audit_encoder_training.py')
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    # A small state fixture tests the auditor; it is deliberately not a real ESM.
    esm = {f'layers.{i}.weight': torch.ones(1) for i in range(33)}
    esm['embed_tokens.weight'] = torch.ones(2,1280)
    esm['layers.32.self_attn.k_proj.weight'] = torch.ones(1,1)
    initial = {key: val.clone() for key,val in esm.items()}
    esm['layers.32.weight'] += 1
    ns = trainer_functions()
    payload = dict(esm_state_dict=esm, esm_dim=1280, out_dim=256,
                   esm_model_name='esm2_t33_650M_UR50D',last_trainable_layers=8,
                   window_k=3,window_pool='mean',window_tau=2,select_by='auroc_mean3',epoch=3,
                   val_metrics={key:.7 for key in ('auroc_g','auroc_l','auroc_w','auroc_mean3')})
    for i,key in enumerate(('global_head_state_dict','local_head_state_dict','window_head_state_dict')):
        payload[key] = ns['ProjectionHead'](1280,256,deep=(i==0)).state_dict()
    path, first = tmp_path/'weights.pt', tmp_path/'phase0.pt'
    torch.save(payload,path);torch.save({'esm_state_dict':initial},first)
    assert audit.audit_checkpoint(path,'mean',first)['status']=='PASS'
    esm['layers.0.weight'] += 1
    torch.save(payload,path)
    report = audit.audit_checkpoint(path,'mean',first)
    assert any(e['type']=='unexpected_difference_from_supplied_phase0' for e in report['errors'])
    payload['window_head_state_dict']['net.0.weight'][0,0] = float('nan')
    torch.save(payload,path)
    assert any(e['type']=='nonfinite_weights' for e in audit.audit_checkpoint(path,'mean')['errors'])
