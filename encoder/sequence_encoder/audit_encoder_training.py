#!/usr/bin/env python3
"""Read-only Phase-1 input/checkpoint audit. Never trains or loads an ESM model.

PASS means the listed integrity checks passed, not that all historical training
behavior or scientific generalization has been proven correct.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import sys

import torch


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def audit_data(root):
    spec = importlib.util.spec_from_file_location('audit_dms_data', root/'phase_1_dms_fine_tuning/dms_data.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    files = {key: root/name for key,name in dict(triplet='triplet_data.json',
        split='dms_protein_split.json', reference='0_DMS_substitutions_reference_file.csv',
        proteins='proteins_2.csv').items()}
    captured = io.StringIO()
    with redirect_stdout(captured):
        families, skipped = module.build_phase1_families(str(files['triplet']), str(files['reference']),
            str(files['split']), proteins_csv=str(files['proteins']))
    splits = json.loads(files['split'].read_text())
    if 'family_to_split' not in splits:
        raise ValueError('This audit expects the current family-level DMS split')
    normalized = defaultdict(list)
    for key,value in splits['family_to_split'].items():
        normalized[module.normalize_name(key)].append((key,value))
    counts = Counter()
    errors, warnings, fallback = [], [], []
    roles, seq_roles = defaultdict(set), defaultdict(set)
    max_len = max_pos = 0
    training_families, validation_families = [], []
    for key, family in families.items():
        split_key = module.normalize_name(key)+'_wt_model'
        actual = splits['family_to_split'].get(split_key, 'train')
        intended_hits = normalized.get(split_key, [])
        if split_key not in splits['family_to_split']:
            fallback.append(dict(family=key, actual=actual, declared_matches=intended_hits))
            if len(intended_hits)!=1 or intended_hits[0][1]!=actual:
                errors.append(dict(type='split_fallback_changes_or_cannot_resolve_assignment',family=key))
        intended_key = intended_hits[0][0] if len(intended_hits)==1 else split_key
        protein = splits.get('family_to_protein_id',{}).get(intended_key)
        if protein:
            roles[actual].add(protein)
        else:
            errors.append(dict(type='unresolved_protein_split_identity',family=key))
        seq_roles[actual].add(family['wt_sequence'])
        wt = family['wt_sequence']
        max_len = max(max_len,len(wt))
        if family['train_positives']: training_families.append(key)
        if family['val_positives']: validation_families.append(key)
        label_sets = {}
        for name in ('train_positives','train_negatives','val_positives','val_negatives'):
            entries = family[name]
            label_sets[name] = {e['mutation'] for e in entries}
            for entry in entries:
                counts[name]+=1
                pos, mutseq = entry['position0'], entry['sequence']
                max_pos=max(max_pos,pos+1)
                bad = None
                if not 0<=pos<len(wt): bad='invalid_position'
                elif len(mutseq)!=len(wt): bad='length_mismatch'
                else:
                    differences=[i for i,(a,b) in enumerate(zip(wt,mutseq)) if a!=b]
                    if differences!=[pos]: bad='not_exactly_one_substitution_at_declared_site'
                    elif wt[pos]!=entry['mutation'][0] or mutseq[pos]!=entry['mutation'][-1]: bad='aa_identity_mismatch'
                if pos>=1022: bad='mutation_lost_by_training_truncation'
                if bad: errors.append(dict(type=bad,family=key,mutation=entry['mutation']))
                if pos<3 or pos+3>=len(wt): counts['natural_terminal_window_'+name]+=1
        for a,b in [('train_positives','train_negatives'),('val_positives','val_negatives')]:
            if label_sets[a]&label_sets[b]: errors.append(dict(type='conflicting_dms_labels',family=key))
        if (label_sets['train_positives']|label_sets['train_negatives']) & (label_sets['val_positives']|label_sets['val_negatives']):
            errors.append(dict(type='train_val_variant_overlap',family=key))
    overlaps={f'train_{role}_proteins': sorted(roles['train']&roles[role]) for role in ('val','test')}
    overlaps.update({f'train_{role}_identical_wt_sequences':len(seq_roles['train']&seq_roles[role]) for role in ('val','test')})
    if any(overlaps.values()): errors.append(dict(type='within_phase1_split_overlap',details=overlaps))
    if fallback: warnings.append('Split-name normalization misses some literal JSON keys. In these inputs all resolved fallback assignments are train, so current assignments are unchanged.')
    if len(validation_families)<5: warnings.append('Validation covers very few assay families; checkpoint selection may not generalize broadly.')
    if skipped or captured.getvalue(): errors.append(dict(type='loader_skips_or_warnings',skipped=skipped,output=captured.getvalue()))
    if not counts['train_positives'] or not counts['val_positives'] or not counts['val_negatives']:
        errors.append(dict(type='empty_training_or_validation_class'))
    source_names=['phase_1_dms_fine_tuning/dms_data.py','phase_1_dms_fine_tuning/phase1_dms_backbone_finetune.py','phase_0_go_pretrained/go_model.py']
    return dict(status='FAIL' if errors else 'PASS', errors=errors,warnings=warnings,
                families=len(families),train_families=len(training_families),val_families=validation_families,
                counts=dict(counts),max_wt_length=max_len,max_mutation_position1=max_pos,
                split_fallbacks=fallback,overlaps=overlaps,
                inputs_sha256={key:sha(path) for key,path in files.items()},
                source_sha256={name:sha(root/name) for name in source_names})


def load_checkpoint(path):
    print(f'[CHECKPOINT] reading on CPU: {path}',flush=True)
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def audit_checkpoint(path, pool, phase0=None):
    ckpt=load_checkpoint(path)
    errors=[]
    metadata={key:ckpt.get(key) for key in ('epoch','esm_dim','out_dim','esm_model_name','last_trainable_layers','window_k','window_pool','window_tau','select_by','val_metrics')}
    expected=dict(esm_dim=1280,out_dim=256,esm_model_name='esm2_t33_650M_UR50D',last_trainable_layers=8,window_k=3,window_pool=pool)
    for key,value in expected.items():
        if ckpt.get(key)!=value: errors.append(dict(type='checkpoint_setting',key=key,expected=value,actual=ckpt.get(key)))
    tensor_counts={}
    required=('esm_state_dict','global_head_state_dict','local_head_state_dict','window_head_state_dict')
    for key in required:
        state=ckpt.get(key)
        if not state:
            errors.append(dict(type='missing_checkpoint_component',key=key));continue
        total=0
        for name,tensor in state.items():
            if not isinstance(tensor,torch.Tensor):
                errors.append(dict(type='non_tensor_state',component=key,name=name));continue
            total+=tensor.numel()
            if not torch.isfinite(tensor).all().item(): errors.append(dict(type='nonfinite_weights',component=key,name=name))
        tensor_counts[key]=total
        print(f'[FINITE CHECK] {key}: {total:,} elements',flush=True)
    for key in required[1:]:
        state=ckpt.get(key,{})
        first=state.get('net.0.weight')
        last=state.get('net.4.weight' if key=='global_head_state_dict' else 'net.2.weight')
        if first is None or tuple(first.shape)!=(256,1280) or last is None or tuple(last.shape)!=(256,256):
            errors.append(dict(type='unexpected_head_shapes',component=key))
    esm_state=ckpt.get('esm_state_dict',{})
    layer_ids={int(m.group(1)) for name in esm_state for m in [re.search(r'^layers\.(\d+)\.',name)] if m}
    embed=esm_state.get('embed_tokens.weight')
    if layer_ids!=set(range(33)) or embed is None or embed.shape[-1]!=1280:
        errors.append(dict(type='unexpected_backbone_architecture',layer_ids=sorted(layer_ids)))
    last_weight=esm_state.get('layers.32.self_attn.k_proj.weight')
    metadata['last_layer_k_proj_norm']=float(last_weight.float().norm()) if last_weight is not None else None
    metrics=ckpt.get('val_metrics',{})
    for key in ('auroc_g','auroc_l','auroc_w','auroc_mean3'):
        value=metrics.get(key)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
            errors.append(dict(type='invalid_validation_metric',key=key,value=value))
    if ckpt.get('epoch',0)<1: errors.append(dict(type='invalid_checkpoint_epoch'))
    initial_comparison=None
    if phase0:
        initial=load_checkpoint(phase0).get('esm_state_dict',{})
        current=ckpt.get('esm_state_dict',{})
        changed=Counter(); frozen_changed=[]; missing=[]
        for name,tensor in current.items():
            if name not in initial or initial[name].shape!=tensor.shape:
                missing.append(name);continue
            if not torch.equal(initial[name],tensor):
                layer=re.search(r'(?:^|\.)layers\.(\d+)\.',name)
                if layer and int(layer.group(1))>=25: changed['last_8_layers']+=1
                elif 'emb_layer_norm_after' in name: changed['final_layer_norm']+=1
                else: frozen_changed.append(name)
        if missing or frozen_changed or not changed['last_8_layers']:
            errors.append(dict(type='unexpected_difference_from_supplied_phase0',missing=missing,
                               frozen_changed=frozen_changed,no_changed_last_layers=not bool(changed['last_8_layers'])))
        initial_comparison=dict(phase0_sha256=sha(phase0),changed_tensor_counts=dict(changed),frozen_changed=frozen_changed,missing=missing)
    return dict(status='FAIL' if errors else 'PASS',errors=errors,metadata=metadata,
                checkpoint_sha256=sha(path),tensor_element_counts=tensor_counts,phase0_comparison=initial_comparison,
                historical_limit='Checkpoint weights/settings are inspected. The checkpoint does not record input/code hashes or per-head gradient history; this cannot prove the exact historical execution.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source_root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--phase0',type=Path,help='Exact initial Phase-0 checkpoint, if retained')
    p.add_argument('--pool',choices=('mean','distance'),default='mean')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    report=dict(data=audit_data(args.source_root))
    report['checkpoint']=audit_checkpoint(args.checkpoint,args.pool,args.phase0) if args.checkpoint else {'status':'NOT_CHECKED','reason':'Checkpoint exists only on server'}
    report['scope']='Current Phase-1 source/input integrity and optional saved checkpoint checks; not a full historical Phase-0/Phase-1 training replay.'
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(f'[DATA] {report["data"]["status"]}; max sequence={report["data"]["max_wt_length"]}; max mutation position={report["data"]["max_mutation_position1"]}')
    print(f'[CHECKPOINT] {report["checkpoint"]["status"]}')
    print(f'[SAVED] {args.out}')
    if report['data']['status']=='FAIL' or report['checkpoint']['status']=='FAIL':sys.exit(1)


if __name__=='__main__':main()
