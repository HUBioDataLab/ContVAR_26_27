#!/usr/bin/env python3
"""Matched raw/Phase-0/Phase-1/Phase-1-LoRA features on the existing First1022 cohort."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
import torch

import first1022_pipeline as fp
import paired_embeddings as pe
from pair_attention_data import choose_device, load_dms, load_module

HERE = Path(__file__).resolve().parent
PROTOCOL = 'contvar-matched-encoder-stages-v1'
STAGES = ('esm_raw', 'phase0', 'phase1', 'phase1_lora')
DEFAULT_STAGES = ('esm_raw', 'phase0', 'phase1')
MODEL = 'esm2_t33_650M_UR50D'
FEATURES = Path('embeddings_v5_win7_mean')/'phase3_seq_phase1'


def sha_state(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def checkpoint_for(args, stage):
    value = None if stage == 'esm_raw' else getattr(args, stage+'_checkpoint', None)
    return Path(value) if value else None


def validate_checkpoint(path, stage, phase0_path=None):
    print(f'[CHECKPOINT] {stage}: {path}', flush=True)
    ckpt = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    state = ckpt.get('esm_state_dict')
    if not state or any('.lora_A' in k or '.lora_B' in k or '.base.' in k for k in state):
        raise ValueError(f'{stage}: expected ordinary (merged) esm_state_dict')
    if not all(torch.isfinite(x).all() for x in state.values()):
        raise ValueError(f'{stage}: nonfinite backbone weights')
    if ckpt.get('esm_model_name', MODEL) != MODEL:
        raise ValueError(f'{stage}: wrong ESM architecture')
    if stage == 'phase0' and 'global_head_state_dict' in ckpt:
        raise ValueError('Phase 0 path appears to be a Phase 1 checkpoint')
    if stage in ('phase1', 'phase1_lora'):
        for name in ('global_head_state_dict', 'local_head_state_dict', 'window_head_state_dict'):
            if name not in ckpt:
                raise ValueError(f'{stage}: missing {name}')
        if ckpt.get('window_k') != 3 or ckpt.get('window_pool') != 'mean':
            raise ValueError(f'{stage}: expected the existing win7 mean training setting')
    adaptation = ckpt.get('adaptation', {})
    if stage == 'phase1' and adaptation.get('method') == 'lora':
        raise ValueError('Use the ordinary last-eight-layer checkpoint for phase1')
    if stage == 'phase1_lora':
        if (not ckpt.get('lora_merged') or adaptation.get('method') != 'lora'
                or adaptation.get('last_layers') != 8
                or adaptation.get('target_modules') != ['q_proj', 'v_proj']):
            raise ValueError('Expected merged Phase 1 LoRA on the last eight Q/V projections')
        if ckpt.get('training_provenance', {}).get('phase0_checkpoint') != pe.file_sha(phase0_path):
            raise ValueError('LoRA was trained from a different Phase 0 checkpoint')
    return dict(checkpoint_sha256=pe.file_sha(path), epoch=ckpt.get('epoch'),
                adaptation=adaptation, validation=ckpt.get('val_metrics', {}))


def cohort(base):
    base = Path(base)
    fp.check_inputs(base, base/'uniprot_dict.json')
    tables = {n: fp.read_table(base/fp.PREP/n) for n in fp.TABLES}
    sequences = fp.api.load_sequences(base/'uniprot_dict.json')
    pairs = fp.prefix_pairs(tables, sequences)
    lookup = {(p['protein_id'], p['mutations']): p for p in pairs}
    for name, frame in tables.items():
        if not frame.sample_id.is_unique:
            raise ValueError(f'{name}: duplicated sample IDs')
        for row in frame.to_dict('records'):
            parsed, positions = fp.parsed_positions(row)
            seq = sequences[row['protein_id']]
            if (max(positions) > 1022 or len(positions) != len(set(positions))
                    or any(p > len(seq) or seq[p-1] != wt for wt, p, _ in parsed)):
                raise ValueError('Invalid or out-of-prefix genotype in the source cohort')
            if int(row['label_idx']) != fp.LABELS[row['label']]:
                raise ValueError('Inconsistent label mapping')
            p = lookup[(row['protein_id'], fp.mutation(row))]
            if any(row[c] != p[c] for c in pe.KEY_COLUMNS):
                raise ValueError('Expected standard First1022 lookup keys; do not use attention/crop tables')
    shared = [base/fp.PREP/n for n in fp.TABLES]
    shared += sorted((base/fp.PREP).glob('*go_vocab.json'))
    shared += sorted((base/fp.RAW).rglob('*.tsv'))
    shared += [base/'uniprot_dict.json', base/'go_terms_embeddings_anc2vec.npz']
    hashes = {str(p.relative_to(base)): pe.file_sha(p) for p in shared}
    return tables, sequences, pairs, hashes


def audit(args):
    tables, _, pairs, hashes = cohort(args.base_package)
    checkpoints = {s: validate_checkpoint(checkpoint_for(args, s), s) for s in ('phase0', 'phase1')}
    lora = checkpoint_for(args, 'phase1_lora')
    lora_ready = bool(lora and lora.exists())
    if lora_ready:
        checkpoints['phase1_lora'] = validate_checkpoint(lora, 'phase1_lora', args.phase0_checkpoint)
    if checkpoints['phase0']['checkpoint_sha256'] == checkpoints['phase1']['checkpoint_sha256']:
        raise ValueError('Phase 0 and Phase 1 paths point to identical checkpoint bytes')
    _, _, dms = load_dms(args.triplet_json, args.split_json, args.reference_csv, args.proteins_csv,
                         Path(args.work_dir)/'audit/dms')
    report = dict(protocol=PROTOCOL, status='PASS', rows={n:len(f) for n,f in tables.items()},
                  unique_genotypes=len(pairs), unique_proteins=len({p['protein_id'] for p in pairs}),
                  checkpoints=checkpoints, phase1_lora_ready=lora_ready, dms=dms,
                  cohort_sha256=pe.digest(hashes), shared_files=hashes,
                  note='Historical Phase 1 may lack parent/seed metadata; audit cannot reconstruct that history.')
    out = Path(args.work_dir)/'audit'; out.mkdir(parents=True, exist_ok=True)
    pe.json_write(out/'stage_audit.json', report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('shared_files','dms')}, indent=2))
    return report


def extract(args, stage, model_loader=None):
    tables, sequences, pairs, hashes = cohort(args.base_package)
    cp = checkpoint_for(args, stage)
    proof = validate_checkpoint(cp, stage, args.phase0_checkpoint) if cp else {}
    # Load on CPU first, fingerprint raw weights before the first forward, and freeze everything.
    if model_loader is None:
        go = load_module('stage_esm_loader', HERE/'phase_0_go_pretrained/go_model.py')
        model, alphabet = go.load_esm2_model(MODEL)
        if cp:
            ckpt = torch.load(cp, map_location='cpu', weights_only=True, mmap=True)
            model.load_state_dict(ckpt['esm_state_dict'], strict=True)
            del ckpt
    else:
        model, alphabet = model_loader(MODEL)
    model.requires_grad_(False).eval()
    source_id = proof.get('checkpoint_sha256') or sha_state(model)
    config = dict(protocol=PROTOCOL, stage=stage, checkpoint_sha256=source_id,
                  checkpoint_metadata=proof,
                  weight_source='pretrained_state_sha256' if cp is None else 'checkpoint_file_sha256',
                  model=MODEL, cohort_sha256=pe.digest(hashes), pair_spec_sha256=pe.digest(pairs),
                  global_pooling='mean', max_seq_len=1022, window_k=3, window_dtype='float16',
                  encoder_forward_dtype='float32_no_autocast', torch_version=str(torch.__version__),
                  source_sha256={n: pe.file_sha(HERE/n) for n in
                                 ('encoder_stage_comparison.py','paired_embeddings.py','extract_multiscale_embeddings.py',
                                  'phase_0_go_pretrained/go_model.py')})
    root = Path(args.work_dir)/stage
    root.mkdir(parents=True, exist_ok=True)
    prefix = root/FEATURES
    pe.extract(pairs, sequences, prefix, config, cp, MODEL, choose_device(args.cuda),
               args.batch_size, 3, 'float16', 1022, args.resume,
               model_loader=lambda _: (model, alphabet))
    for path in pe.paths(prefix).values():
        with h5py.File(path, 'a') as handle:
            handle.attrs.update(encoder_stage=stage, global_pooling='mean', max_seq_len=1022,
                                center_long_sequences=False, representation_protocol=PROTOCOL)
    report = verify_work(args, stage)
    meta = root/'metadata'; meta.mkdir(exist_ok=True)
    pe.json_write(meta/'stage_validation.json', report)
    return report


def verify_work(args, stage):
    _, _, pairs, hashes = cohort(args.base_package)
    prefix = Path(args.work_dir)/stage/FEATURES
    configs = []
    with ExitStack() as stack:
        handles = {k:stack.enter_context(h5py.File(p,'r')) for k,p in pe.paths(prefix).items()}
        for h in handles.values():
            config = json.loads(h.attrs['config_json'])
            if (not h.attrs.get('complete') or config['protocol'] != PROTOCOL
                    or config['stage'] != stage or config['cohort_sha256'] != pe.digest(hashes)
                    or config['global_pooling'] != 'mean'
                    or config['pair_spec_sha256'] != pe.digest(pairs)):
                raise ValueError('Incomplete/mixed-stage/mixed-cohort embeddings')
            configs.append(config)
        if any(c != configs[0] for c in configs):
            raise ValueError('Mixed checkpoint/forward provenance across output H5 files')
        report = fp.verify_handles(handles, pairs)
    if report['embedding_dim'] != 1280:
        raise ValueError('Expected 1280-dimensional ESM-2 features')
    cp = checkpoint_for(args, stage)
    if cp and configs[0]['checkpoint_sha256'] != pe.file_sha(cp):
        raise ValueError('Checkpoint changed since inference')
    return dict(report, protocol=PROTOCOL, encoder_stage=stage, config=configs[0],
                output_files={k:dict(bytes=p.stat().st_size, sha256=pe.file_sha(p))
                              for k,p in pe.paths(prefix).items()})


def export(args, stage):
    report = verify_work(args, stage)
    _, _, _, shared = cohort(args.base_package)
    base, source = Path(args.base_package), Path(args.work_dir)/stage
    target = Path(args.export_dir)/f'Drive_V5_First1022_{stage}_mean'
    staging = target.with_name(target.name+'.incomplete')
    if target.exists() or staging.exists():
        raise FileExistsError(f'Choose a new export destination: {target}')
    staging.mkdir(parents=True)
    for name, sha in shared.items():
        dst = staging/name; dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base/name, dst)
        if pe.file_sha(dst) != sha:
            raise ValueError(f'Copy/checksum mismatch: {name}')
    for kind, path in pe.paths(source/FEATURES).items():
        dst = pe.paths(staging/FEATURES)[kind]; dst.parent.mkdir(parents=True,exist_ok=True)
        print(f'[COPY] {stage}/{kind}', flush=True)
        shutil.copyfile(path, dst)
        if pe.file_sha(dst) != report['output_files'][kind]['sha256']:
            raise ValueError(f'Feature copy mismatch: {kind}')
    meta = staging/'metadata'; meta.mkdir()
    pe.json_write(meta/'stage_validation.json', report)
    manifest = dict(protocol=PROTOCOL, encoder_stage=stage, cohort_sha256=pe.digest(shared),
                    source_shared_sha256=shared, global_pooling='mean', files={str(p.relative_to(staging)):
                        dict(bytes=p.stat().st_size,sha256=pe.file_sha(p))
                        for p in staging.rglob('*') if p.is_file()})
    pe.json_write(meta/'package_manifest.json',manifest)
    (staging/'README.md').write_text(
        f'# ContVAR — {stage} encoder features\n\n'
        'Matched First1022 cohort; original labels, split membership, order and lookup keys are unchanged.\n'
        'Global/site/window features are all re-encoded by this stage. Global pooling is mean.\n'
        'Global and site outputs are 1280-D; windows are [7,1280] with boundary masks and multisite arrays.\n'
        'The legacy embeddings_v5_win7_mean/phase3_seq_phase1_* filenames are retained for decoder compatibility; '
        f'the actual encoder stage is **{stage}**, recorded in H5 attributes and metadata.\n'
        'No projection-head embeddings or attention-pooling adapters are used.\n'
        'Use a fresh decoder feature cache and retrain the same decoder for each stage.\n'
        'Verify with encoder_stage_comparison.py verify-package --package_dir THIS_DIRECTORY.\n')
    # Include the README in the checksummed payload too.
    manifest['files']['README.md'] = dict(bytes=(staging/'README.md').stat().st_size,
                                         sha256=pe.file_sha(staging/'README.md'))
    pe.json_write(meta/'package_manifest.json',manifest)
    staging.rename(target)
    verify_package(target)
    print(f'[PACKAGE READY] {target}', flush=True)
    return target


def verify_package(root):
    root = Path(root)
    manifest = json.loads((root/'metadata/package_manifest.json').read_text())
    if manifest['protocol'] != PROTOCOL or manifest['encoder_stage'] not in STAGES:
        raise ValueError('Wrong stage package protocol')
    for name, info in manifest['files'].items():
        p = root/name
        if p.stat().st_size != info['bytes'] or pe.file_sha(p) != info['sha256']:
            raise ValueError(f'Package checksum mismatch: {name}')
    shared = {name: pe.file_sha(root/name) for name in manifest['source_shared_sha256']}
    if shared != manifest['source_shared_sha256'] or pe.digest(shared) != manifest['cohort_sha256']:
        raise ValueError('Exported cohort differs from the source tables/GO/sequences')
    tables = {n:fp.read_table(root/fp.PREP/n) for n in fp.TABLES}
    pairs = fp.prefix_pairs(tables, fp.api.load_sequences(root/'uniprot_dict.json'))
    with ExitStack() as stack:
        handles = {k:stack.enter_context(h5py.File(p,'r')) for k,p in pe.paths(root/FEATURES).items()}
        for h in handles.values():
            if not h.attrs.get('complete') or h.attrs.get('encoder_stage') != manifest['encoder_stage']:
                raise ValueError('Incomplete/mixed-stage H5')
        report = fp.verify_handles(handles,pairs)
    if report['embedding_dim'] != 1280:
        raise ValueError('Wrong feature dimension')
    print(f'[VERIFY PASS] {manifest["encoder_stage"]}: {report}',flush=True)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['audit','extract','verify','export','verify-package'])
    p.add_argument('--stages',nargs='+',choices=STAGES,default=list(DEFAULT_STAGES),
                   help='Stages to process (default: esm_raw phase0 phase1; phase1_lora is opt-in/archived)')
    p.add_argument('--base_package',type=Path)
    p.add_argument('--phase0_checkpoint',type=Path)
    p.add_argument('--phase1_checkpoint',type=Path)
    p.add_argument('--phase1_lora_checkpoint',type=Path)
    p.add_argument('--work_dir',type=Path)
    p.add_argument('--export_dir',type=Path)
    p.add_argument('--package_dir',type=Path)
    for key, filename in [('triplet_json','triplet_data.json'),('split_json','dms_protein_split.json'),
                          ('reference_csv','0_DMS_substitutions_reference_file.csv'),('proteins_csv','proteins_2.csv')]:
        p.add_argument('--'+key,default=str(HERE/filename))
    p.add_argument('--cuda',default='auto')
    p.add_argument('--batch_size',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    return p


def main():
    p=parser(); a=p.parse_args()
    if a.command=='verify-package':
        if not a.package_dir: p.error('--package_dir is required')
        verify_package(a.package_dir); return
    if not a.base_package or not a.work_dir: p.error('--base_package and --work_dir are required')
    if a.command=='audit':
        if any(getattr(a,s+'_checkpoint') is None for s in ('phase0', 'phase1')):
            p.error('--phase0_checkpoint and --phase1_checkpoint are required for audit')
        audit(a); return
    if a.command=='export' and not a.export_dir: p.error('--export_dir is required')
    for stage in a.stages:
        if stage != 'esm_raw' and not checkpoint_for(a,stage): p.error(f'Missing {stage} checkpoint')
        if stage=='phase1_lora' and not a.phase0_checkpoint: p.error('--phase0_checkpoint required to audit LoRA parent')
        globals()[a.command if a.command!='verify' else 'verify_work'](a,stage)


if __name__=='__main__':
    main()
