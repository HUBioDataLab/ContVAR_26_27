#!/usr/bin/env python3
"""Export both repaired encoders, trim windows, then verify a downloaded Drive copy.

No training/inference. Inputs are read-only; outputs require new directories.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np
import pandas as pd

from paired_embeddings import KINDS, file_sha, json_write, paths
from repair_paired_embeddings import TABLES, validate_prepared


def read_json(path):
    return json.loads(Path(path).read_text())


def selected_pairs(path):
    frame=pd.read_csv(path,sep='\t',keep_default_na=False)
    pairs=[]
    for row in frame.to_dict('records'):
        row['n_mutations']=int(row['n_mutations'])
        row['positions']=json.loads(row['positions_1based'])
        row['ranges']=json.loads(row['crop_ranges_0based'])
        pairs.append(row)
    return pairs


def copy_attrs(source,target):
    for key,val in source.attrs.items():
        target.attrs[key]=val


def trim_window(source,destination,k=3):
    """Preserve root/group/dataset metadata, including repaired crop coordinates."""
    if Path(destination).exists() or Path(source).resolve()==Path(destination).resolve():
        raise FileExistsError('Window output must be a NEW file')
    with h5py.File(source,'r') as src, h5py.File(destination,'w') as dst:
        saved=int(src.attrs['window_radius_k'])
        center=int(src.attrs.get('center_index',saved))
        if not 0<=k<=saved or not k<=center<2*saved+1-k:
            raise ValueError('Invalid target radius or source center')
        sl=slice(center-k,center+k+1)
        copy_attrs(src,dst)
        dst.attrs['complete']=False
        dst.attrs['window_radius_k']=k
        dst.attrs['window_len']=2*k+1
        dst.attrs['center_index']=k
        dst.attrs['trimmed_from_k']=int(src.attrs.get('trimmed_from_k',saved))
        dst.attrs['source_saved_window_radius_k']=saved
        def copy_item(name,obj):
            if isinstance(obj,h5py.Group):
                copy_attrs(obj,dst.require_group(name));return
            parent,_,leaf=name.rpartition('/')
            target=dst.require_group(parent) if parent else dst
            if name.startswith('per_site_mask/'):
                data=obj[:,sl]
            elif name.startswith('per_site/'):
                data=obj[:,sl,:]
            elif name.startswith('mask/'):
                data=obj[sl]
            elif '/' not in name:
                data=obj[sl,:]
            else:
                raise ValueError(f'Unrecognized window dataset layout: {name}')
            new=target.create_dataset(leaf,data=data)
            copy_attrs(obj,new)
        src.visititems(copy_item)
        dst.attrs['complete']=True
    print(f'[WINDOW] {Path(destination).name}: W={2*k+1}; crop metadata and per_site masks retained',flush=True)


def audit_mode(root,mode,k):
    prep=root/'prepared_v5_combinatorials'
    tables={name:pd.read_csv(prep/name,sep='\t',dtype=str,keep_default_na=False) for name in TABLES}
    prefix=root/f'embeddings_v5_win7_{mode}'/'phase3_seq_phase1'
    pairs=selected_pairs(root/'validation'/mode/'repair_pairs.tsv')
    with ExitStack() as stack:
        handles={kind:stack.enter_context(h5py.File(path,'r')) for kind,path in paths(prefix).items()}
        for kind,handle in handles.items():
            if not handle.attrs.get('complete',False):
                raise ValueError(f'{mode}/{kind}: incomplete H5')
        if int(handles['window'].attrs['window_radius_k'])!=k:
            raise ValueError('Wrong saved window radius')
        report=validate_prepared(handles,tables,k,pairs)
    return report


def build_export(mean_dir,distance_dir,out_dir,k=3):
    sources={'mean':Path(mean_dir),'distance':Path(distance_dir)}
    out=Path(out_dir)
    staging=out.with_name(out.name+'.incomplete')
    if out.exists() or staging.exists():
        raise FileExistsError('Export destination/staging exists; choose a new directory or inspect the incomplete export')
    # Validate both inputs and the shared table contract before copying gigabytes.
    checkpoint_hashes=set()
    for mode,source in sources.items():
        if read_json(source/'validation.json').get('status')!='PASS':
            raise ValueError(f'{mode}: merged validation has not passed')
        checkpoint=read_json(source/'provenance.json')['patch']['checkpoint_sha256']
        checkpoint_hashes.add(checkpoint)
        for path in paths(source/'embeddings'/'phase3_seq_phase1').values():
            with h5py.File(path,'r') as handle:
                if not handle.attrs.get('complete'):raise ValueError(f'Incomplete input: {path}')
                if handle.attrs.get('patch_checkpoint_sha256')!=checkpoint:
                    raise ValueError(f'{mode}: H5 checkpoint identity differs from merged provenance')
        if not (source.parent/'repair_pairs.tsv').is_file():
            raise FileNotFoundError(source.parent/'repair_pairs.tsv')
    if len(checkpoint_hashes)!=2:
        raise ValueError('Mean and distance reference the SAME checkpoint; check the exported source paths')
    for name in TABLES:
        a=pd.read_csv(sources['mean']/'prepared'/name,sep='\t',dtype=str,keep_default_na=False)
        b=pd.read_csv(sources['distance']/'prepared'/name,sep='\t',dtype=str,keep_default_na=False)
        if not a.equals(b):
            raise ValueError(f'{name}: mean/distance prepared tables differ; cannot publish a shared prepared folder')
    staging.mkdir(parents=True)
    shutil.copytree(sources['mean']/'prepared',staging/'prepared_v5_combinatorials')
    sequence_hashes=set()
    source_info={}
    for mode,source in sources.items():
        print(f'[EXPORT] {mode}',flush=True)
        dest=staging/f'embeddings_v5_win7_{mode}'
        dest.mkdir()
        validation=staging/'validation'/mode
        validation.mkdir(parents=True)
        for name in ('validation.json','provenance.json'):
            shutil.copy2(source/name,validation/('merged_'+name))
        shutil.copy2(source.parent/'repair_pairs.tsv',validation/'repair_pairs.tsv')
        provenance=read_json(source/'provenance.json')
        sequence_hashes.add(provenance['config']['sequences_sha256'])
        source_info[mode]={'checkpoint_sha256':provenance['patch']['checkpoint_sha256'],
                           'merged_source':str(source.resolve())}
        for kind in KINDS:
            src=paths(source/'embeddings'/'phase3_seq_phase1')[kind]
            dst=paths(dest/'phase3_seq_phase1')[kind]
            print(f'[COPY] {mode}/{kind}',flush=True)
            if kind=='window':trim_window(src,dst,k)
            else:shutil.copyfile(src,dst)
        report=audit_mode(staging,mode,k)
        json_write(validation/'window7_validation.json',report)
        print(f'[PASS] {mode}: all prepared lookups and repaired contexts validated',flush=True)
    if len(sequence_hashes)!=1:raise ValueError('Mean/distance sequence dictionaries differ')
    hashes={}
    for path in sorted(staging.rglob('*')):
        if path.is_file():
            print(f'[SHA256] {path.relative_to(staging)}',flush=True)
            hashes[str(path.relative_to(staging))]={'bytes':path.stat().st_size,'sha256':file_sha(path)}
    manifest=dict(status='PASS',kind='corrected_encoder_artifacts_export',window_radius_k=k,
                  required_sequence_sha256=next(iter(sequence_hashes)),encoders=source_info,files=hashes)
    json_write(staging/'corrected_export_manifest.json',manifest)
    staging.rename(out)
    print(f'[EXPORT READY] {out}')
    print('[NEXT] Copy these contents into the separately prepared local Drive copy; run verify there.')


def verify_package(root):
    root=Path(root)
    ready=root/'PACKAGE_READY.json'
    if ready.exists():ready.unlink()
    manifest=read_json(root/'corrected_export_manifest.json')
    if manifest.get('status')!='PASS':raise ValueError('Export has not passed validation')
    shared=read_json(root/'shared_assets_manifest.json')
    if not {'uniprot_dict.json','go_terms_embeddings_anc2vec.npz'}.issubset(shared['files']):
        raise ValueError('Shared manifest lacks required sequence/GO artifacts')
    if not any(name.startswith('splits_v5_combinatorials_merged/') for name in shared['files']):
        raise ValueError('Raw V5 split files are missing from the shared manifest')
    for origin,entries in [('export',manifest['files']),('shared assets',shared['files'])]:
        for relative,rec in entries.items():
            path=root/relative
            if not path.is_file() or path.stat().st_size!=rec['bytes'] or file_sha(path)!=rec['sha256']:
                raise ValueError(f'{origin}: missing/changed file: {relative}')
        print(f'[PASS] {origin} file sizes and SHA256',flush=True)
    if file_sha(root/'uniprot_dict.json')!=manifest['required_sequence_sha256']:
        raise ValueError('Sequence dictionary differs from the one used for repaired embeddings')
    reports={}
    for mode in ('mean','distance'):
        reports[mode]=audit_mode(root,mode,int(manifest['window_radius_k']))
        print(f'[PASS] {mode}: all global/site/window/per_site lookups',flush=True)
    report={'status':'PASS','window_residues':2*int(manifest['window_radius_k'])+1,
            'encoders':reports,'export_manifest_sha256':file_sha(root/'corrected_export_manifest.json'),
            'shared_manifest_sha256':file_sha(root/'shared_assets_manifest.json')}
    json_write(root/'PACKAGE_READY.json',report)
    pending=root/'DOWNLOAD_PENDING.txt'
    if pending.exists():pending.unlink()
    print(f'[PACKAGE READY] {root}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    build=sub.add_parser('export')
    build.add_argument('--mean_dir',type=Path,required=True)
    build.add_argument('--distance_dir',type=Path,required=True)
    build.add_argument('--out_dir',type=Path,required=True)
    build.add_argument('--window_k',type=int,default=3)
    verify=sub.add_parser('verify')
    verify.add_argument('--package_dir',type=Path,required=True)
    args=p.parse_args()
    if args.command=='export':build_export(args.mean_dir,args.distance_dir,args.out_dir,args.window_k)
    else:verify_package(args.package_dir)


if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError,FileExistsError,KeyError) as exc:sys.exit(f'[ERROR] {exc}')
