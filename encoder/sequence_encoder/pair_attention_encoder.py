#!/usr/bin/env python3
"""CLI: audit -> cache -> train -> extract -> export -> verify.

This is an opt-in sequence-encoder experiment. Legacy mean extraction is unchanged.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import pair_attention_data as data
import pair_attention_training as training
from pair_attention_pooling import ProjectionHead

HERE = Path(__file__).resolve().parent


def dms_arguments(p):
    for key, filename in (('triplet_json', 'triplet_data.json'), ('split_json', 'dms_protein_split.json'),
                          ('reference_csv', '0_DMS_substitutions_reference_file.csv'), ('proteins_csv', 'proteins_2.csv')):
        p.add_argument('--'+key, default=str(HERE/filename))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('audit', help='Check DMS splits, Phase-1 head and base-package provenance without loading ESM')
    dms_arguments(a)
    a.add_argument('--backbone', required=True)
    a.add_argument('--base_package', required=True)
    a.add_argument('--report_dir', required=True)
    c = sub.add_parser('cache', help='Run frozen ESM on DMS train/validation prefixes once')
    dms_arguments(c)
    c.add_argument('--backbone', required=True)
    c.add_argument('--cache_dir', required=True)
    c.add_argument('--batch_size', type=int, default=4)
    c.add_argument('--cuda', default='auto')
    c.add_argument('--resume', action='store_true')
    t = sub.add_parser('train', help='Train pair-conditioned pooling + the existing global projection head')
    t.add_argument('--cache_dir', required=True)
    t.add_argument('--out_dir', required=True)
    t.add_argument('--global_pooling', choices=['pair_attention', 'mean'], default='mean',
                   help='Mean pooling by default; pair_attention is an explicit experimental option')
    t.add_argument('--query_dim', type=int, default=128)
    t.add_argument('--hidden_dim', type=int, default=256)
    t.add_argument('--lr_pooler', type=float, default=1e-4)
    t.add_argument('--lr_head', type=float, default=1e-4)
    t.add_argument('--weight_decay', type=float, default=0.01)
    t.add_argument('--margin', type=float, default=0.3)
    t.add_argument('--epochs', type=int, default=20)
    t.add_argument('--patience', type=int, default=0,
                   help='0 disables DMS-validation early stopping; positive values enable it')
    t.add_argument('--batch_size', type=int, default=32)
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--cuda', default='auto')
    t.add_argument('--resume', action='store_true')
    t.add_argument('--no_wandb', action='store_true')
    t.add_argument('--wandb_project', default='contvar-encoder-pooling')
    t.add_argument('--run_name', default=None)
    e = sub.add_parser('extract', help='Re-extract global readouts for every complete First1022 genotype')
    e.add_argument('--base_package', required=True)
    e.add_argument('--backbone', required=True)
    e.add_argument('--adapter', required=True)
    e.add_argument('--work_dir', required=True)
    e.add_argument('--batch_size', type=int, default=4)
    e.add_argument('--cuda', default='auto')
    e.add_argument('--resume', action='store_true')
    x = sub.add_parser('export', help='Create a new share package; copy site/window features unchanged')
    x.add_argument('--base_package', required=True)
    x.add_argument('--adapter', required=True)
    x.add_argument('--work_dir', required=True)
    x.add_argument('--package_out', required=True)
    v = sub.add_parser('verify', help='Validate all output checksums, lookups, shapes, masks and multisite arrays')
    v.add_argument('--package_out', required=True)
    return p


def audit(args):
    from pair_attention_export import read_source, build_pairs
    _, _, report = data.load_dms(args.triplet_json, args.split_json, args.reference_csv, args.proteins_csv, args.report_dir)
    ckpt = data.load_checkpoint(args.backbone)
    head = ProjectionHead.from_state_dict(ckpt['global_head_state_dict'])
    if ckpt.get('window_pool') != 'mean' or ckpt.get('window_k') != 3 or 'window_head_state_dict' not in ckpt:
        raise ValueError('Use the existing three-head phase1_win7_mean checkpoint')
    backbone_sha = data.sha(args.backbone)
    tables, sequences, _, _ = read_source(args.base_package, backbone_sha)
    pairs, _ = build_pairs(tables, sequences)
    result = dict(status='PASS', dms=report, source_checkpoint_sha256=backbone_sha,
                  global_projection_head=str(head), genotype_pairs=len(pairs),
                  prepared_rows={k:len(v) for k,v in tables.items()},
                  plan='frozen ESM; train pair-conditioned pooling + global head; preserve site/window features')
    data.write_json(Path(args.report_dir)/'audit_summary.json', result)
    print(f'[AUDIT PASS] {len(pairs):,} First1022 pairs; {report["train_families"]} DMS train families; '
          f'{len(report["val_families"])} DMS validation families', flush=True)
    for warning in report['warnings']:
        print('[NOTE]', warning, flush=True)
    return result


def main():
    args = parser().parse_args()
    if args.command == 'audit':
        audit(args)
    elif args.command == 'cache':
        training.cache_dms(args)
    elif args.command == 'train':
        training.train(args)
    else:
        import pair_attention_export as export
        if args.command == 'extract':
            export.extract(args)
        elif args.command == 'export':
            export.export_package(args)
        elif args.command == 'verify':
            export.verify_package(args.package_out)


if __name__ == '__main__':
    main()
