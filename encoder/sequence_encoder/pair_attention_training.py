"""Frozen-Phase-1 DMS adaptation of global pooling; no task GO labels are used.

Cache ESM residue outputs once, then train the small pair pooler + global head.
Original mutation-site/window heads and backbone weights are not optimized.
"""
from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import random

import h5py
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import pair_attention_data as data
from pair_attention_pooling import PairAttentionPooler, ProjectionHead, PROTOCOL, read_pairs, pair_distances, pair_margin_loss

CACHE_PROTOCOL = 'contvar-frozen-dms-residues-first1022-v1'


def cache_dms(args, model_loader=None):
    if args.batch_size < 1:
        raise ValueError('Cache batch size must be positive')
    root = Path(args.cache_dir)
    records, sequences, audit = data.load_dms(args.triplet_json, args.split_json,
        args.reference_csv, args.proteins_csv, root/'audit')
    config = dict(protocol=CACHE_PROTOCOL, backbone_sha256=data.sha(args.backbone),
                  inputs=audit['input_sha256'], loader_sha256=audit['dms_loader_sha256'],
                  runtime_sha256=data.sha(Path(data.__file__)), max_seq_len=1022,
                  esm_loader_sha256=data.sha(data.HERE/'phase_0_go_pretrained/go_model.py'),
                  torch_version=str(torch.__version__),
                  residue_dtype='float32', inference_precision='float32_no_autocast')
    fingerprint = data.digest(config)
    manifest_path, h5path = root/'manifest.json', root/'residues.h5'
    if h5path.exists():
        if not args.resume:
            raise FileExistsError('DMS cache exists: use --resume for the identical inputs/checkpoint')
        with h5py.File(h5path, 'r') as h:
            if h.attrs.get('fingerprint') != fingerprint:
                raise ValueError('DMS residue cache provenance mismatch; use a different cache directory')
    elif manifest_path.exists():
        raise ValueError('Cache manifest exists but residues.h5 is missing')
    old_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if old_manifest and old_manifest.get('complete'):
        verify_cache(root)
        print(f'[CACHE READY] {root}; no ESM load needed', flush=True)
        return old_manifest
    device = data.choose_device(args.cuda)
    model, alphabet, ckpt = data.load_frozen_esm(args.backbone, device, loader=model_loader)
    dim = model.embed_dim
    ProjectionHead.from_state_dict(ckpt['global_head_state_dict'])
    if int(ckpt.get('esm_dim', dim)) != dim:
        raise ValueError('ESM checkpoint dimension mismatch')
    for key in ('local_head_state_dict', 'window_head_state_dict'):
        if key not in ckpt:
            raise ValueError(f'Expected the three-head phase1_win7_mean checkpoint; missing {key}')
    if ckpt.get('window_pool') != 'mean' or ckpt.get('window_k') != 3:
        raise ValueError('This experiment starts from phase1_win7_mean, k=3')
    heads = {k: ckpt[k] for k in ('global_head_state_dict', 'local_head_state_dict', 'window_head_state_dict')}
    torch.save(heads, root/'initial_heads.pt')
    dataset = dict(records=records, audit=audit, config=config)
    data.write_json(root/'dataset.json', dataset)
    manifest = dict(complete=False, protocol=CACHE_PROTOCOL, config=config, fingerprint=fingerprint,
                    embedding_dim=dim, esm_model_name=ckpt.get('esm_model_name', 'esm2_t33_650M_UR50D'))
    data.write_json(manifest_path, manifest)
    with h5py.File(h5path, 'a') as h:
        h.attrs.update(fingerprint=fingerprint, protocol=CACHE_PROTOCOL, complete=False, embedding_dim=dim)
        todo = []
        for key, seq in sequences.items():
            if key in h and h[key].attrs.get('complete', False):
                if h[key].shape != (len(seq), dim) or h[key].dtype != np.dtype('float32'):
                    raise ValueError(f'Invalid cached residue shape/dtype: {key}')
            else:
                todo.append((key, seq))
        todo.sort(key=lambda x: len(x[1]))
        print(f'[CACHE] {len(sequences):,} unique DMS prefixes; {len(todo):,} remaining; frozen ESM', flush=True)
        for start in range(0, len(todo), args.batch_size):
            chunk = todo[start:start+args.batch_size]
            outputs = data.encode_residues(model, alphabet, [s for _, s in chunk], device, args.batch_size)
            for (key, seq), value in zip(chunk, outputs):
                array = value.numpy().astype(np.float32)
                if key not in h:
                    ds = h.create_dataset(key, data=array, compression='lzf')
                else:
                    ds = h[key]
                    if ds.shape != array.shape:
                        raise ValueError('Incomplete cache shape mismatch; use a new cache directory')
                    ds[...] = array
                ds.attrs.update(complete=True, sequence_sha256=key, length=len(seq))
            h.flush()
            if start == 0 or (start // args.batch_size) % 50 == 0 or start+args.batch_size >= len(todo):
                print(f'[CACHE] {min(start+args.batch_size, len(todo)):,}/{len(todo):,}', flush=True)
        h.attrs['complete'] = True
    del model, ckpt
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    manifest['complete'] = True
    manifest['files'] = {name: dict(bytes=(root/name).stat().st_size, sha256=data.sha(root/name))
                         for name in ('dataset.json', 'initial_heads.pt', 'residues.h5')}
    data.write_json(manifest_path, manifest)
    verify_cache(root)
    print(f'[CACHE PASS] {root}', flush=True)
    return manifest


def verify_cache(root):
    root = Path(root)
    m = json.loads((root/'manifest.json').read_text())
    if m.get('protocol') != CACHE_PROTOCOL or not m.get('complete'):
        raise ValueError('DMS cache is incomplete or has a different protocol')
    for name, rec in m['files'].items():
        path = root/name
        print(f'[VERIFY CACHE] {name} ({rec["bytes"] / 1024**3:.2f} GiB)', flush=True)
        if not path.is_file() or path.stat().st_size != rec['bytes'] or data.sha(path) != rec['sha256']:
            raise ValueError(f'DMS cache changed: {name}')
    with h5py.File(root/'residues.h5', 'r') as h:
        if h.attrs.get('fingerprint') != m['fingerprint'] or not h.attrs.get('complete'):
            raise ValueError('DMS cache H5 provenance mismatch')
    return m


class CachedResidues:
    def __init__(self, handle):
        self.handle = handle

    @lru_cache(maxsize=64)
    def get(self, key):
        if key not in self.handle or not self.handle[key].attrs.get('complete'):
            raise ValueError(f'Missing/incomplete DMS sequence: {key}')
        x = self.handle[key][:]
        if not np.isfinite(x).all():
            raise ValueError('Non-finite residue cache')
        return x

    def read(self, records, pooler, device):
        return read_pairs(pooler, [self.get(r['wt_key']) for r in records],
                          [self.get(r['var_key']) for r in records], [r['positions'] for r in records], device)


def evaluate(pooler, head, reader, records, device, batch_size, margin):
    if pooler is not None:
        pooler.eval()
    head.eval()
    distances, raw_distances = [], []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            pair = reader.read(records[start:start+batch_size], pooler, device)
            distances.extend(pair_distances(head, *pair).cpu().tolist())
            raw_distances.extend(torch.linalg.vector_norm(pair[1]-pair[0], dim=-1).cpu().tolist())
    labels = [r['label'] for r in records]
    if len(set(labels)) < 2:
        raise ValueError('Validation requires both DMS classes')
    by_family = defaultdict(lambda: defaultdict(list))
    for r, d in zip(records, distances):
        by_family[r['family']][r['label']].append(d)
    losses, aucs = [], []
    for fam in by_family.values():
        if fam[0] and fam[1]:
            losses.append(float(np.maximum(np.array(fam[1])[:, None] - np.array(fam[0])[None] + margin, 0).mean()))
            aucs.append(float(roc_auc_score([1]*len(fam[1])+[0]*len(fam[0]), -np.array(fam[1]+fam[0]))))
    d = np.array(distances)
    y = np.array(labels)
    return dict(auroc_g=float(roc_auc_score(y, -d)), family_macro_auroc=float(np.mean(aucs)),
                raw_readout_auroc=float(roc_auc_score(y, -np.array(raw_distances))),
                val_loss_g=float(np.mean(losses)), d_pos_g=float(d[y == 1].mean()),
                d_neg_g=float(d[y == 0].mean()), records=len(records), families=len(by_family))


def training_config(args, cache):
    return dict(protocol=PROTOCOL, global_pooling=args.global_pooling,
                cache_fingerprint=cache['fingerprint'], cache_manifest_sha256=data.sha(Path(args.cache_dir)/'manifest.json'),
                backbone_sha256=cache['config']['backbone_sha256'], seed=args.seed,
                batch_size=args.batch_size, query_dim=args.query_dim, hidden_dim=args.hidden_dim,
                lr_pooler=args.lr_pooler, lr_head=args.lr_head, margin=args.margin,
                weight_decay=args.weight_decay, max_seq_len=1022,
                frozen_backbone=True, local_and_window_heads_updated=False,
                global_loss='relu(d(WT_pos,POS)-d(WT_neg,NEG)+margin)',
                selection='validation_auroc_then_lower_validation_margin_loss')


def save_adapter(path, pooler, head, config, cache, epoch, val, steps, optimizer=None, rng=None, best=None, patience=0):
    payload = dict(protocol=PROTOCOL, config=config, epoch=epoch, val_metrics=val,
                   optimization_steps=steps, embedding_dim=cache['embedding_dim'],
                   esm_model_name=cache['esm_model_name'], backbone_sha256=config['backbone_sha256'],
                   global_pooling=config['global_pooling'], pooler_config=pooler.config if pooler else None,
                   global_pooler_state_dict=pooler.state_dict() if pooler else None,
                   global_head_state_dict=head.state_dict(), frozen_backbone=True)
    if optimizer is not None:
        payload.update(optimizer=optimizer.state_dict(), python_random_state=rng.getstate(),
                       torch_random_state=torch.get_rng_state(), best=best, no_improvement=patience)
    path = Path(path)
    temp = path.with_name(path.name+'.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def train(args):
    cache = verify_cache(args.cache_dir)
    dataset = json.loads((Path(args.cache_dir)/'dataset.json').read_text())
    cfg = training_config(args, cache)
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError('Training output is nonempty; use --resume or a different --out_dir')
    out.mkdir(parents=True, exist_ok=True)
    if args.global_pooling not in ('pair_attention', 'mean'):
        raise ValueError('Unsupported global pooling')
    if min(args.epochs, args.batch_size) < 1 or args.patience < 0 or min(args.lr_pooler, args.lr_head, args.margin) <= 0:
        raise ValueError('Invalid training hyperparameters')
    device = data.choose_device(args.cuda)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    heads = data.load_checkpoint(Path(args.cache_dir)/'initial_heads.pt')
    head = ProjectionHead.from_state_dict(heads['global_head_state_dict']).to(device)
    pooler = PairAttentionPooler(cache['embedding_dim'], args.query_dim, args.hidden_dim).to(device) if args.global_pooling == 'pair_attention' else None
    groups = [{'params': head.parameters(), 'lr': args.lr_head}]
    if pooler is not None:
        groups.insert(0, {'params': pooler.parameters(), 'lr': args.lr_pooler})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    train_groups = defaultdict(lambda: defaultdict(list))
    val_records = [r for r in dataset['records'] if r['split'] == 'val']
    for r in dataset['records']:
        if r['split'] == 'train':
            train_groups[r['family']][r['label']].append(r)
    positives = [r for f in train_groups.values() if f[0] and f[1] for r in f[1]]
    if not positives:
        raise ValueError('No valid DMS training triplets')
    start_epoch, steps, no_improvement, best = 1, 0, 0, None
    if args.resume:
        state = data.load_checkpoint(out/'last.pt')
        if state['config'] != cfg:
            raise ValueError('Training resume provenance/hyperparameter mismatch')
        head.load_state_dict(state['global_head_state_dict'])
        if pooler:
            pooler.load_state_dict(state['global_pooler_state_dict'])
        optimizer.load_state_dict(state['optimizer'])
        rng.setstate(state['python_random_state'])
        torch.set_rng_state(state['torch_random_state'])
        start_epoch, steps = state['epoch']+1, state['optimization_steps']
        no_improvement, best = state['no_improvement'], tuple(state['best'])
    run = None
    section = 'PairAttention_Global' if pooler is not None else 'Mean_Global_Control'
    if not args.no_wandb:
        try:
            import wandb
        except ImportError as e:
            raise RuntimeError('Install wandb or pass --no_wandb') from e
        run = wandb.init(project=args.wandb_project, name=args.run_name or f'encoder-{args.global_pooling}-s{args.seed}',
                         config={**cfg, 'task':'DMS global readout adaptation; not GO-specific LOF/GOF training'})
    with h5py.File(Path(args.cache_dir)/'residues.h5', 'r') as h:
        reader = CachedResidues(h)
        if best is None:
            initial = evaluate(pooler, head, reader, val_records, device, args.batch_size, args.margin)
            best = (initial['auroc_g'], -initial['val_loss_g'])
            data.write_json(out/'initial_validation.json', initial)
            save_adapter(out/'best.pt', pooler, head, cfg, cache, 0, initial, 0)
            print(f'[INITIAL] val DMS AUROC={initial["auroc_g"]:.4f}; uniform pooling start', flush=True)
        for epoch in range(start_epoch, args.epochs+1):
            if pooler:
                pooler.train()
            head.train()
            order = list(range(len(positives)))
            rng.shuffle(order)
            loss_sum, dpos_sum, dneg_sum, n = 0., 0., 0., 0
            for start in range(0, len(order), args.batch_size):
                pos = [positives[i] for i in order[start:start+args.batch_size]]
                neg = [rng.choice(train_groups[r['family']][0]) for r in pos]
                optimizer.zero_grad(set_to_none=True)
                loss, dp, dn = pair_margin_loss(head, reader.read(pos, pooler, device), reader.read(neg, pooler, device), args.margin)
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite pooling loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']], 5., error_if_nonfinite=True)
                optimizer.step()
                steps += 1
                n += len(pos)
                loss_sum += float(loss.detach()) * len(pos)
                dpos_sum += float(dp.detach().sum())
                dneg_sum += float(dn.detach().sum())
            val = evaluate(pooler, head, reader, val_records, device, args.batch_size, args.margin)
            score = (val['auroc_g'], -val['val_loss_g'])
            improved = score > best
            best, no_improvement = (score, 0) if improved else (best, no_improvement+1)
            metrics = dict(epoch=epoch, train_margin_loss=loss_sum/n, train_d_pos=dpos_sum/n, train_d_neg=dneg_sum/n, **val)
            with (out/'history.jsonl').open('a') as f:
                f.write(json.dumps(metrics, allow_nan=False)+'\n')
            if improved:
                save_adapter(out/'best.pt', pooler, head, cfg, cache, epoch, val, steps)
            save_adapter(out/'last.pt', pooler, head, cfg, cache, epoch, val, steps, optimizer, rng, best, no_improvement)
            if run:
                run.log({f'{section}/epoch':epoch, f'{section}/Train/margin_loss':loss_sum/n,
                         **{f'{section}/Validation/{k}':v for k,v in val.items()}})
            print(f'[EPOCH {epoch}] loss={loss_sum/n:.4f}; val DMS AUROC={val["auroc_g"]:.4f}; best={best[0]:.4f}', flush=True)
            if args.patience > 0 and no_improvement >= args.patience:
                break
    selected = data.load_checkpoint(out/'best.pt')
    summary = dict(config=cfg, selected_epoch=selected['epoch'], selected_optimization_steps=selected['optimization_steps'],
                   selected_val=selected['val_metrics'], last_epoch=epoch if 'epoch' in locals() else start_epoch-1,
                   best_checkpoint=str(out/'best.pt'), backbone_frozen=True,
                   note='An epoch-0 winner means training did not improve validation over the initial mean readout.')
    last = data.load_checkpoint(out/'last.pt')
    summary.update(final_checkpoint=str(out/'last.pt'), final_epoch=last['epoch'],
                   final_val=last['val_metrics'], early_stopping_patience=args.patience,
                   export_default='last.pt; DMS-best is retained as a separate diagnostic candidate')
    data.write_json(out/'summary.json', summary)
    if run:
        run.summary[f'{section}/selected_epoch'] = selected['epoch']
        run.summary[f'{section}/best_val_dms_auroc'] = selected['val_metrics']['auroc_g']
        run.summary[f'{section}/final_epoch'] = last['epoch']
        run.summary[f'{section}/final_val_dms_auroc'] = last['val_metrics']['auroc_g']
        run.summary[f'{section}/early_stopping_patience'] = args.patience
        run.finish()
    print(f'[TRAIN DONE] {out / "best.pt"}; selected epoch={selected["epoch"]}', flush=True)
    return summary
