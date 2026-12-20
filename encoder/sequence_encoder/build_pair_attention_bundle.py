#!/usr/bin/env python3
"""Copy the runtime code + existing DMS inputs into a NEW portable server bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
FILES = [
    'pair_attention_pooling.py', 'pair_attention_data.py', 'pair_attention_training.py',
    'pair_attention_export.py', 'pair_attention_encoder.py', 'run_pair_attention_server.sh',
    'pair_attention_requirements.txt', 'PAIR_ATTENTION_POOLING.md',
    'phase_1_dms_fine_tuning/dms_data.py', 'phase_0_go_pretrained/go_model.py',
    'extract_multiscale_embeddings.py', 'paired_embeddings.py', 'first1022_pipeline.py',
    'phase_2_decoder/__init__.py', 'phase_2_decoder/config.py',
    'triplet_data.json', 'dms_protein_split.json', '0_DMS_substitutions_reference_file.csv', 'proteins_2.csv',
]


def build(destination):
    destination = Path(destination).resolve()
    if destination.exists() or destination == HERE or HERE in destination.parents:
        raise FileExistsError('Bundle must be a NEW directory outside the source encoder directory')
    for rel in FILES:
        if not (HERE/rel).is_file():
            raise FileNotFoundError(HERE/rel)
    destination.mkdir(parents=True)
    records = {}
    for rel in FILES:
        dst = destination/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE/rel, dst)
        expected = hashlib.sha256((HERE/rel).read_bytes()).hexdigest()
        if hashlib.sha256(dst.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Bundle copy changed: {rel}')
        records[rel] = dict(bytes=dst.stat().st_size, sha256=expected)
    (destination/'bundle_manifest.json').write_text(json.dumps(dict(
        purpose='Sequence encoder alternative-3 global pooling; no embeddings/checkpoints included',
        source=str(HERE), files=records), indent=2)+'\n')
    print(f'[BUNDLE READY] {destination}: {len(FILES)} files; {sum(v["bytes"] for v in records.values())/1024**2:.2f} MiB')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', required=True)
    build(parser.parse_args().out_dir)
