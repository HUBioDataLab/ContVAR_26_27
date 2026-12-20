#!/usr/bin/env python3
"""Create a new standalone server bundle; no weights, embeddings or virtualenvs."""
import argparse
import json
from pathlib import Path
import shutil
from hashlib import sha256

FILES = [
    'lora_esm.py', 'encoder_stage_comparison.py', 'run_lora_stages_server.sh',
    'LORA_STAGE_COMPARISON.md', 'lora_requirements.txt',
    'first1022_pipeline.py', 'paired_embeddings.py', 'extract_multiscale_embeddings.py',
    'pair_attention_data.py',  # Strict DMS audit helpers only; no attention pooling is imported/trained.
    'phase_0_go_pretrained/go_model.py',
    'phase_1_dms_fine_tuning/dms_data.py', 'phase_1_dms_fine_tuning/phase1_dms_backbone_finetune.py',
    'phase_2_decoder/config.py',
    'triplet_data.json', 'dms_protein_split.json',
    '0_DMS_substitutions_reference_file.csv', 'proteins_2.csv',
]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out_dir',type=Path,required=True)
    a=p.parse_args();src=Path(__file__).resolve().parent;dst=a.out_dir.resolve()
    if dst.exists(): raise FileExistsError('Use a new bundle directory')
    for name in FILES:
        if not (src/name).is_file(): raise FileNotFoundError(src/name)
    dst.mkdir(parents=True)
    checks={}
    for name in FILES:
        target=dst/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src/name,target)
        checks[name]=sha256(target.read_bytes()).hexdigest()
        assert checks[name]==sha256((src/name).read_bytes()).hexdigest()
    (dst/'code_manifest.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(f'[BUNDLE READY] {dst}: {len(FILES)} files; no encoder training started')


if __name__=='__main__': main()
