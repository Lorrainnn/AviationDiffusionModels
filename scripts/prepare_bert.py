"""Download BERT once on a networked login node, then run compute jobs offline."""
import argparse
from pathlib import Path
from transformers import BertModel, BertTokenizerFast
from huggingface_hub import HfApi
import hashlib
import json

MODEL = 'google-bert/bert-base-uncased'
REVISION = '86b5e0934494bd15c9632b12f734a8a67f723594'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default=MODEL)
    p.add_argument('--revision',default=REVISION)
    p.add_argument('--output',type=Path,default=Path('pretrained/bert-base-uncased'))
    args=p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use an empty output directory for pinned BERT assets')
    resolved=HfApi(token=True).model_info(args.model,revision=args.revision).sha
    tokenizer=BertTokenizerFast.from_pretrained(args.model,revision=resolved,token=True)
    model=BertModel.from_pretrained(args.model,revision=resolved,token=True)
    args.output.mkdir(parents=True,exist_ok=True)
    tokenizer.save_pretrained(args.output);model.save_pretrained(args.output)
    files={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(args.output.iterdir()) if path.is_file()}
    (args.output/'asset_manifest.json').write_text(json.dumps(dict(model=args.model,revision=resolved,files=files),indent=2))
    print('Offline BERT directory:',args.output)
