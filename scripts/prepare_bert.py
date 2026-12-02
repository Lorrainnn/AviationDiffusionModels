"""Download BERT once on a networked login node, then run compute jobs offline."""
import argparse
from pathlib import Path
from transformers import BertModel, BertTokenizerFast

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='bert-base-uncased')
    p.add_argument('--output',type=Path,default=Path('pretrained/bert-base-uncased'))
    args=p.parse_args()
    tokenizer=BertTokenizerFast.from_pretrained(args.model,token=True)
    model=BertModel.from_pretrained(args.model,token=True)
    args.output.mkdir(parents=True,exist_ok=True)
    tokenizer.save_pretrained(args.output);model.save_pretrained(args.output)
    print('Offline BERT directory:',args.output)
