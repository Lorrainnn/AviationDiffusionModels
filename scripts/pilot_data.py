"""Download or upload only the processed Pilot bundle using local HF authentication."""
import argparse
import json
from pathlib import Path
import sys
from huggingface_hub import HfApi, snapshot_download
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from Data.prepare_atc_adsb_pilot import sha256

FILES=['pilot.nc','transcripts.jsonl','sample_manifest.csv','metadata.json','README.md']

def verify(folder):
    metadata=json.loads((folder/'metadata.json').read_text())
    for name in FILES:
        if not (folder/name).is_file():raise ValueError(f'Missing bundle file: {name}')
    for name,expected in metadata['files'].items():
        if name not in FILES or sha256(folder/name)!=expected:raise ValueError(f'Invalid checksum: {name}')
    return metadata


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['download','upload','verify'])
    p.add_argument('--repo-id');p.add_argument('--revision',default='main')
    p.add_argument('--directory',type=Path,default=Path('data/processed/atc_adsb_pilot_v1'))
    args=p.parse_args()
    if args.action!='verify' and not args.repo_id:p.error('--repo-id is required')
    if args.action=='download':
        snapshot_download(repo_id=args.repo_id,repo_type='dataset',token=True,revision=args.revision,
                          local_dir=args.directory,allow_patterns=FILES)
    if args.action=='upload':
        verify(args.directory)
        api=HfApi(token=True)
        api.create_repo(repo_id=args.repo_id,repo_type='dataset',private=True,exist_ok=True)
        if not api.repo_info(args.repo_id,repo_type='dataset').private:
            raise ValueError('Refusing to upload this bundle to a public repository')
        result=api.upload_folder(repo_id=args.repo_id,repo_type='dataset',folder_path=args.directory,
                                 allow_patterns=FILES,commit_message='Upload shared A/B/C Pilot dataset')
        print('Dataset commit:',result.oid)
    metadata=verify(args.directory)
    print(json.dumps(dict(windows=metadata['windows'],splits=metadata['split_rows'],checksums='verified'),indent=2))


if __name__=='__main__':main()
