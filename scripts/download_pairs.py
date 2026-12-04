"""Download only selected original pairs shards using the caller's HF credentials."""
import argparse
import json
from pathlib import Path
import sys
import hashlib

from huggingface_hub import HfApi, hf_hub_download

def sha256(path):
    with open(path,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

DATASET = 'atc-labelfree/liveatc-adsb-pairs-july2026'
REVISION = '6d79e0fe2cf0c7f09d72926db35ba878648f7769'


def select_shards(spec):
    if spec == 'all':
        return list(range(23))
    selected = set()
    try:
        for part in spec.split(','):
            bounds = part.split('-')
            if len(bounds) == 1:
                selected.add(int(part))
            elif len(bounds) == 2 and int(bounds[0]) <= int(bounds[1]):
                selected.update(range(int(bounds[0]), int(bounds[1]) + 1))
            else:
                raise ValueError
    except ValueError:
        raise ValueError('Use all, 0, 0,2,4 or 0-22') from None
    if not selected or not selected.issubset(range(23)):
        raise ValueError('Shard indices must be between 0 and 22')
    return sorted(selected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shards', default='0')
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--check-auth', action='store_true', help='Check access without downloading data')
    args = p.parse_args()
    selected = select_shards(args.shards)
    info = HfApi(token=True).dataset_info(DATASET, revision=REVISION, files_metadata=True)
    available = {f.rfilename: f for f in info.siblings}
    names = [f'pairs/train-{i:05d}-of-00023.parquet' for i in selected]
    if any(name not in available for name in names):
        raise ValueError('Pinned dataset is missing a selected pairs shard')
    if args.check_auth:
        print(json.dumps(dict(access='verified', dataset=DATASET, revision=info.sha, selected=names)))
        return
    destination = args.directory / REVISION
    destination.mkdir(parents=True, exist_ok=True)
    files = []
    for name in names:
        path = Path(hf_hub_download(repo_id=DATASET, repo_type='dataset', filename=name,
                                   revision=REVISION, token=True, local_dir=destination))
        digest = sha256(path)
        # The LFS object ID is the SHA256 of the downloaded contents.
        lfs = available[name].lfs
        expected = getattr(lfs, 'sha256', None) if lfs is not None else None
        if expected and digest != expected:
            raise ValueError(f'Source checksum mismatch: {name}')
        files.append(dict(file=name, sha256=digest, size=path.stat().st_size))
    manifest = dict(dataset_id=DATASET, dataset_revision=info.sha, files=files)
    (destination / 'raw_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(directory=str(destination), downloaded=names), indent=2))


if __name__ == '__main__':
    main()
