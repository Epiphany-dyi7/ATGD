"""Recover indexed historical sources from an author's local ZIP for comparison."""
import argparse
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prefix', default='', help='optional original path prefix from the inventory')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = args.out.resolve()
    if target.is_relative_to(root):
        parser.error('Choose a fresh directory outside the release.')
    with (root/'docs/source-inventory.csv').open(encoding='utf8') as f:
        selected = [row for row in csv.DictReader(f) if row['disposition'] == 'historical'
                    and row['original'].startswith(args.prefix)]
    if not selected:
        parser.error('No matching historical files.')
    files = {}
    with ZipFile(args.archive) as archive:
        for row in selected:
            name = row['original']
            dest = (target/name).resolve()
            if not dest.is_relative_to(target) or dest in files:
                raise ValueError(name)
            payload = archive.read('atgd/'+name)
            if hashlib.sha256(payload).hexdigest() != row['sha256']:
                raise ValueError(f'Unexpected input {name}')
            files[dest] = payload
    target.mkdir(parents=True, exist_ok=False)
    for dest, payload in files.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
    print(f'Restored {len(files)} historical files to {target}')


if __name__ == '__main__':
    main()
