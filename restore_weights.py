"""Verify downloaded Fold01 assets and reassemble a checkpoint when needed."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'models' / 'MODEL_WEIGHTS_MANIFEST.json'


def copy_and_check(source, record, output=None):
    digest = hashlib.sha256()
    received = 0
    with source.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
            received += len(block)
            if output is not None:
                output.write(block)
    if received != record['bytes'] or digest.hexdigest() != record['sha256']:
        raise ValueError(f'Checksum or file size mismatch: {source.name}')


def restore(directory, checkpoint):
    target = directory / checkpoint['filename']
    if target.exists() or not checkpoint.get('asset_parts'):
        copy_and_check(target, checkpoint)
        return target

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
            temporary = Path(output.name)
            for part in checkpoint['asset_parts']:
                copy_and_check(directory / part['filename'], part, output)
        copy_and_check(temporary, checkpoint)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def main():
    info = json.loads(MANIFEST.read_text())
    checkpoints = {item['filename']: item for item in info}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='*', metavar='CHECKPOINT')
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'models')
    args = parser.parse_args()
    for name in args.checkpoints or checkpoints:
        if name not in checkpoints:
            parser.error(f'Unknown checkpoint: {name}')
        try:
            path = restore(args.model_dir, checkpoints[name])
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f'Verified {path.name}')


if __name__ == '__main__':
    main()
