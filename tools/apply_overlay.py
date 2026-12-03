"""Apply the source integration to an explicitly supplied MNN working copy."""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mnn-source', type=Path, required=True)
    p.add_argument('--apply', action='store_true', help='Write files; otherwise inspect only')
    args = p.parse_args()
    target = args.mnn_source.resolve()
    if not (target / 'include/MNN/MNNDefine.h').is_file():
        p.error('Expected a separate MNN source checkout')
    if not (target / 'source/backend/hexagon/htp-ops-lib/CMakeLists.txt').is_file():
        p.error('This MNN tree has no compatible Hexagon backend; see runtime/README.md')
    manifest = json.loads((ROOT / 'runtime/overlay-manifest.json').read_text())
    for entry in manifest['files']:
        rel = Path(entry['path'])
        src = ROOT / 'runtime/overlay' / rel
        if args.apply:
            (target / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target / rel)
    print(json.dumps({'files': len(manifest['files']), 'applied': args.apply}))

if __name__ == '__main__':
    main()
