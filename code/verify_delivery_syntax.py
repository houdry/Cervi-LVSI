"""Check all Python source files without imports, GPU access, or bytecode output."""
from pathlib import Path
import ast

code = Path(__file__).resolve().parent
required = ('HUA-Seg/train.py', 'Cervi-LVSI/train_segformer_segcls_lvsi.py',
            'source_overlay/train_segformer_segcls_lvsi_probe.py', 'scripts/evaluate_packaged.py')
for name in required:
    if not (code / name).is_file():
        raise SystemExit('Missing: ' + name)
files = sorted(code.rglob('*.py'))
for path in files:
    ast.parse(path.read_bytes(), filename=str(path))
    compile(path.read_bytes(), str(path), 'exec')
print(f'Python syntax OK: {len(files)} files')
