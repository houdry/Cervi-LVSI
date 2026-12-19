import hashlib
import sys
from pathlib import Path
import numpy as np; np.int = getattr(np, "int", int)

source = Path(sys.argv[1]).resolve()
source_bytes = source.read_bytes()
expected = 'dafc4c116077e699e243b4cb8fc7623d2f36629a586df54d7baa2453336dd0f9'
assert hashlib.sha256(source_bytes).hexdigest() == expected
needle = b'cudnn.benchmark = True'
assert source_bytes.count(needle) == 1
amp_default = b'    fp16            = False'
assert source_bytes.count(amp_default) == 1
configured = source_bytes.replace(needle, b'cudnn.benchmark = False', 1)
configured = configured.replace(amp_default, b'    fp16            = True', 1)
code = compile(configured, str(source), 'exec')
sys.path.insert(0, str(source.parent))
print('RUNTIME_OVERRIDE original DP fp16=True cudnn.benchmark=False', flush=True)
exec(code, {'__name__': '__main__', '__file__': str(source)})
