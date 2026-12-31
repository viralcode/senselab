"""Restore browser tensors from the included compact Python model."""
import numpy as np
from pathlib import Path
out=Path('web/model')
with np.load('speech-model.npz') as a:
    for i,v in enumerate(np.array_split(a['K'],4)):v.astype('<f4').tofile(out/f'keys{i}.bin')
    for k in ('Z','B','C'):a[k].astype('<f4').tofile(out/f'{k}.bin')
