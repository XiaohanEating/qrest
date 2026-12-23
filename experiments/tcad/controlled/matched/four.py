"""Four-way cold sequences. Reuse the original three-way worker unchanged."""
import os
import subprocess
import sys
from pathlib import Path
from time import time
import psutil
import study as s
import sequence_variants as seq

HERE = Path(__file__).resolve()
METHODS = {'conservative': (False, False), **seq.VARIANTS}
ROOT = s.OUT / 'sequences'


def snapshot():
    data = s.freeze(HERE)
    for p in (Path(seq.__file__), HERE.with_suffix('.md'), s.ROOT/'results/unified-environment/pip-freeze-conda.txt'):
        data['sha256'][p.relative_to(s.PROJECT).as_posix()] = s.digest(p)
    return dict(**data, methods=list(METHODS), offsets=[0,1,2])


def run():
    frozen = ROOT/'manifest.json'
    if not frozen.exists():
        s.write(frozen, snapshot())
    for b in range(3):
        for i, (group, _, _) in enumerate(s.groups()):
            order = list(METHODS)
            k = (b+i) % 4
            for method in order[k:] + order[:k]:
                if snapshot() != s.read(frozen):
                    raise RuntimeError('Frozen input changed')
                target = ROOT/str(b)/method/(group+'.json')
                if target.exists():
                    continue
                before = time()
                cpu = psutil.cpu_percent(interval=.2)
                rc = subprocess.call([sys.executable,str(HERE),str(b),group,method])
                with (ROOT/'runs.tsv').open('a') as f:
                    print(b,group,method,before,time(),cpu,rc,sep='\t',file=f)
                if rc:
                    raise SystemExit(rc)


if __name__ == '__main__':
    if len(sys.argv)==1:
        run()
    else:
        batch, group, method = sys.argv[1:]
        seq.OUT = ROOT/batch
        seq.VARIANTS = METHODS
        seq.worker(group,method)
