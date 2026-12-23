"""Resume serial campaigns and preserve the provenance of each run."""
import subprocess
import sys
from pathlib import Path
import study as s
import four

here = Path(__file__).resolve().parent
manifest = s.OUT/'comparison-freeze.json'


def check():
    frozen = four.snapshot()
    for p in [*here.glob('*.py'),here/'comparison.md',here.parent/'factorial.py']:
        if p.name not in ('analysis_p0.py','report.py'):
            frozen['sha256'][p.relative_to(s.PROJECT).as_posix()] = s.digest(p)
    if not manifest.exists():
        s.write(manifest,frozen)
    assert s.read(manifest)==frozen
    assert s.read(four.ROOT/'manifest.json')==four.snapshot()


if __name__=='__main__':
    check()
    for name in ['four','tools_pair','repair']:
        check()
        with (s.OUT/(name+'.log')).open('a',encoding='utf8') as log:
            subprocess.run([sys.executable,str(here/(name+'.py'))],input='y\n',text=True,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    check()
