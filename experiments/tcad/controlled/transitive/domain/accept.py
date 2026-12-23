"""Independent integrity check of evidence and report links."""
from pathlib import Path
import datetime
import re
import statistics as st
import study as s
import verify_domain as domain
from score import collect
import repair
import unseen

z=s.OUT
code=Path(__file__).resolve().parents[1]
lock=s.read(z/'lock.json')
assert all(s.digest(s.PROJECT/k)==v for k,v in lock['sha256'].items())
for row in s.read(z/'holdout-lock.json'):
    assert s.digest(code/Path(row['Path']).name)==row['Hash'].lower()
summary=s.read(z/'scores.json')
assert collect('regression',repair.cases())==summary['regression']
assert collect('holdout',unseen.cases())==summary['holdout']
assert s.read(z/'domain-summary.json')==dict(science=domain.science(),routing=domain.routing(),families=domain.families())
ratios=[]
folders=set()
for split in ['regression','holdout']:
    for p in (z/split).glob('*/*.json'):
        d=s.read(p)
        assert d['folder'] not in folders
        folders.add(d['folder'])
        for m,pair in d['runs'].items():
            assert len(pair)==2 and pair[0]['hashes']==d['refs'][0]['hashes']
            assert pair[1]['size']>0 and (z/'stores'/d['folder']/m).is_dir()
            assert all(v['seconds']>0 and v['shots']==d['refs'][i]['shots'] for i,v in enumerate(pair))
        if split=='regression':
            old=s.read(s.ROOT/'results/matched-p0/repair'/d['kind']/p.name)
            assert old['reference']==d['refs'][1]['hashes']
            assert old['runs']['full']['final']==d['runs']['current'][1]['hashes']
            assert old['old']==d['old'] and old['new']==d['new']
            ratios.append(sum(v['seconds'] for v in d['runs']['full'])/sum(v['seconds'] for v in d['runs']['mandala']))
report=s.ROOT/'controlled/final-report.md'
out=z/'verification.json'
links=re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf8'))
for url in links:
    if not url.startswith('http'):
        p=(report.parent/url).resolve()
        assert p.exists() or p==out,url
assert '76 passed' in (z/'tests.log').read_text(encoding='utf8')
paths=[report,s.ROOT/'results/scale-storage/paired.json',*code.rglob('*.py'),*code.glob('*.md'),*z.glob('*.log'),*z.glob('*.json')]
for category in ('regression','holdout','science','routing','recheck','families'):
    paths.extend((z/category).rglob('*.json'))
hashes={p.relative_to(s.PROJECT).as_posix():s.digest(p) for p in paths if p!=out}
record=dict(folders=len(folders),files=len(hashes),links=len(links),tests=76,
    evaluations=504*5+310*4,full_over_mandala=dict(gm=st.geometric_mean(ratios),minimum=min(ratios),
    maximum=max(ratios),faster=sum(x<1 for x in ratios)),sha256=hashes)
if not out.exists():
    s.write(out,dict(verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**record))
saved=s.read(out)
print(saved.pop('verified_utc'),record['folders'],record['files'],record['links'],record['full_over_mandala'])
assert saved==record
