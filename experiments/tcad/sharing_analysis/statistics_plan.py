"""Paired inference over entire plans. Raw evidence is never rewritten."""
from pathlib import Path
from collections import Counter, defaultdict
import json, hashlib, sys, itertools
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import t as student

project=Path(__file__).resolve().parents[3]
root=project/'research/tcad-incremental-2026-12-20/results/sharing'
def read(f):
    return json.loads(f.read_text(encoding='utf-8-sig'))
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
spec=read(root/'manifest.json')
methods=spec['methods']
seed=20261225
def boot(x,groups=48,log=False):
    x=np.array(x,dtype=float)
    v=np.log(x) if log else x
    inv=np.exp if log else np.asarray
    z=v.reshape(groups,-1).mean(axis=1)
    idx=np.random.default_rng(seed).integers(groups,size=(10000,groups))
    b=inv(z[idx].mean(axis=1))
    return dict(mean=float(inv(v.mean())),median=float(np.median(x)),
        sd=float(x.std(ddof=1)),ci=np.quantile(b,[.025,.975]).tolist(),
        simultaneous=np.quantile(b,[.025/8,1-.025/8]).tolist())
def record(z,w):
    profiles=z['reference']
    runs=z['runs']
    assert set(runs)==set(methods) and all(not r['wrong'] and not r['summary'] for r in runs.values())
    assert len(profiles)==len(w['requests'])
    classes=z['classes']
    stage=classes['stage']
    costs=defaultdict(list)
    ids={}
    last={}
    gaps=[]
    for i,row in enumerate(stage):
        for u,k in row.items():
            obj=profiles[i][u]
            assert ids.setdefault(k,(u,obj['id']))==(u,obj['id'])
            costs[k].append(obj['seconds'])
            if k in last:gaps.append((i-last[k])/len(stage))
            last[k]=i
    n=sum(map(len,stage))
    total=sum(map(sum,costs.values()))
    assert n==runs['direct']['calls'] and len(costs)==runs['explicit']['calls']==runs['all']['calls']
    d=dict(template=w['template'],batch=z['batch'],family=w['family'],mode=w['mode'],order=w['order'],
        medium=w['medium'],n=n,requests=len(stage),total=total,
        decode=sum(p['predictions']['seconds'] for p in profiles)/total,
        sampling=sum(p['samples']['seconds'] for p in profiles)/total,
        gap=float(np.mean(gaps)) if gaps else 0,
        bytes=sum(p[u]['bytes'] for p,row in zip(profiles,stage) for u in row),
        shots=float(np.mean([c['shots'] for c in w['requests']])),
        changes=float(np.mean([sum(a[k]!=b[k] for k in a) for a,b in zip(w['requests'],w['requests'][1:])])),
        qubits=float(np.mean([p['qubits'] for p in profiles])),runs=runs)
    for m,rows in classes.items():
        links={}
        for i,row in enumerate(rows):
            for u,k in row.items():
                assert links.setdefault(k,stage[i][u])==stage[i][u]
        assert len(links)==runs['all' if m=='stage' else m]['calls']
        weight=sum(np.mean(costs[k]) for k in links.values())
        d[m]=dict(k=len(links),r=1-len(links)/n,weight=weight,rw=1-weight/total,
            counts={u:len({row[u] for row in rows if u in row}) for u in stage[0]})
    assert d['stage']['k']<=d['whole']['k'] and d['stage']['k']<=d['dataset']['k']
    return d
def describe(rows,full=False):
    n=sum(r['n'] for r in rows)
    t=sum(r['total'] for r in rows)
    a=dict(observations=len(rows),requests=sum(r['requests'] for r in rows),n=n,total=t)
    for m in ('whole','dataset','stage'):
        k=sum(r[m]['k'] for r in rows)
        weight=sum(r[m]['weight'] for r in rows)
        a[m]=dict(k=k,r=1-k/n,rw=1-weight/t,macro=np.mean([r[m]['r'] for r in rows]),
            weighted_macro=np.mean([r[m]['rw'] for r in rows]),strict=sum(r[m]['k']>r['stage']['k'] for r in rows),
            stages={u:sum(r[m]['counts'].get(u,0) for r in rows) for u in sorted(set().union(*(r[m]['counts'] for r in rows)))})
        assert sum(a[m]['stages'].values())==k
        if full:
            for metric in ['r','rw']:
                a[m][metric+'_stats']=boot([r[m][metric] for r in rows])
                a[m]['delta_'+metric]=boot([r['stage'][metric]-r[m][metric] for r in rows])
    a['times']={}
    for m in methods:
        keys='calls wall cpu outer compute codec io analysis plan policy writes payload disk summary'.split()
        g={k:sum(r['runs'][m].get(k,0) for r in rows) for k in keys}
        g['residual']=g['wall']-sum(g[k] for k in ('compute','codec','io','analysis','plan','policy'))
        g['maxdisk']=max(r['runs'][m]['disk'] for r in rows)
        g['peak_worker']=max(r['runs'][m]['process_peak'] for r in rows)
        q=np.array([r['runs']['qrest']['wall'] for r in rows])
        b=np.array([r['runs'][m]['wall'] for r in rows])
        x=q/b
        g.update(win=int(sum(x<1)),ratio=np.exp(np.log(x).mean()),median=np.median(x),
            quartiles=np.quantile(x,[.25,.75]).tolist(),saved=g['wall']-q.sum(),aggregate=q.sum()/g['wall'],
            above_1=int(sum(x>1)),coverage=(n-g['calls'])/(n-a['stage']['k']) if n>a['stage']['k'] else None)
        if full:
            g.update(timing=boot(x,log=True),victory=boot(x<1),delta_seconds=boot(b-q),
                outer_ratio=boot([r['runs']['qrest']['outer']/r['runs'][m]['outer'] for r in rows],log=True))
        a['times'][m]=g
    return a

def auxiliary():
    lock=read(root/'structure-lock.json')
    assert digest(Path(__file__).with_name('structure.py'))==lock['source']
    data=read(root/'structure-grid.json')
    assert len(data)==lock['size']==1152 and len({tuple(r['d'].values()) for r in data})==1152
    def combine(g):
        result={}
        for m in g[0]['results']:
            total=Counter()
            for r in g:total.update(r['results'][m])
            result[m]=dict(total,precision=total['valid']/total['hits'] if total['hits'] else None,
                recall=total['valid']/total['opportunities'],isolation=total['isolated']/(4*len(g)),cells=len(g))
        return result
    grid={'total':combine(data)}
    for k,levels in lock['dimensions'].items():
        grid[k]={str(v):combine([r for r in data if r['d'][k]==v]) for v in levels}
    batches=read(root.parent/'matched-p0/summary.json')['timing']['batches']
    names=sorted(batches[0]['conservative']['groups'])
    out={}
    for m in batches[0]:
        rows=[b[m]['groups'][g] for g in names for b in batches]
        q=[b['static_isolation']['groups'][g] for g in names for b in batches]
        x=[a['seconds']/r['seconds'] for a,r in zip(q,rows)]
        out[m]={k:sum(a[k] for a in rows) for k in rows[0]}
        out[m].update(wins=sum(z<1 for z in x),ratio=boot(x,8,True),split=boot(x,4,True),groups=names,ratios=x)
    return dict(grid=grid,paired=out)
def model(rows,extended=False):
    # Balanced Gaussian random-intercept REML. Template-clustered sandwich intervals.
    names=['intercept','weighted','decoder','weighted_decoder','logMB','file','logMB_file',
           'repeat','length','shuffled','gap','batch1','batch2']
    if extended:names+=['sampling','logshots','shots_decoder','order_gap','changes']
    def features(r):
        w,d,v,f=r['stage']['rw'],r['decode'],np.log(r['bytes']/1e6),int(r['medium']=='file')
        return [1,w,d,w*d,v,f,v*f,r['whole']['r'],r['requests'],int(r['order']=='shuffled'),
                r['gap'],int(r['batch']==1),int(r['batch']==2)]+([r['sampling'],np.log(r['shots']),np.log(r['shots'])*d,
                r['gap']*(r['order']=='shuffled'),r['changes']] if extended else [])
    X=np.array([features(r) for r in rows])
    y=np.log([r['runs']['qrest']['wall']/r['runs']['direct']['wall'] for r in rows])
    fam=np.array([r['family'] for r in rows])
    def fit(x,y):
        size=6
        n,p=x.shape
        assert np.linalg.matrix_rank(x)==p
        def whiten(a,lam):
            avg=np.repeat(a.reshape((n//size,size)+a.shape[1:]).mean(axis=1),size,axis=0)
            return a+((1+size*lam)**(-.5)-1)*avg
        def objective(lam,get=False):
            u,v=whiten(x,lam),whiten(y,lam)
            b=np.linalg.lstsq(u,v,rcond=None)[0]
            e=v-u@b
            if get:return u,e,b
            return n/size*np.log1p(size*lam)+np.linalg.slogdet(u.T@u)[1]+(n-p)*np.log(e@e/(n-p))
        sol=minimize_scalar(lambda z:objective(np.exp(z)),bounds=(-24,24),method='bounded')
        lam=np.exp(sol.x) if sol.fun<objective(0) else 0.
        u,e,b=objective(lam,True)
        scores=(u*e[:,None]).reshape(-1,size,p).sum(axis=1)
        h=np.linalg.inv(u.T@u)
        cov=h@scores.T@scores@h*len(scores)/(len(scores)-1)*(n-1)/(n-p)
        return b,cov,lam/(1+lam)
    b,cov,icc=fit(X,y)
    def contrast(**terms):
        l=np.array([terms.get(k,0.) for k in names])
        est=l@b
        half=student.ppf(.975,len(rows)//6-1)*np.sqrt(l@cov@l)
        return dict(beta=est,ci=[est-half,est+half],factor=np.exp(est),fc=np.exp([est-half,est+half]).tolist())
    effects={}
    for quantile in [.25,.5,.75]:
        dec=np.quantile(X[:,2],quantile)
        effects[str(quantile)]=dict(share=dec,**contrast(weighted=.1,weighted_decoder=.1*dec))
    for f in (0,1):
        effects[['ram','file'][f]]=contrast(logMB=np.log(2),logMB_file=f*np.log(2))
    cv={}
    for family in sorted(set(fam)):
        mask=fam!=family
        train=fit(X[mask],y[mask])[0]
        cv[family]=dict(mae=np.mean(abs(y[~mask]-X[~mask]@train)),
            null=np.mean(abs(y[~mask]-y[mask].mean())))
    return dict(coefficients={k:contrast(**{k:1}) for k in names},effects=effects,
        cv=cv,icc=icc,condition=np.linalg.cond(X),mae=np.mean(abs(y-X@b)),
        cv_mean={k:np.mean([v[k] for v in cv.values()]) for k in ('mae','null')})
def summarize(preview=False):
    assert all(digest(project/p)==h for p,h in spec['source'].items())
    assert not list((root/'exceptions').glob('*.json'))
    paths=sorted((root/'runs').glob('*.json'))
    if not preview:assert len(paths)==288
    rows=[]
    for path in paths:
        z=read(path)
        assert path.stem==f"{z['batch']}-{z['id']:03}"
        if preview and z['batch']!=0:continue
        rows.append(record(z,spec['rows'][z['id']]))
    rows.sort(key=lambda r:(r['template'],r['medium'],r['batch']))
    assert len(rows)==(96 if preview else 288)
    assert all(r['template']==i//(2 if preview else 6) for i,r in enumerate(rows))
    result=dict(overall=describe(rows,True),unique=describe([r for r in rows if r['whole']['r']==0]),**auxiliary())
    for field in ('family','mode','medium','order','batch'):
        result[field]={str(v):describe([r for r in rows if r[field]==v]) for v in sorted({r[field] for r in rows})}
    if not preview:
        for key in ('medium','family','mode'):
            for group,d in result[key].items():
                sub=[r for r in rows if r[key]==group]
                num=len({r['template'] for r in sub})
                for m in methods:
                    d['times'][m]['timing']=boot([r['runs']['qrest']['wall']/r['runs'][m]['wall'] for r in sub],num,True)
        assert {(r['template'],r['medium'],r['batch']) for r in rows}==set(itertools.product(range(48),('ram','file'),range(3)))
        result['model']=model(rows)
        result['sensitivity']=model(rows,True)
        result['source']={str(p.relative_to(project)):digest(p) for p in paths+[root/'manifest.json',
            root/'structure-grid.json',root/'structure-lock.json',root.parent/'matched-p0/summary.json',Path(__file__).resolve()]}
        for path,data in [('statistics',result),('paired-records',rows)]:
            (root/(path+'.json')).write_text(json.dumps(data,allow_nan=False,indent=2),encoding='utf8')
    for k,v in result['overall']['times'].items():
        print(k,'GM %.3f, total %.2f, calls %d, wins %d'%(v['ratio'],v['wall'],v['calls'],v['win']))
    print('grid',result['grid']['total']['static'])
    print('paired',result['paired']['conservative']['ratio'])
    if not preview:print(result['model']['effects'],result['model']['cv'])
    return result
if __name__=='__main__':summarize('--preview' in sys.argv)

