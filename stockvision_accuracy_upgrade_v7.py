"""Adaptive quarterly replay. Requires existing V5, V6 and quality scripts.
Previously inspected history, not independent. Original data unchanged.
"""
import argparse, json, hashlib
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
import stockvision_quality_pipeline as q
import stockvision_accuracy_upgrade_v5 as v5
import stockvision_accuracy_upgrade_v6 as v6
START=pd.Timestamp('2021-01-01')
AUDIT=pd.Timestamp('2023-03-21')

def choose(history,a,names):
    if not history:return 'tech3',.5,0.
    z=pd.concat(history,ignore_index=True)
    z=z[(z.date>=a-pd.DateOffset(years=1))&(z.end<a)&z.actual.notna()]
    if len(z)<300 or z.actual.nunique()<2:return 'tech3',.5,0.
    best=None
    for n in names:
        x=z.dropna(subset=[n]); y=x.actual.astype(int); p=x[n]
        if len(x)<300 or y.nunique()<2:continue
        for t in np.linspace(.35,.65,13):
            k=(balanced_accuracy_score(y,p>=t),-abs(t-.5))
            if best is None or k>best[0]:best=(k,n,float(t))
    if best is None:return 'tech3',.5,0.
    _,n,t=best;return n,t,float(np.quantile(abs(z[n].dropna()-t),.30))

def metrics(d,mask,denom):
    x=d[mask&d.actual.notna()]; n=len(x); y=x.actual.astype(bool); p=x.pred.astype(bool)
    return dict(n=n,accuracy=(y==p).mean() if n else np.nan,ba=balanced_accuracy_score(y,p) if y.nunique()==2 else np.nan,majority=max(y.mean(),1-y.mean()) if n else np.nan,past_majority_accuracy=(y==x.past_majority).mean() if n else np.nan,momentum_accuracy=(y==x.momentum).mean() if n else np.nan,coverage=n/max(1,int(d.actual.notna().sum())),origin_coverage=n/max(1,denom),up_coverage=int(y.sum())/max(1,int(d.actual.eq(1).sum())),non_up_coverage=int((~y).sum())/max(1,int(d.actual.eq(0).sum())))

def run(f,cols,h,out):
    y,end,clean=f'y_{h}',f'end_{h}',f'clean_{h}'
    specs={'tech1':(1,'logistic5','base'),'tech2':(2,'logistic5','base'),'tech3':(3,'logistic5','control'),'tech5':(5,'logistic5','control'),'hist3':(3,'hist5','control')}
    if 'macro' in cols:specs.update(macro3=(3,'macro_logistic3','macro'),macro5=(5,'macro_sector5','sector'))
    history=[];preds=[];fits=[]
    for a in pd.date_range(START,f.date.max(),freq='QS'):
        b=a+pd.DateOffset(months=3)
        pool=f[f.forecast_eligible&f[clean]&f[y].notna()&(f[end]<a)]
        ev=f[f.forecast_eligible&(f.date>=a)&(f.date<b)]
        if ev.empty:continue
        picked,t,margin=choose(history,a,list(specs))
        d=pd.DataFrame(dict(date=ev.date.to_numpy(),symbol=ev.symbol.to_numpy(),end=ev[end].to_numpy(),actual=ev[y].gt(0).astype(float).where(ev[y].notna()).to_numpy(),clean_path=ev[clean].to_numpy(),momentum=ev.r20.gt(0).to_numpy(),past_majority=bool(pool.loc[pool.date>=a-pd.DateOffset(years=1),y].gt(0).mean()>=.5)))
        for n,(years,model,group) in specs.items():
            tr=pool[pool.date>=a-pd.DateOffset(years=years)];cc=[c for c in cols[group] if tr[c].notna().any()]
            if len(tr)<200 or tr[y].gt(0).nunique()!=2 or not cc:d[n]=np.nan;continue
            assert tr[end].max()<a
            m=v6.model(model);m.fit(tr[cc],tr[y].gt(0));d[n]=m.predict_proba(ev[cc])[:,1]
            fits.append(dict(horizon=h,quarter=str(a.date()),candidate=n,n_train=len(tr),last_target=str(tr[end].max().date())))
        if not d[picked].notna().all():picked,t,margin='tech3',.5,0.
        if not d[picked].notna().all():raise ValueError('No viable model at '+str(a.date()))
        d['model']=picked;d['threshold']=t;d['margin']=margin;d['score']=d[picked];d['pred']=d.score>=t;d['issued']=abs(d.score-t)>=margin
        history.append(d[['date','end','actual']+list(specs)].copy());preds.append(d)
        print(f'[h={h:02}] {a.date()} {picked} threshold={t:.3f} origins={len(d)}',flush=True)
    d=pd.concat(preds,ignore_index=True);d=d[d.date>=AUDIT].copy()
    eligible=f[(f.date>=AUDIT)&f.valid&f[y].notna()];denom=len(eligible);rows=[]
    for kind,mask in [('full',pd.Series(True,index=d.index)),('selective',d.issued)]:
        r=metrics(d,mask,denom);r.update(horizon=h,kind=kind,clean_path_ba=metrics(d,mask&d.clean_path,denom)['ba']);rows.append(r)
    for n in specs:
        c=d.copy();c['pred']=c[n]>=.5;r=metrics(c,c[n].notna(),denom);r.update(horizon=h,kind='fixed_'+n);rows.append(r)
    annual=[];stocks=[]
    for group,target in [('year',annual),('symbol',stocks)]:
        for key,g in d.assign(year=d.date.dt.year).groupby(group):
            z=eligible[eligible.date.dt.year.eq(key)] if group=='year' else eligible[eligible.symbol.eq(key)]
            for kind,mask in [('full',pd.Series(True,index=g.index)),('selective',g.issued)]:
                r=metrics(g,mask,len(z));r.update(horizon=h,kind=kind,**{group:key});target.append(r)
    d.to_csv(out/f'h{h:02}_predictions.csv',index=False);pd.DataFrame(fits).to_csv(out/f'h{h:02}_fit_log.csv',index=False)
    return rows,annual,stocks

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--macro-dir',type=Path);ap.add_argument('--no-macro',action='store_true');ap.add_argument('--horizons',type=int,nargs='+',default=list(q.H));a=ap.parse_args();root=a.root.resolve()
    if not set(a.horizons)<=set(q.H):raise ValueError('Use horizons '+str(q.H))
    raw,p,s,f,base=q.build(root);info={};cols={'base':base}
    if a.no_macro:f,control=v5.expand(f,base,root);cols['control']=control
    else:
        md=v6.macro_folder(root,a.macro_dir);f,control,expanded,sector,info=v6.expand(f,base,root,md);cols.update(control=control,macro=expanded,sector=sector)
    out=root/'results'/'accuracy_upgrade_v7'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    z=f[f.date>=AUDIT].copy();z['year']=z.date.dt.year;z['reason']=np.select([~z.valid,z.jump,z.r20.isna()],['invalid_or_missing_bar','price_jump','insufficient_clean_20day_history'],default='eligible')
    z.groupby(['year','symbol','reason']).size().rename('rows').reset_index().to_csv(out/'origin_quality_coverage.csv',index=False)
    print('[quality origins]',z.reason.value_counts().to_dict(),flush=True)
    (out/'manifest.json').write_text(json.dumps(dict(raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),macro=info,features=cols,warmup=str(START.date()),audit_start=str(AUDIT.date()),last=str(f.date.max().date()),notes='Quarterly causal replay of previously inspected history, not independent. No price repairs. Calendar proxy. Model selection and thresholds use only prior out-of-sample matured labels. Selective margin targets 70% of past scores; actual coverage may differ. Scores not calibrated probabilities. Direction only.'),indent=2),encoding='utf-8')
    rows=[];annual=[];stocks=[]
    with threadpool_limits(limits=2):
        for h in a.horizons:
            r,yr,sy=run(f,cols,h,out);rows+=r;annual+=yr;stocks+=sy
            pd.DataFrame(rows).to_csv(out/'summary.csv',index=False);pd.DataFrame(annual).to_csv(out/'yearly.csv',index=False);pd.DataFrame(stocks).to_csv(out/'stockwise.csv',index=False)
    print('\n===== V7 ADAPTIVE WALK-FORWARD SUMMARY =====');d=pd.DataFrame(rows);print(d[d.kind.isin(['full','selective'])][['horizon','kind','n','accuracy','ba','coverage','origin_coverage','majority','past_majority_accuracy','momentum_accuracy','clean_path_ba']].round(4).to_string(index=False));print('[saved]',out,flush=True)
    print('Original data and dashboard unchanged. Historical replay is exploratory; future independent verification required.')
if __name__=='__main__':main()
