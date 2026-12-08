"""Quality-aware directional experiment. Requires stockvision_quality_pipeline.py.
Reused development windows; no scoring after 2023-03-20. No dashboard edits.
"""
import argparse, json, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from threadpoolctl import threadpool_limits
import stockvision_quality_pipeline as q
NAMES=('logistic5','logistic3','regime_logistic5','hist5','extra5','ensemble5')
POLICIES=(1.,.8,.65,.5)

def expand(f,base,root):
    f=f.copy(); cols=list(base)
    def add(n,v): f[n]=v;cols.append(n)
    add('breadth',f.groupby('date').r1.transform(lambda x:x.gt(0).where(x.notna()).mean()))
    add('dispersion',f.groupby('date').r1.transform('std'))
    add('vol_ratio',f.vol5/f.vol20.replace(0,np.nan))
    add('momentum_curve',f.r5-f.r20/4)
    add('relative_short',f.r1-f.market_r1)
    for c in ['r5','r20','relative20','relative_index20','vol20']:
        add(c+'_regime',f[c]*np.sign(f.index_r20))
    rate=root/'data/fundamentals/sbp_policy_rate.csv'
    if rate.exists():
        s=pd.read_csv(rate);s['effective_date']=pd.to_datetime(s.effective_date,errors='coerce');s['rate_pct']=pd.to_numeric(s.rate_pct,errors='coerce');s=s.dropna(subset=['effective_date','rate_pct']).sort_values('effective_date').drop_duplicates('effective_date',keep='last')
        d=pd.DataFrame({'date':sorted(f.date.unique())});d=pd.merge_asof(d,s[['effective_date','rate_pct']],left_on='date',right_on='effective_date',allow_exact_matches=False);d['rate_change60']=d.rate_pct-d.rate_pct.shift(60)
        for c in ['rate_pct','rate_change60']:add(c,f.date.map(d.set_index('date')[c]))
    f[cols]=f[cols].replace([np.inf,-np.inf],np.nan);return f,cols

def model(n):
    if n.startswith('logistic') or n=='regime_logistic5':return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=500,random_state=42))
    if n=='hist5':return HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=3,class_weight='balanced',random_state=42)
    return make_pipeline(SimpleImputer(strategy='median'),ExtraTreesClassifier(n_estimators=60,max_depth=7,min_samples_leaf=55,max_features=.7,class_weight='balanced',random_state=42,n_jobs=2))

def fold(f,base,expanded,h,start,stop,chosen=None):
    a,b=pd.Timestamp(start),pd.Timestamp(stop);c=a-pd.DateOffset(months=6);y,end,clean=f'y_{h}',f'end_{h}',f'clean_{h}'
    eligible=f.forecast_eligible&f[y].notna();train=f[eligible&f[clean]&(f[end]<c)];cal=f[eligible&(f.date>=c)&(f[end]<a)];ev=f[eligible&(f.date>=a)&(f[end]<=b)].copy()
    denom=int(((f.date>=a)&(f[end]<=b)&f.valid&f[y].notna()).sum());yc=cal[y].gt(0).to_numpy();ye=ev[y].gt(0).to_numpy();scores={}
    if min(len(train),len(cal),len(ev))<100 or len(np.unique(yc))<2:raise ValueError('Insufficient calibration or train rows/classes')
    needed=set(NAMES[:-1]) if chosen is None else {n for n,p in chosen}
    if 'ensemble5' in needed:needed.update(['regime_logistic5','hist5','extra5'])
    for n in NAMES[:-1]:
        if n not in needed:continue
        tr=train[train.date>=c-pd.DateOffset(years=3 if n=='logistic3' else 5)];cols=base if n in ('logistic3','logistic5') else expanded;cols=[x for x in cols if tr[x].notna().any()];m=model(n);m.fit(tr[cols],tr[y].gt(0));scores[n]=(m.predict_proba(cal[cols])[:,1],m.predict_proba(ev[cols])[:,1])
    if chosen is None or 'ensemble5' in needed:scores['ensemble5']=tuple(np.mean([scores[n][i] for n in ('regime_logistic5','hist5','extra5')],axis=0) for i in (0,1))
    rows=[];preds={}
    for n,(pc,pe) in scores.items():
        t=max(np.linspace(.35,.65,31),key=lambda v:(balanced_accuracy_score(yc,pc>=v),-abs(v-.5)));dc=np.abs(pc-t);de=np.abs(pe-t)
        for policy in POLICIES:
            if chosen is not None and (n,policy) not in chosen:continue
            margin=0. if policy==1 else float(np.quantile(dc,1-policy));mask=de>=margin;actual=ye[mask];pred=(pe>=t)[mask];up=int(actual.sum());down=len(actual)-up
            rows.append(dict(horizon=h,window=start,window_end=stop,model=n,policy=policy,threshold=float(t),margin=margin,n=len(actual),up=up,non_up=down,accuracy=float(accuracy_score(actual,pred)) if len(actual) else np.nan,ba=float(balanced_accuracy_score(actual,pred)) if min(up,down)>0 else np.nan,coverage=float(mask.mean()),origin_coverage=float(mask.sum()/max(1,denom)),majority=max(up,down)/len(actual) if len(actual) else np.nan))
            if chosen is not None:preds[(n,policy)]=pd.DataFrame(dict(date=ev.date.to_numpy(),symbol=ev.symbol.to_numpy(),actual_up=ye,score=pe,predicted_up=pe>=t,issued=mask,clean_path=ev[clean].to_numpy()))
    return rows,preds

def select(rows,selective):
    d=pd.DataFrame(rows);d=d[d.policy.lt(1) if selective else d.policy.eq(1)];d=d[(d.coverage>=.45)&(d.up>=30)&(d.non_up>=30)]
    a=d.groupby(['model','policy']).agg(ba=('ba','mean'),folds=('window','nunique'),coverage=('coverage','mean')).reset_index();a=a[a.folds==2]
    return None if a.empty else a.sort_values(['ba','coverage','model'],ascending=[False,False,True]).iloc[0].to_dict()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--horizons',type=int,nargs='+',default=list(q.H));a=ap.parse_args();root=a.root.resolve()
    if any(h not in q.H for h in a.horizons):raise ValueError('Supported horizons: '+str(q.H))
    raw,p,s,f,base=q.build(root);f,expanded=expand(f,base,root);out=root/'results'/'accuracy_upgrade_v5'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    summary=[];dev=[];print('[data]',len(p),'raw rows;',len(expanded),'features; no scoring after 2023-03-20',flush=True)
    with threadpool_limits(limits=2):
        for h in a.horizons:
            rows=[]
            for start,stop in q.WINDOWS[:2]:
                print(f'[h={h}] selection {start}',flush=True);r,_=fold(f,base,expanded,h,start,stop);rows+=r
            winners={k:select(rows,k=='selective') for k in ['full','selective']};dev+=rows;keys={(w['model'],w['policy']) for w in winners.values() if w is not None}
            print(f'[h={h}] frozen configuration diagnostic',flush=True);r,pr=fold(f,base,expanded,h,*q.WINDOWS[2],chosen=keys)
            for kind,w in winners.items():
                if w is None:continue
                key=(w['model'],w['policy']);res=next(x.copy() for x in r if (x['model'],x['policy'])==key);res.update(kind=kind,selection_ba=w['ba']);summary.append(res);pr[key].to_csv(out/f'h{h:02}_{kind}_predictions.csv',index=False)
            pd.DataFrame(summary).to_csv(out/'summary.csv',index=False);pd.DataFrame(dev).to_csv(out/'selection.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),features=expanded,selection_windows=q.WINDOWS[:2],diagnostic_window=q.WINDOWS[2],historical_test_scored=False,notes='Reused development periods, not independent. No price repairs. Endpoint returns may contain questionable future paths. Scores are not calibrated probabilities. Direction only. No new external data or dashboard changes.'),indent=2),encoding='utf-8')
    print('\n===== V5 UPGRADE SUMMARY =====');print(pd.DataFrame(summary)[['horizon','kind','model','policy','selection_ba','accuracy','ba','coverage','origin_coverage','majority']].round(4).to_string(index=False));print('[saved]',out,flush=True)
if __name__=='__main__':main()
