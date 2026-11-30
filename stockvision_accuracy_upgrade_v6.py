"""V6 macro ablation. Requires V5 and quality pipeline scripts.
Reused development windows only; no post-2023-03-20 scoring. No dashboard edits.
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
from stockvision_accuracy_upgrade_v5 import expand as expand_v5
NAMES=('logistic5','regime_logistic5','hist5','macro_logistic5','macro_logistic3','macro_hist5','macro_extra5','macro_sector5','macro_ensemble5')
MACRO_NAMES=('usd_pkr','wti_oil','brent_oil','gold','sp500','vix','dollar_index')
POLICIES=(1.,.8,.65,.5)

def macro_folder(root, explicit):
    if explicit is not None:
        d=explicit if explicit.is_absolute() else root/explicit
    else:
        folders=sorted((root/'data/macro_v6').glob('*'),reverse=True)
        d=next((x for x in folders if x.is_dir() and all((x/(n+'.csv')).is_file() for n in MACRO_NAMES)),None)
    if d is None or not all((d/(n+'.csv')).is_file() for n in MACRO_NAMES):
        raise ValueError('No complete seven-series macro folder. Run collector or specify --macro-dir.')
    return d

def expand(f,base,root,d):
    f,control=expand_v5(f,base,root)
    dates=pd.DataFrame({'date':sorted(f.date.unique())}); macro=[]; info={}
    for n in MACRO_NAMES:
        s=pd.read_csv(d/(n+'.csv'),usecols=['date','close']);s['date']=pd.to_datetime(s.date,errors='raise').dt.normalize();s['close']=pd.to_numeric(s.close,errors='raise');s=s.sort_values('date')
        if s.date.duplicated().any() or not np.isfinite(s.close).all():raise ValueError('Invalid or duplicate macro bars: '+n)
        if len(s)<100:raise ValueError('Insufficient macro bars: '+n)
        # Do not bridge a nonpositive close when making log returns.
        log=np.log(s.close.where(s.close>0));r=log.diff();cols=[]
        for w in (1,5,20):
            col=f'm_{n}_r{w}';s[col]=r.rolling(w,min_periods=w).sum();cols.append(col)
        col=f'm_{n}_vol20';s[col]=r.rolling(20,min_periods=20).std();cols.append(col)
        if n=='vix':
            col='m_vix_level';s[col]=log;cols.append(col)
        if n=='wti_oil':
            col='m_wti_nonpositive';s[col]=(s.close<=0).astype(float);cols.append(col)
        # Strictly older daily source date; US/global close cannot leak from same date.
        aligned=pd.merge_asof(dates,s[['date']+cols].rename(columns={'date':'source_date'}),left_on='date',right_on='source_date',allow_exact_matches=False,tolerance=pd.Timedelta(days=7))
        assert (aligned.source_date.dropna()<aligned.loc[aligned.source_date.notna(),'date']).all()
        pre=aligned.date<pd.Timestamp('2023-03-21')
        info[n]={'rows':len(s),'first':str(s.date.min().date()),'last':str(s.date.max().date()),'nonpositive':int((s.close<=0).sum()),'prior_date_coverage':float(aligned.loc[pre,'source_date'].notna().mean()),'return1_coverage':float(aligned.loc[pre,cols[0]].notna().mean()),'sha256':hashlib.sha256((d/(n+'.csv')).read_bytes()).hexdigest()}
        print('[macro]',n,json.dumps(info[n]),flush=True)
        for col in cols:f[col]=f.date.map(aligned.set_index('date')[col]);macro.append(col)
    sector=[]
    for group,syms,drivers in [('energy',('OGDC','PPL','MARI','PSO'),('wti_oil','brent_oil','usd_pkr')),('bank',('HBL','MCB','UBL'),('usd_pkr','dollar_index','vix')),('fertilizer',('FFC','EFERT'),('usd_pkr','wti_oil')),('tech',('SYS',),('usd_pkr','sp500'))]:
        for driver in drivers:
            col=f'm_{group}_{driver}_r20';f[col]=f[f'm_{driver}_r20']*f.symbol.isin(syms).astype(float);sector.append(col)
    f[macro+sector]=f[macro+sector].replace([np.inf,-np.inf],np.nan)
    return f,control,control+macro,control+macro+sector,info

def model(n):
    if 'logistic' in n or n=='macro_sector5':return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=500,random_state=42))
    if 'hist' in n:return HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=3,class_weight='balanced',random_state=42)
    return make_pipeline(SimpleImputer(strategy='median'),ExtraTreesClassifier(n_estimators=60,max_depth=7,min_samples_leaf=55,max_features=.7,class_weight='balanced',random_state=42,n_jobs=2))

def fold(f,base,control,expanded,sector,h,start,stop,chosen=None):
    a,b=pd.Timestamp(start),pd.Timestamp(stop);c=a-pd.DateOffset(months=6);y,end,clean=f'y_{h}',f'end_{h}',f'clean_{h}'
    eligible=f.forecast_eligible&f[y].notna();train=f[eligible&f[clean]&(f[end]<c)];cal=f[eligible&(f.date>=c)&(f[end]<a)];ev=f[eligible&(f.date>=a)&(f[end]<=b)].copy()
    denom=int(((f.date>=a)&(f[end]<=b)&f.valid&f[y].notna()).sum());yc=cal[y].gt(0).to_numpy();ye=ev[y].gt(0).to_numpy();scores={}
    if min(len(train),len(cal),len(ev))<100 or len(np.unique(yc))<2:raise ValueError('Insufficient calibration or train rows/classes')
    needed=set(NAMES[:-1]) if chosen is None else {n for n,p in chosen}
    if 'macro_ensemble5' in needed:needed.update(['macro_logistic5','macro_hist5','macro_extra5'])
    for n in NAMES[:-1]:
        if n not in needed:continue
        tr=train[train.date>=c-pd.DateOffset(years=3 if n=='macro_logistic3' else 5)];cols=base if n=='logistic5' else sector if n=='macro_sector5' else expanded if n.startswith('macro_') else control;cols=[x for x in cols if tr[x].notna().any()];m=model(n);m.fit(tr[cols],tr[y].gt(0));scores[n]=(m.predict_proba(cal[cols])[:,1],m.predict_proba(ev[cols])[:,1])
    if chosen is None or 'macro_ensemble5' in needed:scores['macro_ensemble5']=tuple(np.mean([scores[n][i] for n in ('macro_logistic5','macro_hist5','macro_extra5')],axis=0) for i in (0,1))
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
    ap=argparse.ArgumentParser();ap.add_argument('--macro-dir',type=Path);ap.add_argument('--audit-only',action='store_true');ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--horizons',type=int,nargs='+',default=list(q.H));a=ap.parse_args();root=a.root.resolve()
    if any(h not in q.H for h in a.horizons):raise ValueError('Supported horizons: '+str(q.H))
    d=macro_folder(root,a.macro_dir);raw,p,s,f,base=q.build(root);f,control,expanded,sector,info=expand(f,base,root,d);print('[audit]',len(sector),'features; macro folder',d,flush=True)
    if a.audit_only:return
    out=root/'results'/'accuracy_upgrade_v6'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    summary=[];dev=[];print('[data]',len(p),'raw rows;',len(expanded),'features; no scoring after 2023-03-20',flush=True)
    with threadpool_limits(limits=2):
        for h in a.horizons:
            rows=[]
            for start,stop in q.WINDOWS[:2]:
                print(f'[h={h}] selection {start}',flush=True);r,_=fold(f,base,control,expanded,sector,h,start,stop);rows+=r
            winners={k:select(rows,k=='selective') for k in ['full','selective']};dev+=rows;keys={(w['model'],w['policy']) for w in winners.values() if w is not None};keys.update({('regime_logistic5',1.),('macro_logistic5',1.)})
            print(f'[h={h}] frozen configuration diagnostic',flush=True);r,pr=fold(f,base,control,expanded,sector,h,*q.WINDOWS[2],chosen=keys)
            for name in ('regime_logistic5','macro_logistic5'):
                res=next(x.copy() for x in r if x['model']==name and x['policy']==1.);res.update(kind='paired_control' if name=='regime_logistic5' else 'paired_macro',selection_ba=float(pd.DataFrame(rows).query('model == @name and policy == 1').ba.mean()));summary.append(res)
            for kind,w in winners.items():
                if w is None:continue
                key=(w['model'],w['policy']);res=next(x.copy() for x in r if (x['model'],x['policy'])==key);res.update(kind=kind,selection_ba=w['ba']);summary.append(res);pr[key].to_csv(out/f'h{h:02}_{kind}_predictions.csv',index=False)
            pd.DataFrame(summary).to_csv(out/'summary.csv',index=False);pd.DataFrame(dev).to_csv(out/'selection.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),features=sector,macro_dir=str(d),macro_audit=info,selection_windows=q.WINDOWS[:2],diagnostic_window=q.WINDOWS[2],historical_test_scored=False,notes='Reused development periods, not independent. No price repairs. Endpoint returns may contain questionable future paths. Scores are not calibrated probabilities. Direction only. Macro daily bars strictly lagged by source date, not verified release timestamps. Futures roll effects uncorrected. Paired logistic controls use same origins and train window. No dashboard changes.'),indent=2),encoding='utf-8')
    print('\n===== V6 UPGRADE SUMMARY =====');print(pd.DataFrame(summary)[['horizon','kind','model','policy','selection_ba','accuracy','ba','coverage','origin_coverage','majority']].round(4).to_string(index=False));print('[saved]',out,flush=True)
if __name__=='__main__':main()
