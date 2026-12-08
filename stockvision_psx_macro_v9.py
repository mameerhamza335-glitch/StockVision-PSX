"""Fixed paired macro ablation on V8 PSX research prices. Exploratory replay, not fresh test.
No downloads, no changes to input files, no champion selection. Run from project root.
"""
import argparse, hashlib, json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

H=(1,3,5,10,15,20)
NAMES=('usd_pkr','wti_oil','brent_oil','gold','sp500','vix','dollar_index')
SYMBOLS='EFERT FFC HBL LUCK MARI MCB OGDC PPL PSO SEARL SYS UBL'.split()
START=pd.Timestamp('2023-03-21')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def features(p,cal):
    f=p.set_index(['symbol','date']).reindex(pd.MultiIndex.from_product([SYMBOLS,cal],names=['symbol','date'])).reset_index()
    f['valid']=f.valid_bar.eq(True)&~f.unresolved_jump.eq(True)
    f['log']=np.log(f.split_close.where(f.valid));g=f.groupby('symbol',sort=False)
    f['r1']=g.log.diff();cols=['r1']
    for w in [3,5,10,15,20,60]:
        c=f'r{w}';f[c]=g.r1.transform(lambda x:x.rolling(w,min_periods=w).sum());cols.append(c)
    for w in [5,20]:
        c=f'vol{w}';f[c]=g.r1.transform(lambda x:x.rolling(w,min_periods=w).std());cols.append(c)
    f['range']=(f.high-f.low)/f.close;f['position']=(f.close-f.low)/(f.high-f.low).replace(0,np.nan)
    lv=np.log1p(f.split_volume.where(f.valid));f['volume_rel']=lv-lv.groupby(f.symbol).transform(lambda x:x.rolling(20,min_periods=10).mean())
    f['market20']=f.groupby('date').r20.transform('mean');f['rel20']=f.r20-f.market20;cols+=['range','position','volume_rel','market20','rel20']
    for s in SYMBOLS:f['id_'+s]=f.symbol.eq(s).astype(int);cols.append('id_'+s)
    f[cols]=f[cols].replace([np.inf,-np.inf],np.nan);f['eligible']=f.valid&f.r20.notna()
    return f,cols

def macro_features(f,folder):
    dates=pd.DataFrame({'date':sorted(f.date.unique())});cols=[];audit={}
    for n in NAMES:
        path=folder/(n+'.csv');s=pd.read_csv(path,usecols=['date','close']);s.date=pd.to_datetime(s.date,errors='raise').dt.normalize();s.close=pd.to_numeric(s.close,errors='raise');s=s.sort_values('date')
        if s.date.duplicated().any() or not np.isfinite(s.close).all() or len(s)<100:raise ValueError('Invalid macro input: '+n)
        log=np.log(s.close.where(s.close>0));r=log.diff();names=[]
        for w in (1,5,20):
            c=f'm_{n}_r{w}';s[c]=r.rolling(w,min_periods=w).sum();names.append(c)
        c=f'm_{n}_vol20';s[c]=r.rolling(20,min_periods=20).std();names.append(c)
        if n=='vix':s['m_vix_level']=log;names.append('m_vix_level')
        if n=='wti_oil':s['m_wti_nonpositive']=s.close.le(0).astype(float);names.append('m_wti_nonpositive')
        a=pd.merge_asof(dates,s[['date']+names].rename(columns={'date':'source_date'}),left_on='date',right_on='source_date',allow_exact_matches=False,tolerance=pd.Timedelta(days=7))
        assert (a.loc[a.source_date.notna(),'source_date']<a.loc[a.source_date.notna(),'date']).all()
        for c in names:f[c]=f.date.map(a.set_index('date')[c])
        cols+=names;audit[n]={'sha256':sha(path),'rows':len(s),'prior_date_coverage':float(a.source_date.notna().mean()),'nonpositive':int(s.close.le(0).sum())}
        print('[macro]',n,audit[n],flush=True)
    return cols,audit

def evaluate(f,base,macro,h):
    g=f.groupby('symbol',sort=False);f['end']=g.date.shift(-h);f['target']=g.log.shift(-h)-f.log
    f['clean_path']=g.valid.transform(lambda x:x.astype(float).rolling(h,min_periods=h).min().shift(-h)).eq(1)
    vt=f.target.notna();batches=[]
    quarters=pd.date_range('2023-04-01',f.date.max(),freq='QS').insert(0,START)
    for a in quarters:
        b=pd.Timestamp('2023-04-01') if a==START else a+pd.DateOffset(months=3)
        tr=f[f.eligible&vt&f.clean_path&(f.end<a)&(f.date>=a-pd.DateOffset(years=3))]
        e=f[f.eligible&vt&(f.date>=a)&(f.date<b)].copy()
        if len(tr)<100 or tr.target.gt(0).nunique()!=2 or e.empty:continue
        e['actual']=e.target.gt(0);e['momentum']=e[f'r{h}'].gt(0);e['past_majority']=tr.target.gt(0).mean()>.5
        for name,cols in [('control',base),('macro',base+macro)]:
            cols=[c for c in cols if tr[c].notna().any()]
            m=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=500,random_state=42))
            m.fit(tr[cols],tr.target.gt(0));e[name+'_score']=m.predict_proba(e[cols])[:,1];e[name]=e[name+'_score']>=.5
        e['horizon']=h;batches.append(e[['symbol','date','end','horizon','target','actual','control','macro','control_score','macro_score','momentum','past_majority','clean_path']])
    if not batches:raise ValueError(f'No evaluable rows for horizon {h}')
    e=pd.concat(batches,ignore_index=True);denom=int(((f.date>=START)&f.end.notna()).sum());rows=[]
    for name in ['control','macro','momentum','past_majority']:
        rows.append(dict(horizon=h,model=name,n=len(e),accuracy=float((e[name]==e.actual).mean()),balanced_accuracy=float(balanced_accuracy_score(e.actual,e[name])),coverage=len(e)/denom,majority=float(max(e.actual.mean(),1-e.actual.mean()))))
    return e,rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--macro-dir',type=Path,default=Path('data/macro_v6/20261130_081649_476700'));ap.add_argument('--price-dir',type=Path,default=Path('results/psx_repair_v8'));ap.add_argument('--horizons',type=int,nargs='+',default=list(H));a=ap.parse_args();root=a.root.resolve()
    if not set(a.horizons)<=set(H):raise ValueError('Unsupported horizon')
    pp=root/a.price_dir/'psx_price_candidate.csv';cp=root/a.price_dir/'observed_calendar.csv';folder=root/a.macro_dir
    p=pd.read_csv(pp,parse_dates=['date']);cal=pd.DatetimeIndex(pd.read_csv(cp,parse_dates=['date']).date).sort_values()
    if cal.has_duplicates or p.duplicated(['symbol','date']).any() or set(p.symbol)!=set(SYMBOLS):raise ValueError('Unexpected V8 input')
    f,base=features(p,cal);macro,audit=macro_features(f,folder)
    out=root/'results/psx_macro_v9'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    rows=[];pred=[]
    with threadpool_limits(limits=1):
        for h in a.horizons:
            e,r=evaluate(f,base,macro,h);rows+=r;pred.append(e);print('[horizon]',h,'evaluated',len(e),flush=True)
    s=pd.DataFrame(rows);s.to_csv(out/'summary.csv',index=False);pd.concat(pred).to_csv(out/'predictions.csv',index=False)
    paired=s.pivot(index='horizon',columns='model',values='balanced_accuracy');paired['macro_minus_control_pp']=100*(paired.macro-paired.control);paired.to_csv(out/'paired_balanced_accuracy.csv')
    (out/'manifest.json').write_text(json.dumps(dict(price_sha256=sha(pp),calendar_sha256=sha(cp),macro=audit,base_features=base,macro_features=macro,training='3 years, quarterly, fixed C=.1, threshold=.5, matured targets only',notes='Exploratory replay of already inspected dates. Same origins and training windows for both models. Prior source date is not verified publication timestamp. V8 price-only partial corporate-action adjustment; calendar proxy. No future independent validation; no model promotion.'),indent=2),encoding='utf-8')
    print('\n===== V9 PSX MACRO PAIRED SUMMARY =====\n'+s.round(4).to_string(index=False));print('\n'+paired.round(4).to_string());print('[saved]',out,flush=True)
if __name__=='__main__':main()
