"""StockVision quality quarantine and fixed-model pilot. Never overwrites prices.
Proxy sessions are not an official exchange calendar. Run from project root.
"""
import argparse, hashlib, json, zipfile
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits

H=(1,3,5,10,15,20)
WINDOWS=(('2020-07-09','2021-06-02'),('2021-06-03','2022-04-26'),('2022-04-27','2023-03-20'))
LIMIT=np.log(1.30)

def build(root):
    raw=root/'data/raw/psx_panel.csv'
    p=pd.read_csv(raw,parse_dates=['date']).sort_values(['symbol','date']).reset_index(drop=True)
    if p.duplicated(['symbol','date']).any(): raise ValueError('Duplicate symbol/date; inspect source.')
    for c in ['open','high','low','close','adj_close','volume']: p[c]=pd.to_numeric(p[c],errors='coerce')
    k=pd.read_csv(root/'data/fundamentals/kse100_index_history.csv',parse_dates=['date']).sort_values('date')
    if k.date.duplicated().any(): raise ValueError('Duplicate index dates.')
    k['index_close']=pd.to_numeric(k.close,errors='coerce'); k['index_ret']=np.log(k.index_close.where(k.index_close>0)).diff()
    s=p.groupby('date').agg(stock_rows=('symbol','size'),positive_volume=('volume',lambda x:(x>0).sum())).join(k.set_index('date')[['index_close','index_ret']],how='outer').sort_index().loc[p.date.min():p.date.max()]
    s['session_proxy']=s.positive_volume.gt(0)|s.index_ret.abs().gt(1e-8)
    s['session_status']=np.select([s.positive_volume.gt(0),s.index_ret.abs().gt(1e-8)],['panel_trading','index_only_activity'],default='unresolved_no_activity')
    cal=s.index[s.session_proxy];p['session_status']=p.date.map(s.session_status)
    for c in ['close','adj_close']: p[c+'_logret']=np.log(p[c].where(p[c]>0)).groupby(p.symbol).diff()
    factor=np.log((p.adj_close/p.close).where((p.adj_close>0)&(p.close>0)))
    p['jump_flag']=p[['close_logret','adj_close_logret']].abs().ge(LIMIT).any(axis=1)|factor.groupby(p.symbol).diff().abs().ge(LIMIT)
    ohlc=['open','high','low','close','adj_close']
    p['valid_ohlcv']=p[ohlc].gt(0).all(axis=1)&np.isfinite(p[ohlc+['volume']]).all(axis=1)&p.volume.gt(0)&p.high.ge(p[['open','close','low']].max(axis=1)-1e-6)&p.low.le(p[['open','close','high']].min(axis=1)+1e-6)
    p['row_eligible']=p.valid_ohlcv&~p.jump_flag&p.session_status.ne('unresolved_no_activity')
    p['reason']=np.select([p.session_status.eq('unresolved_no_activity'),~p.valid_ohlcv,p.jump_flag],['unresolved_session','invalid_or_zero_volume','large_price_or_factor_jump'],default='eligible_row')
    symbols=sorted(p.symbol.unique());grid=pd.MultiIndex.from_product([symbols,cal],names=['symbol','date'])
    f=p.set_index(['symbol','date']).reindex(grid).reset_index()
    f['valid']=f.valid_ohlcv.eq(True);f['jump']=f.jump_flag.eq(True)
    f['log']=np.log(f.adj_close.where(f.valid));rr=f.groupby('symbol').log.diff();f['jump']|=rr.abs().ge(LIMIT)
    f['bad']=~f.valid|f.jump|~np.isfinite(rr);f['r1']=rr.where(~f.bad)
    g=f.groupby('symbol',sort=False)
    for w in (3,5,10,15,20,60): f[f'r{w}']=g.r1.transform(lambda x:x.rolling(w,min_periods=w).sum())
    for w in (5,20,60): f[f'vol{w}']=g.r1.transform(lambda x:x.rolling(w,min_periods=w).std())
    lv=np.log1p(f.volume.where(f.valid));f['volume_relative']=lv-lv.groupby(f.symbol).transform(lambda x:x.rolling(20,min_periods=10).mean())
    f['range']=((f.high-f.low)/f.close).where(f.valid);f['close_position']=((f.close-f.low)/(f.high-f.low).replace(0,np.nan)).where(f.valid)
    f['market_r1']=f.groupby('date').r1.transform('mean');f['market_r20']=f.groupby('date').r20.transform('mean');f['relative20']=f.r20-f.market_r20
    f['rank20']=f.groupby('date').r20.rank(pct=True);index=s.index_ret.reindex(cal);f['index_r1']=f.date.map(index);f['index_r20']=f.date.map(index.rolling(20,min_periods=20).sum());f['relative_index20']=f.r20-f.index_r20
    f['forecast_eligible']=f.valid&~f.jump&f.r20.notna()
    cols=['r1','r3','r5','r10','r15','r20','r60','vol5','vol20','vol60','volume_relative','range','close_position','market_r1','market_r20','relative20','rank20','index_r1','index_r20','relative_index20']
    for sym in symbols:
        c='id_'+sym;f[c]=(f.symbol==sym).astype(int);cols.append(c)
    f[cols]=f[cols].replace([np.inf,-np.inf],np.nan);g=f.groupby('symbol',sort=False)
    for h in H:
        f[f'end_{h}']=g.date.shift(-h);f[f'y_{h}']=g.log.shift(-h)-f.log
        f[f'clean_{h}']=g.bad.transform(lambda x:x.astype(float).rolling(h,min_periods=h).max().shift(-h)).eq(0)&f.valid
    return raw,p,s,f,cols

def metrics(y,p):
    return (float(accuracy_score(y,p)),float(balanced_accuracy_score(y,p)) if y.nunique()==2 else np.nan) if len(y) else (np.nan,np.nan)

def pilot(f,cols):
    rows=[]
    for h in H:
        y,end,clean=f'y_{h}',f'end_{h}',f'clean_{h}'
        for start,stop in WINDOWS:
            a,b=pd.Timestamp(start),pd.Timestamp(stop);eligible=f.forecast_eligible&f[y].notna()
            train=f[eligible&f[clean]&(f[end]<a)];ev=f[eligible&(f.date>=a)&(f[end]<=b)].copy()
            all_orig=f[(f.date>=a)&(f[end]<=b)&f.valid&f[y].notna()]
            for variant in ['pooled_all','pooled_recent5','stock_recent5']:
                tr=train if variant=='pooled_all' else train[train.date>=a-pd.DateOffset(years=5)]
                if len(tr)<100 or tr[y].gt(0).nunique()<2 or not len(ev): continue
                def fit(t):
                    m=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=500,random_state=42));m.fit(t[cols],t[y].gt(0));return m
                with threadpool_limits(limits=1):
                    pred=pd.Series(fit(tr).predict(ev[cols]),index=ev.index)
                    if variant=='stock_recent5':
                        for sym,t in tr.groupby('symbol'):
                            ii=ev.index[ev.symbol==sym]
                            if len(t)>=250 and t[y].gt(0).nunique()==2 and len(ii): pred.loc[ii]=fit(t).predict(ev.loc[ii,cols])
                actual=ev[y].gt(0);ac,ba=metrics(actual,pred);mask=ev[clean];cac,cba=metrics(actual[mask],pred[mask])
                rows.append(dict(horizon=h,window_start=start,window_end=stop,model=variant,n_train=len(tr),n_eval=len(ev),n_endpoint_eligible=len(all_orig),origin_coverage=len(ev)/max(1,len(all_orig)),n_clean_eval=int(mask.sum()),accuracy=ac,balanced_accuracy=ba,majority_accuracy=max(actual.mean(),1-actual.mean()),clean_path_accuracy=cac,clean_path_balanced_accuracy=cba))
        print('[pilot]',h,'sessions complete',flush=True)
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--audit-only',action='store_true');a=ap.parse_args();root=a.root.resolve()
    raw,p,s,f,cols=build(root);out=root/'results'/'quality_pipeline'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    p.to_csv(out/'annotated_prices.csv',index=False);s.to_csv(out/'session_calendar_proxy.csv')
    manifest=dict(raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),raw_rows=len(p),flagged_jump_rows=int(p.jump_flag.sum()),ineligible_raw_rows=int((~p.row_eligible).sum()),proxy_sessions=int(s.session_proxy.sum()),unresolved_dates=int((~s.session_proxy).sum()),pretest_forecast_eligible_rows=int(((f.date<'2023-03-21')&f.forecast_eligible).sum()),features=cols,historical_test_scored=False,notes='No prices corrected. Calendar is a proxy. Reused development windows, not independent. Main scores include all observed endpoint returns at eligible forecast origins; clean-path scores exclude flagged future intervals for diagnosis only. No scoring after 2023-03-20.')
    print('[audit]',json.dumps(manifest),flush=True)
    if not a.audit_only:
        r=pilot(f,cols);r.to_csv(out/'pilot_results.csv',index=False);print('\n===== QUALITY PILOT SUMMARY =====');print(r.groupby(['horizon','model'])[['accuracy','balanced_accuracy','origin_coverage','clean_path_balanced_accuracy']].mean().round(4).to_string())
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    archive=root/'StockVision_Quality_Report.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.glob('*')):
            if path.name!='annotated_prices.csv': z.write(path,path.name)
    print('[saved]',out,'\n[report]',archive,'\nOriginal price data and dashboard unchanged.',flush=True)
if __name__=='__main__': main()
