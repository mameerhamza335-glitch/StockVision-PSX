"""Build a separate PSX-backed price-only research dataset. No original files changed."""
import argparse, hashlib, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

SYMBOLS='EFERT FFC HBL LUCK MARI MCB OGDC PPL PSO SEARL SYS UBL'.split()
# Ratios are new shares per old share; effective dates match observed PSX feed transitions.
EVENTS=[('SEARL','2021-10-29',1.3,'30% bonus; first session after book closure','https://financials.psx.com.pk/lib/DownloadPDF.php?id=174080'),('SYS','2022-03-31',2.,'2-for-1 split; corroborated by uploaded Yahoo action','https://www.investing.com/equities/systems-ltd-historical-data-splits'),('MARI','2024-09-16',9.,'800% bonus; feed ex-benefit transition, not credit date','https://khistocks.com/company-information/company-profile/MARI.html'),('LUCK','2025-04-28',5.,'5-for-1 split; trading resumption','https://dps.psx.com.pk/download/document/249947.pdf'),('SYS','2025-06-02',5.,'5-for-1 split','https://dps.psx.com.pk/download/document/273910.pdf'),('UBL','2025-06-23',2.,'2-for-1 split','https://www.psx.com.pk/psx/files?file=255049-1.pdf')]
H=(1,3,5,10,15,20)

def build(archive,out):
    out.mkdir(parents=True,exist_ok=True)
    frames=[]; changes=[]
    with zipfile.ZipFile(archive) as z:
        for sym in SYMBOLS:
            d=pd.read_csv(z.open(sym+'_psx_normalised.csv'),parse_dates=['date']).sort_values('date').reset_index(drop=True)
            if d.date.duplicated().any(): raise ValueError(sym+' duplicate dates')
            d['symbol']=sym
            cols=['open','high','low','close','volume']
            for c in cols:d[c]=pd.to_numeric(d[c],errors='coerce')
            d['valid_bar']=np.isfinite(d[cols]).all(axis=1)&d[cols].gt(0).all(axis=1)&d.high.ge(d[['open','low','close']].max(axis=1))&d.low.le(d[['open','high','close']].min(axis=1))
            d['share_ratio']=1.
            for s,date,ratio,reason,source in EVENTS:
                if s!=sym:continue
                ix=d.index[d.date.eq(pd.Timestamp(date))]
                if len(ix)!=1 or ix[0]==0:raise ValueError('Missing event '+sym+date)
                i=ix[0]; before=d.close.iloc[i-1];after=d.close.iloc[i]
                adjusted=after*ratio/before-1
                if abs(adjusted)>.15:raise ValueError('Unexpected event transition '+sym+date)
                d.loc[i,'share_ratio']=ratio
                changes.append(dict(symbol=sym,date=date,ratio=ratio,raw_return=after/before-1,adjusted_price_return=adjusted,reason=reason,source=source))
            # Forward adjustment: no future split used to alter prior values.
            d['share_factor']=d.share_ratio.cumprod()
            for c in ['open','high','low','close']:d['split_'+c]=d[c]*d.share_factor
            d['split_volume']=d.volume/d.share_factor
            d['raw_jump']=np.log(d.close).diff().abs().ge(np.log(1.30))
            d['unresolved_jump']=np.log(d.split_close).diff().abs().ge(np.log(1.30))
            frames.append(d[['symbol','date']+cols+['valid_bar','share_ratio','share_factor','split_open','split_high','split_low','split_close','split_volume','raw_jump','unresolved_jump']])
    p=pd.concat(frames,ignore_index=True).sort_values(['symbol','date']);p.to_csv(out/'psx_price_candidate.csv',index=False)
    pd.DataFrame(changes).to_csv(out/'corporate_action_adjustments.csv',index=False)
    cal=pd.DatetimeIndex(sorted(p.date.unique()));pd.DataFrame({'date':cal}).to_csv(out/'observed_calendar.csv',index=False)
    manifest=dict(source_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),rows=len(p),symbols=len(SYMBOLS),sessions=len(cal),invalid_bars=int((~p.valid_bar).sum()),missing_symbol_sessions=len(cal)*len(SYMBOLS)-len(p),raw_jumps=int(p.raw_jump.sum()),adjusted_events=len(changes),remaining_large_jumps=int(p.unresolved_jump.sum()),notes='PSX-backed third-party snapshot; observed date union is a proxy calendar. Six specified share-count events only; smaller actions, rights, cash dividends and data revisions not reconciled. Split_close is forward-scaled research price, NOT current PKR quote or total-return adjusted close. Original data unchanged.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('[repair]',json.dumps(manifest),flush=True)
    return p,cal

def pilot(p,cal,out):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from threadpoolctl import threadpool_limits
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
    for s in SYMBOLS: f['id_'+s]=f.symbol.eq(s).astype(int);cols.append('id_'+s)
    f[cols]=f[cols].replace([np.inf,-np.inf],np.nan);f['eligible']=f.valid&f.r20.notna()
    summaries=[]; predictions=[]
    for h in H:
        f['end']=g.date.shift(-h);f['target']=g.log.shift(-h)-f.log
        f['clean_path']=g.valid.transform(lambda x:x.astype(float).rolling(h,min_periods=h).min().shift(-h)).eq(1)
        valid_target=f.target.notna(); batches=[]
        for a in pd.date_range('2023-04-01','2026-10-01',freq='QS').insert(0,pd.Timestamp('2023-03-21')):
            b=pd.Timestamp('2023-04-01') if a==pd.Timestamp('2023-03-21') else a+pd.DateOffset(months=3)
            train=f[f.eligible&valid_target&f.clean_path&(f.end<a)&(f.date>=a-pd.DateOffset(years=3))]
            ev=f[f.eligible&valid_target&(f.date>=a)&(f.date<b)].copy()
            if len(train)<100 or train.target.gt(0).nunique()!=2 or ev.empty:continue
            with threadpool_limits(limits=1):
                m=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=500,random_state=42));m.fit(train[cols],train.target.gt(0));ev['prob_up']=m.predict_proba(ev[cols])[:,1]
            ev['pred']=ev.prob_up.ge(.5);ev['actual']=ev.target.gt(0);ev['momentum']=ev[f'r{h}'].gt(0);ev['past_majority']=train.target.gt(0).mean()>.5;ev['horizon']=h;batches.append(ev[['symbol','date','end','horizon','target','prob_up','pred','actual','momentum','past_majority','clean_path']])
        if not batches:continue
        e=pd.concat(batches);predictions.append(e);denom=int(((f.date>='2023-03-21')&valid_target).sum());origins=int(((f.date>='2023-03-21')&f.end.notna()).sum())
        for name in ['pred','momentum','past_majority']:
            summaries.append(dict(horizon=h,model=name,n=len(e),accuracy=(e[name]==e.actual).mean(),balanced_accuracy=balanced_accuracy_score(e.actual,e[name]),endpoint_coverage=len(e)/denom,all_grid_coverage=len(e)/origins,majority=max(e.actual.mean(),1-e.actual.mean())))
        print('[pilot]',h,'sessions',len(e),'evaluated',flush=True)
    r=pd.DataFrame(summaries);r.to_csv(out/'pilot_results.csv',index=False);pd.concat(predictions).to_csv(out/'pilot_predictions.csv',index=False)
    print('\n===== PSX REPAIR PILOT SUMMARY =====\n'+r.round(4).to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path,default=Path('StockVision_Source_Audit.zip'));ap.add_argument('--out',type=Path,default=Path('results/psx_repair_v8'));ap.add_argument('--audit-only',action='store_true');a=ap.parse_args()
    p,cal=build(a.archive,a.out)
    if not a.audit_only:pilot(p,cal,a.out)
    print('[saved]',a.out.resolve(),'\nOriginal data and dashboard unchanged. Historical pilot is exploratory, not independent.',flush=True)
if __name__=='__main__':main()
