"""Non-destructive source reconciliation for StockVision. Run from project root.
No adjusted-price repair or model training. Live source results are evidence only.
"""
from pathlib import Path
from datetime import datetime
import hashlib, json, zipfile, time, inspect
import numpy as np
import pandas as pd

ROOT=Path.cwd()
OLD=ROOT/'data/raw/psx_panel.csv'
FIELDS=['open','high','low','close','volume']

def normalise(frame):
    d=frame.copy()
    if 'date' not in [str(c).strip().lower() for c in d.columns]:
        d=d.reset_index()
    d.columns=[str(c).strip().lower().replace(' ','_') for c in d.columns]
    if 'date' not in d and 'datetime' in d: d=d.rename(columns={'datetime':'date'})
    if 'date' not in d: raise ValueError(f'No date column: {d.columns.tolist()}')
    d['date']=pd.to_datetime(d['date'],errors='coerce').dt.tz_localize(None).dt.normalize()
    for c in FIELDS+['adj_close','dividends','stock_splits','capital_gains']:
        if c in d: d[c]=pd.to_numeric(d[c],errors='coerce')
    if any(c not in d for c in FIELDS): raise ValueError(f'Missing OHLCV: {d.columns.tolist()}')
    if d['date'].isna().any() or d.date.duplicated().any():
        raise ValueError('Invalid or duplicate dates; source not reconciled automatically')
    return d.sort_values('date').reset_index(drop=True)

def flags(d):
    d=d.copy()
    d['zero_volume']=d.volume.eq(0)
    d['invalid_ohlcv']=(~np.isfinite(d[FIELDS]).all(axis=1)) | (d[['open','high','low','close']]<=0).any(axis=1) | (d.volume<0) | (d.high<d[['open','close','low']].max(axis=1)-0.0001) | (d.low>d[['open','close']].min(axis=1)+0.0001)
    for c in ['close','adj_close']:
        if c in d:
            p=d[c].where(d[c]>0)
            d[c+'_log_return']=np.log(p).diff()
            d[c+'_jump']=d[c+'_log_return'].abs()>np.log(1.30)
    if 'adj_close' in d:
        d['adjustment_factor']=d.adj_close.where(d.adj_close>0)/d.close.where(d.close>0)
        d['factor_log_change']=np.log(d.adjustment_factor).diff()
        d['factor_jump']=d.factor_log_change.abs()>np.log(1.10)
    return d

def compare(a,b):
    x=a.merge(b,on='date',how='outer',suffixes=('_old','_new'),indicator=True).sort_values('date')
    both=x['_merge'].eq('both')
    for c in ['close','adj_close','volume']:
        if c+'_old' in x and c+'_new' in x:
            x[c+'_ratio_new_old']=x[c+'_new']/x[c+'_old'].where(x[c+'_old']>0)
    # Return comparisons only when the previous observed date is identical in both sources.
    prev_a=a.set_index('date').index.to_series().shift().rename('prev_old')
    prev_b=b.set_index('date').index.to_series().shift().rename('prev_new')
    x=x.merge(prev_a,left_on='date',right_index=True,how='left').merge(prev_b,left_on='date',right_index=True,how='left')
    same=both.to_numpy() & x.prev_old.eq(x.prev_new).to_numpy() & x.prev_old.notna().to_numpy()
    for c in ['close','adj_close']:
        col=c+'_log_return'
        if col+'_old' in x and col+'_new' in x:
            x[c+'_return_diff']= (x[col+'_new']-x[col+'_old']).where(same)
    return x

def stats(d):
    return dict(rows=len(d),first=str(d.date.min().date()),last=str(d.date.max().date()),zero_volume=int(d.zero_volume.sum()),invalid=int(d.invalid_ohlcv.sum()),close_jumps=int(d.close_jump.sum()),adj_jumps=int(d.adj_close_jump.sum()) if 'adj_close_jump' in d else None,factor_jumps=int(d.factor_jump.sum()) if 'factor_jump' in d else None)

def main():
    if not OLD.is_file(): raise SystemExit('Run from StockVision project root; data/raw/psx_panel.csv missing.')
    import yfinance as yf
    try: import psxdata
    except ImportError: psxdata=None
    old=pd.read_csv(OLD)
    original_hash=hashlib.sha256(OLD.read_bytes()).hexdigest()
    out=ROOT/'results'/'source_reconciliation'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    report=[]
    for sym,raw in old.groupby('symbol'):
        a=flags(normalise(raw)); a.to_csv(out/f'{sym}_original.csv',index=False)
        start=a.date.min().strftime('%Y-%m-%d'); end=a.date.max().strftime('%Y-%m-%d')
        for source in ['yahoo','psx']:
            print(f'[fetch] {sym} {source}',flush=True)
            r={'symbol':sym,'source':source,'old_rows':len(a),'old_zero_volume':int(a.zero_volume.sum()),'old_adj_jumps':int(a.adj_close_jump.sum()) if 'adj_close_jump' in a else None}
            try:
                if source=='yahoo':
                    df=yf.Ticker(f'{sym}.KA').history(start=start,end=(pd.Timestamp(end)+pd.Timedelta(days=1)).strftime('%Y-%m-%d'),auto_adjust=False,actions=True,timeout=30)
                else:
                    if psxdata is None: raise ImportError('psxdata is not installed')
                    kwargs={'start':start,'end':end}
                    if 'cache' in inspect.signature(psxdata.stocks).parameters: kwargs['cache']=False
                    df=psxdata.stocks(sym,**kwargs)
                if df is None or df.empty: raise ValueError('Empty response')
                # Preserve exactly what provider returned before any interpretation.
                df.to_csv(out/f'{sym}_{source}_download.csv',index=True)
                b=normalise(df); b=flags(b[b.date.between(start,end)])
                if b.empty: raise ValueError('No rows within original date range')
                b.to_csv(out/f'{sym}_{source}_normalised.csv',index=False)
                x=compare(a,b); x.to_csv(out/f'{sym}_{source}_comparison.csv',index=False)
                overlap=x['_merge'].eq('both')
                r.update(status='ok',**stats(b),overlap=int(overlap.sum()),old_only=int(x['_merge'].eq('left_only').sum()),new_only=int(x['_merge'].eq('right_only').sum()),old_zero_new_positive=int((overlap & x.volume_old.eq(0) & x.volume_new.gt(0)).sum()))
                for c in ['close','adj_close']:
                    diff=c+'_return_diff'
                    if diff in x:
                        r[c+'_comparable_returns']=int(x[diff].notna().sum())
                        r[c+'_return_disagreement_gt_5pp_log']=int(x[diff].abs().gt(.05).sum())
                action_cols=[c for c in ['dividends','stock_splits','capital_gains'] if c in b]
                if action_cols:
                    b.loc[b[action_cols].fillna(0).ne(0).any(axis=1),['date']+action_cols].to_csv(out/f'{sym}_{source}_actions.csv',index=False)
            except Exception as e:
                r.update(status='failed',error=str(e))
            report.append(r); print(json.dumps(r,default=str),flush=True); time.sleep(.6)
    summary=pd.DataFrame(report); summary.to_csv(out/'summary.csv',index=False)
    manifest={'original_sha256':original_hash,'original_unchanged':hashlib.sha256(OLD.read_bytes()).hexdigest()==original_hash,'sources':['Yahoo Finance','psxdata (PSX-backed third-party package)'],'notes':'No prices repaired. Provider adjustment conventions may differ. Matched dates and comparable returns are diagnostic evidence only. Source history depth may differ. No new forecasts or training.'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    # Include only comparison evidence, not credentials or project source files.
    bundle=out/'StockVision_Source_Audit.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.suffix in {'.csv','.json'}: z.write(p,p.name)
    print('\n===== SOURCE RECONCILIATION SUMMARY =====')
    cols=['symbol','source','status','old_rows','rows','overlap','old_zero_new_positive','close_jumps','adj_jumps','factor_jumps','error']
    print(summary.reindex(columns=cols).to_string(index=False))
    print('[report]',bundle)
    print('Original data unchanged:',manifest['original_unchanged'])

if __name__=='__main__': main()
