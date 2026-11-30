"""Read-only evidence export for StockVision. Run from project root."""
from pathlib import Path
import zipfile
import pandas as pd
import numpy as np

root = Path.cwd()
raw = root / 'data/raw/psx_panel.csv'
if not raw.is_file():
    raise SystemExit('Run from StockVision project root: data/raw/psx_panel.csv not found')
out = root / 'results/data_validation'
out.mkdir(parents=True, exist_ok=True)
p = pd.read_csv(raw, parse_dates=['date']).sort_values(['symbol','date']).reset_index(drop=True)
for c in ['close','adj_close','volume']:
    p[c] = pd.to_numeric(p[c], errors='coerce')
for c in ['close','adj_close']:
    p[c+'_logret'] = np.log(p[c].where(p[c]>0)).groupby(p.symbol).diff()
p['adjustment_factor'] = p.adj_close / p.close.where(p.close>0)
p['factor_log_change'] = np.log(p.adjustment_factor.where(p.adjustment_factor>0)).groupby(p.symbol).diff()
# A broad evidence flag, not a correction or a verified corporate action.
flag = p[['close_logret','adj_close_logret','factor_log_change']].abs().ge(np.log(1.3)).any(axis=1)
events = p.loc[flag].copy()
events.insert(0,'event_id',range(1,len(events)+1))
events.to_csv(out/'price_jump_candidates.csv',index=False)
context=[]
for r in events.itertuples():
    q=p[(p.symbol==r.symbol)&(p.date.between(r.date-pd.Timedelta(days=14),r.date+pd.Timedelta(days=14)))].copy()
    q.insert(0,'event_id',r.event_id); q.insert(1,'event_date',r.date)
    context.append(q)
if context: pd.concat(context,ignore_index=True).to_csv(out/'price_context.csv',index=False)
else: pd.DataFrame(columns=['event_id','event_date']+list(p.columns)).to_csv(out/'price_context.csv',index=False)
daily=p.groupby('date').agg(symbol_count=('symbol','nunique'),volume_total=('volume',lambda x:x.sum(min_count=1)),positive_volume=('volume',lambda x:(x>0).sum()),missing_volume=('volume',lambda x:x.isna().sum())).reset_index()
idx=root/'data/fundamentals/kse100_index_history.csv'
if idx.is_file():
    k=pd.read_csv(idx,parse_dates=['date']).sort_values('date').drop_duplicates('date',keep='last')
    k['index_close']=pd.to_numeric(k.close,errors='coerce'); k['index_logret']=np.log(k.index_close.where(k.index_close>0)).diff()
    daily=daily.merge(k[['date','index_close','index_logret']],on='date',how='left')
daily.to_csv(out/'session_evidence.csv',index=False)
files=[('data/news/psxpert/kse100_corporate_announcements.csv','posting_date'),('data/news/psxpert/kse100_corporate_payouts_2001_2026.csv','announcement_date'),('data/fundamentals/payouts_clean.csv','announcement_date')]
for name,datecol in files:
    path=root/name
    if not path.is_file():
        print('[missing]',name); continue
    a=pd.read_csv(path,low_memory=False)
    if not {'symbol',datecol}.issubset(a.columns):
        print('[unexpected schema]',name); continue
    a[datecol]=pd.to_datetime(a[datecol],errors='coerce',utc=True).dt.tz_convert('Asia/Karachi').dt.tz_localize(None).dt.normalize()
    a['symbol']=a.symbol.astype(str).str.strip().str.upper()
    a=a[a.symbol.isin(p.symbol.unique())].copy()
    matches=[]
    for r in events.itertuples():
        q=a[(a.symbol==r.symbol)&a[datecol].between(r.date-pd.Timedelta(days=120),r.date+pd.Timedelta(days=30))].copy()
        q.insert(0,'event_id',r.event_id); q.insert(1,'event_date',r.date); matches.append(q)
    filename=path.stem+'_matches.csv'
    (pd.concat(matches,ignore_index=True) if matches else pd.DataFrame(columns=['event_id','event_date']+list(a.columns))).to_csv(out/filename,index=False)
    print('[source]',name,'matched rows',sum(len(x) for x in matches))
print('[audit] rows',len(p),'jump candidates',len(events),'all-zero observed sessions',int(((daily.volume_total==0)&(daily.missing_volume==0)).sum()))
# Archive only generated evidence files, no secrets or original model artifacts.
archive=root/'StockVision_Validation.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(out.glob('*.csv')): z.write(f,f.name)
print('[saved]',archive)
print('Original data unchanged. Candidates require source verification; no automatic repair.')
