"""Download candidate macro series to a new folder; never overwrite PSX files.
Daily bar dates are source dates, NOT verified publication timestamps.
No model training or test scoring is performed.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import pandas as pd
import numpy as np
import yfinance as yf

SERIES = {'usd_pkr':'PKR=X','wti_oil':'CL=F','brent_oil':'BZ=F','gold':'GC=F','sp500':'^GSPC','vix':'^VIX','dollar_index':'DX-Y.NYB'}
START='2007-01-01'
BOUNDARY=pd.Timestamp('2023-03-21')

def normalize(frame):
    if frame.empty or 'Close' not in frame: raise ValueError('No daily Close data returned')
    idx=pd.DatetimeIndex(frame.index)
    if idx.tz is not None: idx=idx.tz_localize(None)
    out=pd.DataFrame({'date':idx.normalize(),'close':pd.to_numeric(frame['Close'],errors='coerce').to_numpy()})
    out=out.dropna().loc[lambda x: np.isfinite(x.close)].sort_values('date').drop_duplicates('date',keep='last')
    if out.empty: raise ValueError('No finite closes')
    return out

def main():
    root=Path(__file__).resolve().parent
    panel=root/'data/raw/psx_panel.csv'
    dates=pd.to_datetime(pd.read_csv(panel,usecols=['date'])['date'],errors='coerce').dropna().drop_duplicates().sort_values()
    dates=dates[dates<BOUNDARY].reset_index(drop=True)
    if dates.empty: raise ValueError('No pretest stock dates')
    run=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    dest=root/'data'/'macro_v6'/run; dest.mkdir(parents=True,exist_ok=False)
    report=[]
    for name,ticker in SERIES.items():
        print(f'[download] {name}: {ticker}',flush=True)
        try:
            raw=yf.Ticker(ticker).history(start=START,interval='1d',auto_adjust=False,actions=False,timeout=25,raise_errors=True)
            df=normalize(raw)
            # Drop current source date to avoid saving an incomplete daily candle.
            df=df[df.date < pd.Timestamp(datetime.now(timezone.utc).date())]
            if df.empty: raise ValueError('No completed historical dates')
            df.to_csv(dest/f'{name}.csv',index=False,date_format='%Y-%m-%d')
            # Strict prior source date, no same-date global closing prices; cap staleness.
            aligned=pd.merge_asof(pd.DataFrame({'date':dates}),df.rename(columns={'date':'source_date'}),left_on='date',right_on='source_date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=7))
            cov=100*aligned.close.notna().mean()
            r={'name':name,'ticker':ticker,'status':'ok','rows':len(df),'first_date':str(df.date.min().date()),'last_date':str(df.date.max().date()),'pretest_prior_date_coverage_pct':round(cov,2),'nonpositive_closes':int((df.close<=0).sum()),'long_gaps_over_7_days':int((df.date.diff().dt.days>7).sum())}
        except Exception as e:
            r={'name':name,'ticker':ticker,'status':'failed','error':str(e)[:500]}
        report.append(r); print(json.dumps(r),flush=True)
    (dest/'manifest.json').write_text(json.dumps({'source':'Yahoo Finance via yfinance','retrieved_utc':datetime.now(timezone.utc).isoformat(),'pretest_end_exclusive':str(BOUNDARY.date()),'notes':'No price repair. Futures are vendor continuous/front-month series; roll effects and nonpositive oil prices need handling. Prior source date coverage is not a verified timestamp audit. No model fitted.','series':report},indent=2),encoding='utf-8')
    print('\n===== V6 MACRO DATA AUDIT =====')
    print(pd.DataFrame(report).fillna('').to_string(index=False))
    print('[save]',dest)
    print('Original project data and dashboard unchanged.')

if __name__=='__main__': main()
