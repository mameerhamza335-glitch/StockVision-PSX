"""StockVision V4: point-in-time-oriented news, events and fundamentals development evaluation.
Run from project root. No changes to original dashboard, datasets or experiments.
No historical test outcomes are used for fitting, tuning or scoring.
"""
from __future__ import annotations
import argparse, json, sys, hashlib, time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

HORIZONS=(1,3,5,10,15,20)
EPS=1e-6
ROOT=Path.cwd()
if not (ROOT/'src'/'stockvision').is_dir(): ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))

def say(s): print(s,flush=True)
def dump(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(path)
def ratio(x,y): return float(x/y) if y else None
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def read_series(path, date_col, value_col, date_aliases, value_aliases):
    raw = pd.read_csv(path)
    norm = {str(c).strip().lower().replace(" ", "_").replace("-", "_"): c for c in raw.columns}
    def pick(explicit, aliases):
        if explicit is not None:
            if explicit not in raw.columns: raise ValueError(f"Column {explicit!r} absent from {path}: {list(raw.columns)}")
            return explicit
        for a in aliases:
            if a in norm: return norm[a]
        raise ValueError(f"Cannot identify column in {path}; columns={list(raw.columns)}. Supply explicit column flags.")
    dc, vc = pick(date_col, date_aliases), pick(value_col, value_aliases)
    # Parse ISO dates and other standard date formats; never silently guess ambiguous day/month strings.
    st = raw[dc].astype(str).str.strip()
    ambiguous = st.str.match(r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{4}$")
    if ambiguous.any():
        parts = st[ambiguous].str.extract(r"^(\d{1,2})[/.-](\d{1,2})")
        a, b = parts[0].astype(int), parts[1].astype(int)
        if ((a<=12)&(b<=12)&(a!=b)).any():
            raise ValueError(f"Ambiguous non-ISO dates in {path}; convert date column to YYYY-MM-DD in a separate copy first.")
    dt = pd.to_datetime(st, errors="coerce", format="mixed")
    vals = pd.to_numeric(raw[vc].astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip(), errors="coerce")
    x = pd.DataFrame({"date":dt, "value":vals})
    if x.isna().any().any() or not np.isfinite(x.value).all(): raise ValueError(f"Unparseable date/value in {path}; inspect source CSV.")
    x["date"] = x.date.dt.normalize()
    if x.groupby("date").value.nunique().gt(1).any(): raise ValueError(f"Conflicting values on same date: {path}")
    x = x.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    say(f"[external] {path.name}: {len(x)} dates, {x.date.min().date()} to {x.date.max().date()}, fields {dc}/{vc}")
    return x

def prepare(index_csv=None, policy_csv=None, index_date=None, index_close=None, policy_date=None, policy_rate=None):
    from stockvision.config import SETTINGS
    from stockvision.features.engineer import FeatureEngineer
    raw=SETTINGS.raw_dir/'psx_panel.csv'
    p=pd.read_csv(raw,parse_dates=['date']).sort_values(['symbol','date']).reset_index(drop=True)
    if p.duplicated(['symbol','date']).any(): raise ValueError('Duplicate symbol/date in raw panel.')
    p=p[p.groupby('symbol')['date'].transform('count')>=SETTINGS.min_rows_per_symbol].copy()
    # Targets are calculated on original sessions, BEFORE feature rows are dropped.
    g=p.groupby('symbol',sort=False)
    for h in HORIZONS:
        p[f'y_{h}']=np.log(g.adj_close.shift(-h)/p.adj_close)
        p[f'end_{h}']=g.date.shift(-h)
    targets=p[['symbol','date']+[c for h in HORIZONS for c in (f'y_{h}',f'end_{h}')]].copy()
    f=FeatureEngineer().build_panel(p).sort_values(['symbol','date']).reset_index(drop=True)
    # FeatureEngineer ordinarily preserves target columns. Merge explicitly for portability.
    f=f.drop(columns=[c for c in targets if c not in ('symbol','date') and c in f],errors='ignore').merge(targets,on=['symbol','date'],validate='one_to_one').sort_values(['symbol','date']).reset_index(drop=True)
    dates=np.sort(f.date.unique())  # original splitter dates, before finite-feature filtering
    base=list(FeatureEngineer.FEATURES)
    f[base]=f[base].replace([np.inf,-np.inf],np.nan)
    f=f.dropna(subset=base).reset_index(drop=True)
    g=f.groupby('symbol',sort=False)
    for w in (1,2,3,5): f[f'v2_lag_{w}']=g.ret_1.shift(w)
    for w in (10,20,60):
        mu=g.ret_1.transform(lambda x:x.rolling(w,min_periods=w).mean())
        sd=g.ret_1.transform(lambda x:x.rolling(w,min_periods=w).std())
        f[f'v2_z_{w}']=(f.ret_1-mu)/sd.replace(0,np.nan)
    f['v2_weekday']=f.date.dt.dayofweek
    f['v2_vol_ratio']=f.vol_5/f.vol_20.replace(0,np.nan)
    f['v2_sector']=f.symbol.map(SETTINGS.sectors).fillna('unknown')
    # Same-session cross-sectional features available after market close.
    # Leave the target stock out of market/sector aggregate values.
    for col in ('ret_1','ret_5','ret_20','vol_20','vol_ma_ratio','rsi_14'):
        for label, keys in [('market',['date']),('sector',['date','v2_sector'])]:
            gg=f.groupby(keys)[col]; n=gg.transform('count')-1
            other=(gg.transform('sum')-f[col])/n.replace(0,np.nan)
            f[f'v2_{label}_{col}']=other
            f[f'v2_rel_{label}_{col}']=f[col]-other
        f[f'v2_rank_{col}']=f.groupby('date')[col].rank(pct=True)
        # A singleton sector has no peer signal. Explicitly mark absence, then use
        # a neutral placeholder rather than passing all-NaN columns to per-stock fits.
        peer=f[f'v2_sector_{col}'].notna()
        f[f'v2_sector_available_{col}']=peer.astype(float)
        for c in (f'v2_sector_{col}',f'v2_rel_sector_{col}'):
            f[c]=f[c].fillna(0.)
    up=(f.ret_1>0).astype(float); gp=up.groupby(f.date)
    f['v2_breadth_loo']=(gp.transform('sum')-up)/(gp.transform('count')-1).replace(0,np.nan)
    # A fixed panel of selected companies is a proxy, not the official KSE-100.
    if index_csv:
        idx=read_series(index_csv,index_date,index_close,('date','trading_date','timestamp'),('close','closing_price','close_price','index_close','closing_index','index_value','closing','price','value','kse100'))
        price=idx.value
        if (price<=0).any(): raise ValueError('Index close must be positive.')
        rr=np.log(price/price.shift(1))
        for w in (1,5,10,20,60): idx[f'v3_kse_ret_{w}']=rr.rolling(w).sum()
        idx['v3_kse_vol_20']=rr.rolling(20).std()
        idx['v3_kse_vol_60']=rr.rolling(60).std()
        idx['v3_kse_dist_ma50']=price/price.rolling(50).mean()-1
        cols=['date']+[c for c in idx if c.startswith('v3_')]
        f=f.merge(idx[cols],on='date',how='left',validate='many_to_one')
        for w in (1,5,20): f[f'v3_kse_relative_{w}']=f[f'ret_{w}']-f[f'v3_kse_ret_{w}']
    if policy_csv:
        rate=read_series(policy_csv,policy_date,policy_rate,('effective_date','date','policy_date','decision_date','announcement_date'),('policy_rate','sbp_policy_rate','rate','policy_rate_pct','rate_pct','interest_rate','value'))
        if (rate.value<0).any() or (rate.value>100).any(): raise ValueError('Unexpected policy rate units/values.')
        # Conservative: use only observations strictly before the forecast date.
        rate=rate.rename(columns={'date':'policy_observed_date','value':'v3_policy_rate'})
        rate['v3_policy_last_change']=rate.v3_policy_rate.diff()
        f=pd.merge_asof(f.sort_values('date'),rate.sort_values('policy_observed_date'),left_on='date',right_on='policy_observed_date',direction='backward',allow_exact_matches=False)
        f['v3_policy_age_days']=(f.date-f.policy_observed_date).dt.days.astype(float)
        assert (f.policy_observed_date.dropna()<f.loc[f.policy_observed_date.notna(),'date']).all()
        f=f.sort_values(['symbol','date']).reset_index(drop=True)
    # Explicit stock indicators allow pooled models to learn differences.
    # Use known configured stock identities; no target-dependent encoding.
    for sym in sorted(f.symbol.unique()): f['v2_id_'+str(sym)]=(f.symbol==sym).astype(float)
    extra=[c for c in f if c.startswith(('v2_','v3_')) and c!='v2_sector']
    f[extra]=f[extra].replace([np.inf,-np.inf],np.nan)
    n=len(dates)
    if n<400: raise ValueError('Insufficient historical sessions for protocol.')
    # Preserve original 60/15/5/20 test boundary (integer rounding exactly as splitter).
    cutoff=int(n*.60)+int(n*.15)+int(n*.05)
    # Development only: two expanding folds followed by a frozen confirmation block.
    ends=[int(n*.50),int(n*.55),int(n*.60),int(n*.65),int(n*.70),int(n*.60)+int(n*.15),cutoff]
    if not all(a<b for a,b in zip(ends,ends[1:])): raise ValueError('Invalid boundaries.')
    blocks=[dates[:ends[0]]]+[dates[a:b] for a,b in zip(ends,ends[1:])]
    dev=f[f.date<dates[cutoff]]
    for c in ('v3_kse_ret_1','v3_policy_rate'):
        if c in f:
            coverage=float(dev[c].notna().mean()); say(f'[external coverage pretest] {c}: {coverage:.2%}')
            if coverage<.20: raise ValueError(f'{c} covers under 20% of development rows; inspect data before fitting.')
    return raw,f,base,base+extra,blocks,dates[cutoff],sorted(f.symbol.unique())

# V4 external data: conservative previous-calendar-day availability.
# Source dates are reported, not independently certified point-in-time vintages.
def dated(s):
    text=s.astype('string').str.strip()
    # Only unambiguous ISO calendar dates/timestamps; no guessing day/month.
    ok=text.str.match(r'^\d{4}-\d{2}-\d{2}(?:$|[ T])',na=False)
    # Convert explicit time zones to Pakistan time; naive dates are treated as
    # source-local calendar days, with no same-day usage.
    def one(x):
        try:
            t=pd.Timestamp(x)
            if pd.isna(t): return pd.NaT
            if t.tzinfo is not None: t=t.tz_convert('Asia/Karachi').tz_localize(None)
            return t.normalize()
        except (ValueError,TypeError,OverflowError): return pd.NaT
    out=pd.Series(pd.NaT,index=s.index,dtype='datetime64[ns]')
    out.loc[ok]=pd.to_datetime(text.loc[ok].map(one),errors='coerce')
    return out

def numeric(s):
    return pd.to_numeric(s.astype('string').str.replace(',','',regex=False),errors='coerce').astype(float).replace([np.inf,-np.inf],np.nan)

def add_v4(f, train_dates):
    f=f.copy().sort_values(['symbol','date']).reset_index(drop=True)
    syms=set(f.symbol.astype(str)); audit={}; sources={}
    root=ROOT/'data'; pp=root/'news'/'psxpert'
    def load(path, required):
        if not path.is_file():
            say(f'[v4 skip] {path.name}: missing'); return None
        x=pd.read_csv(path,low_memory=False)
        if not set(required)<=set(x): raise ValueError(f'{path}: missing {set(required)-set(x)}')
        sources[str(path.relative_to(ROOT))]=digest(path)
        audit[path.name]={'input_rows':len(x)}
        return x
    def info(path,x,dc):
        a=audit[path.name]; a['usable_rows']=len(x)
        a['first_date']=str(x[dc].min().date()) if len(x) else None
        a['last_date']=str(x[dc].max().date()) if len(x) else None
        say(f'[v4 source] {path.name}: {a}')
    def windows(events, prefix, value=None, market=False):
        # Counts/sums of actually archived events in [t-w,t), never current day.
        for w in (7,30,90):
            f[f'v4_{prefix}_count_{w}']=np.nan
            if value: f[f'v4_{prefix}_mean_{w}']=np.nan
        for sym,g in f.groupby('symbol',sort=False):
            e=events if market else events[events.symbol==sym]
            e=e.sort_values('event_date')
            if e.empty: continue
            ed=e.event_date.to_numpy(dtype='datetime64[ns]'); td=g.date.to_numpy(dtype='datetime64[ns]')
            hi=np.searchsorted(ed,td,side='left')
            observed=hi>0
            for w in (7,30,90):
                lo=np.searchsorted(ed,td-np.timedelta64(w,'D'),side='left')
                n=hi-lo
                f.loc[g.index,f'v4_{prefix}_count_{w}']=np.where(observed,n,np.nan)
                if value:
                    v=e[value].to_numpy(float); finite=np.isfinite(v)
                    cs=np.r_[0.,np.cumsum(np.where(finite,v,0.))]; cn=np.r_[0,np.cumsum(finite)]
                    den=cn[hi]-cn[lo]; result=np.full(len(g),np.nan)
                    np.divide(cs[hi]-cs[lo],den,out=result,where=den>0)
                    f.loc[g.index,f'v4_{prefix}_mean_{w}']=result
    p=pp/'harmonized_historical_fundamentals.csv'
    vals=['net_income','revenue','shareholders_equity','total_assets','operating_profit','operating_cash_flow','free_cash_flow','total_debt','eps_basic','net_interest_income','total_operating_income']
    x=load(p,['symbol','period_end_date','publication_date','is_estimated_publication','timestamp_confidence']+vals)
    if x is not None:
        x['symbol']=x.symbol.astype(str).str.strip().str.upper()
        x['pub']=dated(x.publication_date); x['period']=dated(x.period_end_date)
        # Unknown or estimated publication dates are excluded; confidence labels
        # are disclosed, not interpreted as verified source authenticity.
        a=audit[p.name]; a['confidence_labels']=x.timestamp_confidence.astype(str).value_counts().to_dict()
        a['estimated_flag_labels']=x.is_estimated_publication.astype(str).value_counts().to_dict()
        actual=x.is_estimated_publication.astype(str).str.strip().str.lower().isin(['false','0','0.0','no','n'])
        x=x[actual & x.symbol.isin(syms) & x.pub.notna() & x.period.notna() & (x.pub>=x.period)].copy()
        for c in vals: x[c]=numeric(x[c])
        # Do not arbitrarily choose conflicting same-symbol/same-period/same-day financial records.
        keys=['symbol','period','pub']; x=x.drop_duplicates(keys+vals)
        x=x[~x.duplicated(keys,keep=False)].sort_values(['symbol','pub','period'])
        x=x.drop_duplicates(['symbol','pub'],keep='last')
        # An older-period late report must not replace a newer fiscal period.
        x=x[x.period.eq(x.groupby('symbol').period.cummax())].copy()
        def div(n,d,positive=True):
            den=x[d].where(x[d]>0 if positive else x[d]!=0)
            return (x[n]/den).clip(-10,10)
        cols={'roe':div('net_income','shareholders_equity'),'roa':div('net_income','total_assets'),
              'margin':div('net_income','revenue'),'operating_margin':div('operating_profit','revenue'),
              'debt_assets':div('total_debt','total_assets'),'cashflow_assets':div('operating_cash_flow','total_assets'),
              'fcf_assets':div('free_cash_flow','total_assets'),'bank_margin':div('net_income','total_operating_income'),
              'interest_assets':div('net_interest_income','total_assets'),'eps':x.eps_basic}
        for c,v in cols.items(): x['v4_fund_'+c]=v
        cols=['v4_fund_'+c for c in cols]
        for c in cols+['v4_fund_age_days']: f[c]=np.nan
        for sym,g in f.groupby('symbol',sort=False):
            e=x[x.symbol==sym].sort_values('pub')
            if e.empty: continue
            j=pd.merge_asof(g[['date']].sort_values('date'),e[['pub']+cols],left_on='date',right_on='pub',direction='backward',allow_exact_matches=False)
            assert (j.loc[j.pub.notna(),'pub']<j.loc[j.pub.notna(),'date']).all()
            f.loc[g.index,cols]=j[cols].to_numpy()
            f.loc[g.index,'v4_fund_age_days']=(j.date-j.pub).dt.days.to_numpy(float)
        info(p,x,'pub')
    p=pp/'kse100_corporate_announcements.csv'
    x=load(p,['symbol','posting_date','announcement_title'])
    if x is not None:
        x['symbol']=x.symbol.astype(str).str.strip().str.upper(); x['event_date']=dated(x.posting_date)
        x=x[x.symbol.isin(syms)&x.event_date.notna()&x.announcement_title.notna()].copy()
        x['title_key']=x.announcement_title.astype(str).str.strip().str.lower()
        x=x[x.title_key.ne('')].drop_duplicates(['symbol','event_date','title_key'])
        info(p,x,'event_date'); windows(x,'announcements')
    p=root/'fundamentals'/'payouts_clean.csv'
    x=load(p,['symbol','announcement_date','dividend_per_share_pkr'])
    if x is not None:
        x['symbol']=x.symbol.astype(str).str.strip().str.upper(); x['event_date']=dated(x.announcement_date)
        x['dividend']=numeric(x.dividend_per_share_pkr)
        x=x[x.symbol.isin(syms)&x.event_date.notna()&x.dividend.notna()&(x.dividend>=0)].drop_duplicates(['symbol','event_date','dividend'])
        info(p,x,'event_date'); windows(x,'payout',value='dividend')
    p=pp/'financial_news_historical_2002_2026.csv'
    x=load(p,['headline','published_at','symbols_mentioned'])
    if x is not None:
        x['event_date']=dated(x.published_at); x['title_key']=x.headline.astype('string').str.strip().str.lower()
        x=x[x.event_date.notna()&x.title_key.notna()&x.title_key.ne('')].copy()
        # Deduplicate headline/date and preserve union of explicit ticker mentions.
        info(p,x,'event_date'); windows(x.drop_duplicates(['event_date','title_key']),'news_market',market=True)
        import re
        frames=[]
        for sym in sorted(syms):
            match=x.symbols_mentioned.astype('string').str.contains(r'(?<![A-Z0-9])'+re.escape(sym)+r'(?![A-Z0-9])',regex=True,na=False)
            y=x.loc[match,['event_date','title_key']].drop_duplicates().copy(); y['symbol']=sym; frames.append(y)
        mentions=pd.concat(frames,ignore_index=True); say(f'[v4 news ticker links] {len(mentions)} explicit links'); windows(mentions,'news_symbol')
    p=root/'news'/'cnh_psx_scored_finbert.csv'
    x=load(p,['date','headline','scope','key','sentiment'])
    if x is not None:
        x['event_date']=dated(x.date); x['sentiment']=numeric(x.sentiment)
        x['scope']=x.scope.astype(str).str.strip().str.lower(); x['symbol']=x.key.astype(str).str.strip().str.upper()
        x['title_key']=x.headline.astype('string').str.strip().str.lower()
        x=x[x.event_date.notna()&x.sentiment.between(-1,1)&x.title_key.notna()&x.title_key.ne('')].copy()
        info(p,x,'event_date'); say(f'[v4 FinBERT scopes] {x.scope.value_counts().to_dict()}')
        market=x[x.scope.isin(['market','global','marketwide','market-wide'])].drop_duplicates(['event_date','title_key'])
        company=x[x.scope.isin(['symbol','company','stock','ticker'])&x.symbol.isin(syms)].drop_duplicates(['symbol','event_date','title_key'])
        windows(market,'sent_market','sentiment',market=True); windows(company,'sent_symbol','sentiment')
    candidates=[c for c in f if c.startswith('v4_')]
    early=f.date.isin(train_dates); used=[]
    for c in candidates:
        f[c]=f[c].replace([np.inf,-np.inf],np.nan)
        cov=float(f.loc[early,c].notna().mean()); distinct=int(f.loc[early,c].nunique())
        # Predeclared filter: at least 5% early-training coverage and actual variation.
        keep=cov>=.05 and distinct>=2
        say(f'[v4 feature] {c}: early coverage={cov:.2%} unique={distinct} {"KEEP" if keep else "DROP"}')
        if keep: used.append(c)
    if not used: say('[v4 warning] No eligible added features; V4 comparison will be V3-only.')
    return f,used,audit,sources


def fold_data(f,blocks,h,which):
    # Each observation's full future target must fit inside its own block.
    # No horizon crosses a train/calibration/tuning/evaluation boundary.
    starts=[0,1,2] # training expands by one block per fold
    j=starts[which]
    ds=[np.concatenate(blocks[:j+1]),blocks[j+1],blocks[j+2],blocks[j+3]]
    # For the final fold, blocks 3/4/5 would be calibration/tuning/evaluation;
    # use the last four blocks instead so confirmation is 75-80%.
    if which==2: ds=[np.concatenate(blocks[:4]),blocks[4],blocks[5],blocks[6]]
    # Fold 0: 0-50 /50-55 /55-60 /60-65; fold 1: 0-55 /55-60 /60-65 /65-70.
    out=[]
    for d in ds:
        x=f[f.date.isin(d)&f[f'end_{h}'].isin(d)&np.isfinite(f[f'y_{h}'])].copy()
        x['y']=x[f'y_{h}']; x['up']=(x.y>0).astype(int)
        if len(x)<50 or x.up.nunique()!=2: raise ValueError(f'Insufficient rows or classes: h={h}, fold={which}.')
        out.append(x)
    for a,b in zip(out,out[1:]):
        assert a[f'end_{h}'].max()<b.date.min()
    return out

def logistic(): return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
def make_clf(name,jobs):
    if name.startswith('logistic'): return logistic()
    if name=='xgb_macro':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=180,max_depth=3,learning_rate=.035,subsample=.8,colsample_bytree=.8,reg_lambda=10,n_jobs=jobs,random_state=42,eval_metric='logloss')
    if name=='lgbm_macro':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=180,num_leaves=7,min_child_samples=100,learning_rate=.035,reg_lambda=10,n_jobs=jobs,random_state=42,verbosity=-1)
    if name=='cat_macro':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=180,depth=4,learning_rate=.04,l2_leaf_reg=10,thread_count=jobs,random_seed=42,verbose=False,allow_writing_files=False)
    if name=='hist_enhanced': return HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=7,min_samples_leaf=100,l2_regularization=5,learning_rate=.05,early_stopping=False,random_state=42)
    if name=='extra_enhanced': return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),ExtraTreesClassifier(n_estimators=160,max_depth=9,min_samples_leaf=35,n_jobs=jobs,random_state=42))
    raise ValueError(name)
def fit_clf(name,x,cols,jobs):
    if name.endswith('_v4'): name=name[:-3]
    if name=='logistic_recent':
        x=x[x.date>=x.date.max()-pd.DateOffset(years=5)]
        name='logistic_enhanced'
    if name=='stock_logistic':
        pooled=logistic().fit(x[cols],x.up); models={}
        for sym,g in x.groupby('symbol'):
            if len(g)>=100 and g.up.nunique()==2: models[str(sym)]=logistic().fit(g[cols],g.up)
        return {'pooled':pooled,'stocks':models}
    return {'pooled':make_clf(name,jobs).fit(x[cols],x.up),'stocks':{}}
def prob(m,x,cols):
    p=m['pooled'].predict_proba(x[cols])[:,1]
    for sym,sm in m['stocks'].items():
        ix=x.symbol.to_numpy()==sym
        if ix.any(): p[ix]=sm.predict_proba(x.loc[ix,cols])[:,1]
    return np.clip(p,EPS,1-EPS)
def logit(p):
    p=np.clip(p,EPS,1-EPS); return np.log(p/(1-p)).reshape(-1,1)
def fit_cal(kind,p,y):
    if kind=='raw': return None
    if kind=='sigmoid': return LogisticRegression(C=1,max_iter=1000).fit(logit(p),y)
    return IsotonicRegression(out_of_bounds='clip').fit(p,y)
def cal_prob(kind,model,p):
    if kind=='raw': return p
    if kind=='sigmoid': return model.predict_proba(logit(p))[:,1]
    return model.predict(p)
def metrics(y,p,t,margin=0):
    y=np.asarray(y,int); p=np.asarray(p,float); pred=p>=t
    keep=np.ones(len(y),bool) if margin==0 else np.abs(p-t)>=margin
    a=y[keep]; b=pred[keep]; count=len(a)
    up=int((a==1).sum()); down=int((a==0).sum())
    ba=None if not up or not down else float(.5*(b[a==1].mean()+(~b[a==0]).mean()))
    return {'rows':len(y),'covered':count,'coverage':ratio(count,len(y)),
      'accuracy':float((a==b).mean()) if count else None,'balanced_accuracy':ba,
      'up_coverage':ratio(up,int((y==1).sum())), 'non_up_coverage':ratio(down,int((y==0).sum())),
      'predicted_up_rate_covered':float(b.mean()) if count else None,
      'brier_all':float(np.mean((p-y)**2)), 'auc_all':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None}
def tune(y,p):
    y=np.asarray(y,int); grid=np.arange(.25,.751,.005); pos=y==1; neg=~pos
    scores=np.array([.5*((p[pos]>=t).mean()+(p[neg]<t).mean()) for t in grid]); good=np.flatnonzero(scores>=scores.max()-.002)
    runs=np.split(good,np.where(np.diff(good)>1)[0]+1); r=max(runs,key=lambda a:(len(a),-abs(grid[a[len(a)//2]]-.5)))
    return float(grid[r[(len(r)-1)//2]])
def eligible(m,min_cov):
    return (m['coverage']>=min_cov and m['covered']>=50 and m['balanced_accuracy'] is not None and min(m['up_coverage'] or 0,m['non_up_coverage'] or 0)>=min_cov/2 and .05<=m['predicted_up_rate_covered']<=.95)
def objective(m): return min(m['accuracy'],m['balanced_accuracy']) if m['balanced_accuracy'] is not None and m['accuracy'] is not None else -1

def select_margin(y,p,t,min_cov):
    # Choose a symmetric abstention margin using tuning data only. Quantile grid is fixed.
    options=np.unique(np.r_[0,np.quantile(np.abs(p-t),np.linspace(.1,.8,15))]); best=None
    for margin in options:
        m=metrics(y,p,t,float(margin))
        if eligible(m,min_cov):
            key=(objective(m),m['balanced_accuracy'],m['coverage'])
            if best is None or key>best[0]: best=(key,float(margin))
    return best[1] if best else 0.

def clf_specs(base,enhanced):
    proxy=[c for c in enhanced if not c.startswith(('v3_','v4_'))]
    macro=[c for c in enhanced if not c.startswith('v4_')]
    specs=[('logistic_base',base),('logistic_proxy',proxy)]+[(n,macro) for n in ('logistic_enhanced','stock_logistic','hist_enhanced','extra_enhanced','xgb_macro','lgbm_macro','cat_macro')]
    if len(enhanced)>len(macro):
        specs += [(n+'_v4',enhanced) for n in ('logistic_enhanced','stock_logistic','hist_enhanced','extra_enhanced','xgb_macro','lgbm_macro','cat_macro','logistic_recent')]
    return specs
def make_reg(name):
    if name=='ridge': return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),Ridge(alpha=100))
    return HistGradientBoostingRegressor(loss='absolute_error',max_iter=140,max_leaf_nodes=7,min_samples_leaf=100,l2_regularization=5,learning_rate=.05,early_stopping=False,random_state=42)
def reg_metrics(y,p):
    err=np.asarray(y)-p; mae=float(np.abs(err).mean()); base=float(np.abs(y).mean())
    return {'mae_log_return':mae,'rmse_log_return':float(np.sqrt((err**2).mean())),'persistence_mae':base,'skill_vs_persistence':1-mae/base if base else None}
def mean(vals): return float(np.mean(vals))

def horizon(f,base,enhanced,blocks,h,jobs,min_cov,out):
    cands={}; regs={}; specs=dict(clf_specs(base,enhanced)); methods=('raw','sigmoid','isotonic')
    for fold in (0,1):
        tr,ca,tu,ev=fold_data(f,blocks,h,fold)
        say(f'[h={h:02d}] walk-forward {fold+1}/2 | train={len(tr)} calibration={len(ca)} tune={len(tu)} selection={len(ev)}')
        for name,cols in specs.items():
            say(f'  [fit classifier] {name}')
            model=fit_clf(name,tr,cols,jobs); pc,pt,pe=(prob(model,x,cols) for x in (ca,tu,ev))
            for kind in methods:
                cm=fit_cal(kind,pc,ca.up); qt,qe=(cal_prob(kind,cm,p) for p in (pt,pe))
                for rule,t in [('fixed',.5),('tuned',tune(tu.up,qt))]:
                    margin=select_margin(tu.up,qt,t,min_cov)
                    full=metrics(ev.up,qe,t); selective=metrics(ev.up,qe,t,margin)
                    cands.setdefault((name,kind,rule),[]).append({'fold':fold+1,'threshold':t,'margin':margin,'full':full,'selective':selective})
        for name in ('ridge','hist','ridge_v4','hist_v4','persistence'):
            say(f'  [fit regressor] {name}')
            if name=='persistence': pred=np.zeros(len(ev)); factors=(0.,)
            else:
                rc=[c for c in enhanced if not c.startswith('v4_')] if not name.endswith('_v4') else enhanced
                m=make_reg(name.removesuffix('_v4')).fit(tr[rc],tr.y); pred=m.predict(ev[rc]); factors=(.25,.5,1.)
            for factor in factors: regs.setdefault((name,factor),[]).append(reg_metrics(ev.y,pred*factor))
    def fullkey(k):
        ms=[r['full'] for r in cands[k]]
        return (mean([m['balanced_accuracy'] for m in ms]),mean([m['accuracy'] for m in ms]),-mean([m['brier_all'] for m in ms]))
    def selkey(k):
        ms=[r['selective'] for r in cands[k]]
        return (mean([objective(m) for m in ms]),mean([m['balanced_accuracy'] for m in ms]),mean([m['coverage'] for m in ms]))
    fullwinner=max(cands,key=fullkey)
    valid=[k for k in cands if all(eligible(r['selective'],min_cov) for r in cands[k])]
    selwinner=max(valid,key=selkey) if valid else None
    rwinner=min(regs,key=lambda k:mean([m['mae_log_return'] for m in regs[k]]))
    tr,ca,tu,ev=fold_data(f,blocks,h,2)
    say(f'[h={h:02d}] frozen configuration confirmation | train={len(tr)} cal={len(ca)} tune={len(tu)} confirm={len(ev)}')
    latest=f.sort_values('date').groupby('symbol',sort=True).tail(1).sort_values('symbol').copy()
    forecasts=latest[['symbol','date','adj_close']].rename(columns={'date':'as_of'}).copy()
    forecasts['as_of']=forecasts.as_of.dt.strftime('%Y-%m-%d')
    predictions=ev[['symbol','date',f'end_{h}','y','up']].copy()
    result={'horizon_sessions':h,'walk_forward_candidates':[{'model':k[0],'calibration':k[1],'rule':k[2],'folds':v} for k,v in cands.items()],
      'regression_candidates':[{'model':k[0],'factor':k[1],'folds':v} for k,v in regs.items()],
      'confirmation_rows':len(ev),'confirmation_feature_dates':[str(ev.date.min().date()),str(ev.date.max().date())],
      'confirmation_baseline':{'always_non_up_accuracy':float((ev.up==0).mean()),'majority_accuracy':float(max(ev.up.mean(),1-ev.up.mean())),'balanced_accuracy':.5},'minimum_selective_coverage':min_cov}
    bundle={}; cached={}
    for tag,key in [('full',fullwinner),('selective',selwinner)]:
        if key is None: result[tag]=None; continue
        name,kind,rule=key; cols=specs[name]
        if name not in cached: cached[name]=fit_clf(name,tr,cols,jobs)
        m=cached[name]; cm=fit_cal(kind,prob(m,ca,cols),ca.up)
        qt=cal_prob(kind,cm,prob(m,tu,cols)); qe=cal_prob(kind,cm,prob(m,ev,cols)); ql=cal_prob(kind,cm,prob(m,latest,cols))
        t=.5 if rule=='fixed' else tune(tu.up,qt)
        margin=select_margin(tu.up,qt,t,min_cov) if tag=='selective' else 0.
        met=metrics(ev.up,qe,t,margin)
        met['target_60_met']=bool(objective(met)>=.60 and (tag=='full' or eligible(met,min_cov)))
        per={}
        for sym,g in ev.groupby('symbol'):
            ix=ev.symbol.to_numpy()==sym; per[str(sym)]=metrics(g.up,qe[ix],t,margin)
        result[tag]={'model':name,'calibration':kind,'rule':rule,'threshold':t,'margin':margin,'confirmation':met,'per_symbol':per}
        def signals(q): return np.where(np.abs(q-t)>=margin,np.where(q>=t,'UP','NON-UP'),'NO CLEAR SIGNAL')
        predictions[tag+'_p_up']=qe; predictions[tag+'_signal']=signals(qe)
        forecasts[tag+'_p_up']=ql; forecasts[tag+'_signal']=signals(ql)
        bundle[tag]={'model':m,'features':cols,'calibrator':cm,'calibration':kind,'threshold':t,'margin':margin}
    name,factor=rwinner
    rc=[c for c in enhanced if not c.startswith('v4_')] if not name.endswith('_v4') else enhanced
    rm=None if name=='persistence' else make_reg(name.removesuffix('_v4')).fit(tr[rc],tr.y)
    pr=np.zeros(len(ev)) if rm is None else rm.predict(ev[rc])*factor
    pl=np.zeros(len(latest)) if rm is None else rm.predict(latest[rc])*factor
    result['regression']={'model':name,'factor':factor,'confirmation':reg_metrics(ev.y,pr)}
    predictions['predicted_log_return']=pr; forecasts['predicted_log_return']=pl
    forecasts['predicted_simple_return_pct']=100*np.expm1(pl)
    forecasts['predicted_adjusted_price_pkr']=forecasts.adj_close*np.exp(pl)
    result['mixed_nonzero_rate_full']=float(np.mean((pr!=0)&((pr>0)!=(predictions.full_signal.to_numpy()=='UP'))))
    bundle['regression']={'model':rm,'factor':factor,'features':rc}
    d=out/f'horizon_{h:02d}'; d.mkdir()
    dump(d/'report.json',result); predictions.to_csv(d/'confirmation_predictions.csv',index=False); forecasts.to_csv(d/'latest_candidate_forecasts.csv',index=False)
    joblib.dump(bundle,d/'candidate_models.joblib',compress=3)
    say(f'[h={h:02d}] saved | full BA={result["full"]["confirmation"]["balanced_accuracy"]:.2%}')
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--horizons',nargs='+',type=int,choices=HORIZONS,default=list(HORIZONS))
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--min-coverage',type=float,default=.30)
    ap.add_argument('--index-csv',type=Path,help='Optional local KSE-100 history CSV with date,close columns; never downloaded automatically.')
    ap.add_argument('--policy-csv',type=Path,default=ROOT/'data/fundamentals/sbp_policy_rate.csv')
    ap.add_argument('--index-date'); ap.add_argument('--index-close'); ap.add_argument('--policy-date'); ap.add_argument('--policy-rate')
    ap.add_argument('--audit-only',action='store_true',help='Validate and print source columns and coverage without training.')
    args=ap.parse_args()
    if args.index_csv is None: args.index_csv=ROOT/'data/fundamentals/kse100_index_history.csv'
    if args.jobs<1 or not .1<=args.min_coverage<=1: ap.error('jobs >=1; coverage between .1 and 1')
    raw,f,base,enhanced,blocks,test_start,syms=prepare(args.index_csv,args.policy_csv,args.index_date,args.index_close,args.policy_date,args.policy_rate)
    f,added,source_audit,source_hashes=add_v4(f,blocks[0]); enhanced=enhanced+added
    if args.audit_only:
        say(f'[audit] {len(f)} feature rows; {len(enhanced)} model features; no models trained.'); return
    out=ROOT/'results'/'accuracy_upgrade_v4'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    manifest={'horizons':list(dict.fromkeys(args.horizons)),'data_sha256':digest(raw),'historical_test_start':str(pd.Timestamp(test_start).date()),'symbols':syms,'market_features':'Leave-one-out selected-stock market/sector proxies'+(' plus supplied index CSV' if args.index_csv else '; no official KSE-100 series supplied'),
      'index_sha256':digest(args.index_csv),'policy_sha256':digest(args.policy_csv), 'external_features':'KSE-100 same-session closing data; SBP strictly prior dated observations. Publication dates/revisions not independently verified.','minimum_selective_coverage':args.min_coverage,'protocol':'Two expanding development folds; each uses disjoint training, calibration, tuning, and selection blocks. Freeze candidate family, calibration and rule before refitting on pre-confirmation blocks; evaluate historical 75-80% block. All targets purged at horizon boundaries. No original 80-100% test outcomes scored or used for selection.',
      'v4_source_audit':source_audit,'v4_source_hashes':source_hashes,'v4_features':added,'limitations':['Confirmation period was already examined by V1; V4 is exploratory; V2 and V3 also examined this period, not a new independent holdout.','Overlapping long-horizon outcomes are correlated; row counts are not independent trials.','Latest predictions are experimental adjusted-price forecasts, not live trading quotes. No evidence gate or prediction interval has been validated for these candidates.','Same-day features assume all selected stocks/index closing data are available before forecasting.','V4 uses strictly earlier reported dates; estimated/unknown fundamental publication flags excluded. Source authenticity, restatements/vintages, timestamp confidence and archive completeness not independently verified. News zero counts reflect archive counts, not proven absence of news. Financial ratios without publication dates excluded. Policy date must represent actual known/effective rate, not retrospective period label.']}
    dump(out/'manifest.json',manifest); say(f'[save folder] {out}'); say(f'[data] {len(f)} rows, {len(syms)} stocks, test boundary {manifest["historical_test_start"]}')
    for i,b in enumerate(blocks): say(f'[block {i}] {pd.Timestamp(b[0]).date()} to {pd.Timestamp(b[-1]).date()} | {len(b)} dates')
    rows=[]; started=time.monotonic()
    with threadpool_limits(limits=args.jobs):
        for h in manifest['horizons']:
            r=horizon(f,base,enhanced,blocks,h,args.jobs,args.min_coverage,out)
            m=r['full']['confirmation']; s=r['selective']['confirmation'] if r['selective'] else {}
            rows.append({'horizon_sessions':h,'full_model':r['full']['model'],'full_calibration':r['full']['calibration'],'full_accuracy':m['accuracy'],'full_balanced_accuracy':m['balanced_accuracy'],'full_target_60':m['target_60_met'],'selective_model':r['selective']['model'] if r['selective'] else None,'selective_accuracy':s.get('accuracy'),'selective_balanced_accuracy':s.get('balanced_accuracy'),'selective_coverage':s.get('coverage'),'selective_target_60':s.get('target_60_met',False),'regressor':r['regression']['model'],'shrinkage':r['regression']['factor'],'regression_skill':r['regression']['confirmation']['skill_vs_persistence'],'baseline_majority_accuracy':r['confirmation_baseline']['majority_accuracy']})
            dump(out/'summary.json',rows); pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
            say(f'[progress] {len(rows)}/{len(manifest["horizons"])} horizons complete; elapsed {(time.monotonic()-started)/60:.1f} minutes')
    say('\n===== V4 UPGRADE SUMMARY ====='); say(pd.DataFrame(rows).to_string(index=False)); say(f'\n[save] {out}'); say('Original dashboard unchanged. Do not promote based on exploratory confirmation alone.')

if __name__=='__main__': main()
