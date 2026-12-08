"""Independent StockVision next-session upgrade experiment. Run from project root.
Does not overwrite existing results, model files, dashboard, or source code.
Default: development-only selection and confirmation; --evaluate-test is separate.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
if not (ROOT / 'src' / 'stockvision').exists():
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'src'))
SEEDS = (42, 123, 456)
EPS = 1e-7


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def prepare():
    from stockvision.config import SETTINGS
    from stockvision.features.engineer import FeatureEngineer, ChronologicalSplitter
    raw = SETTINGS.raw_dir / 'psx_panel.csv'
    panel = pd.read_csv(raw, parse_dates=['date'])
    panel = panel[panel.groupby('symbol')['date'].transform('count') >= SETTINGS.min_rows_per_symbol]
    f = FeatureEngineer().build_panel(panel).sort_values(['symbol','date']).copy()
    base = list(FeatureEngineer.FEATURES)
    f[base] = f[base].replace([np.inf,-np.inf], np.nan)
    f = f.reset_index(drop=True)
    g = f.groupby('symbol', sort=False)
    for k in (1,2,3,5):
        f[f'upgrade_lag_{k}'] = g['ret_1'].shift(k)
    for w in (10,20,60):
        mean = g['ret_1'].transform(lambda x: x.rolling(w, min_periods=w).mean())
        std = g['ret_1'].transform(lambda x: x.rolling(w, min_periods=w).std())
        f[f'upgrade_z_{w}'] = (f['ret_1']-mean)/std.replace(0,np.nan)
    f['upgrade_vol_ratio'] = f['vol_5'] / f['vol_20'].replace(0,np.nan)
    f['upgrade_weekday'] = f['date'].dt.dayofweek
    f['upgrade_breadth'] = (f['ret_1']>0).groupby(f['date']).transform('mean')
    for col in ('ret_1','ret_5','ret_20','vol_20','vol_ma_ratio','rsi_14'):
        gg = f.groupby('date')[col]
        f[f'upgrade_rel_{col}'] = f[col] - gg.transform('mean')
        f[f'upgrade_rank_{col}'] = gg.rank(pct=True)
    extra = [c for c in f.columns if c.startswith('upgrade_')]
    f[extra] = f[extra].replace([np.inf,-np.inf],np.nan)
    original = ChronologicalSplitter(SETTINGS.split).split(f)
    for key in ('train','validation','calibration','test'):
        original[key] = original[key].dropna(subset=base).copy()
    # Keep the original train and test boundary. Divide the original validation
    # into chronological calibration, tuning and candidate-selection blocks.
    v = original['validation']
    dates = np.sort(v['date'].unique())
    if len(dates) < 60:
        raise RuntimeError('Insufficient validation dates.')
    blocks = np.array_split(dates,3)
    def block(ds):
        return v[v['date'].isin(ds) & v['target_date'].isin(ds)].copy()
    splits = {'train':original['train'], 'calibration':block(blocks[0]),
              'tuning':block(blocks[1]), 'selection':block(blocks[2]),
              'confirmation':original['calibration'],
              'test':original['test'].dropna(subset=['target_return']).copy()}
    for k, x in splits.items():
        if x.empty or (k!='test' and x['target_up'].nunique()!=2):
            raise RuntimeError(f'Insufficient observations/classes in {k}')
    prev = None
    for k,x in splits.items():
        if prev is not None and not prev < x['date'].min():
            raise RuntimeError(f'Overlapping chronological blocks at {k}')
        prev=x['target_date'].max()
    latest = f.dropna(subset=base).sort_values('date').groupby('symbol',sort=True).tail(1).copy()
    return raw, splits, latest, base, base+extra


def raw_prob(model, x):
    if hasattr(model,'predict_up_probability'):
        p=model.predict_up_probability(x)
    else:
        p=model.predict_proba(x)[:, list(model.classes_).index(1)]
    return np.clip(np.asarray(p,float),0,1)


def ret_pred(model,x):
    return np.asarray(model.predict_return(x) if hasattr(model,'predict_return') else model.predict(x),float)


def logit(p):
    p=np.clip(p,EPS,1-EPS)
    return np.log(p/(1-p)).reshape(-1,1)


def fit_cal(kind, p, y):
    if kind=='raw': return None
    if kind=='sigmoid': return LogisticRegression(C=1.0, max_iter=1000).fit(logit(p),y)
    return IsotonicRegression(out_of_bounds='clip').fit(p,y)


def apply_cal(kind, cal,p):
    if kind=='raw': return p
    if kind=='sigmoid': return cal.predict_proba(logit(p))[:,1]
    return np.asarray(cal.predict(p),float)


def tune(p,y):
    # Equal weight to up and non-up classes; plateau avoids a one-point spike.
    grid=np.round(np.arange(0.3,0.7001,0.001),3)
    y=np.asarray(y,dtype=bool)
    positive=y.sum(); negative=(~y).sum()
    scores=np.array([0.5*((p[y]>=t).sum()/positive+(p[~y]<t).sum()/negative) for t in grid])
    good=np.flatnonzero(scores>=scores.max()-0.002)
    runs=np.split(good,np.where(np.diff(good)>1)[0]+1)
    run=max(runs,key=lambda r:(len(r),-abs(grid[r[len(r)//2]]-.5)))
    return float(grid[run[(len(run)-1)//2]])


def cls_metrics(y,p,t):
    y=np.asarray(y,int); pred=(p>=t).astype(int)
    return {'accuracy':float(accuracy_score(y,pred)), 'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'brier':float(brier_score_loss(y,p)), 'auc':float(roc_auc_score(y,p)),
            'predicted_up_rate':float(pred.mean()), 'actual_up_rate':float(y.mean()),
            'unique_probabilities_6dp':int(len(np.unique(np.round(p,6))))}


def reg_metrics(y,p):
    return {'mae_log_return':float(np.mean(np.abs(np.asarray(y)-p))),
            'rmse_log_return':float(np.sqrt(np.mean((np.asarray(y)-p)**2)))}


def baseline(x):
    y=x['target_up'].to_numpy(int)
    return {'always_non_up_accuracy':float((y==0).mean()), 'balanced_accuracy':0.5,
            'persistence_mae_log_return':float(np.mean(np.abs(x['target_return'])))}


def assess(bundle,x):
    c=bundle['classifier']; r=bundle['regressor']
    p=apply_cal(c['calibration'],c['calibrator'],raw_prob(c['model'],x[c['features']]))
    rr=ret_pred(r['model'],x[r['features']])*r['factor']
    y=x['target_up'].to_numpy(int)
    cm=cls_metrics(y,p,c['threshold']); rm=reg_metrics(x['target_return'],rr)
    per={}
    for sym in x['symbol'].unique():
        idx=x['symbol'].to_numpy()==sym
        if len(np.unique(y[idx]))<2: continue
        per[str(sym)]={'rows':int(idx.sum()),'accuracy':float(accuracy_score(y[idx],p[idx]>=c['threshold'])),
                       'balanced_accuracy':float(balanced_accuracy_score(y[idx],p[idx]>=c['threshold']))}
    return {'direction':cm,'regression':rm,'baseline':baseline(x),'per_symbol':per,
            'mixed_nonzero_rate':float(np.mean((rr!=0)&((rr>0)!=(p>=c['threshold']))))}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--evaluate-test',action='store_true',help='Evaluate frozen selection on historical test, without refitting.')
    ap.add_argument('--quick',action='store_true',help='Skip original 3-seed stacking; useful for smoke runs only.')
    args=ap.parse_args()
    raw,s,latest,base,extra=prepare()
    out=ROOT/'results'/'accuracy_upgrade'; out.mkdir(parents=True,exist_ok=True)
    mode='quick' if args.quick else 'full'
    folder=out/mode; folder.mkdir(exist_ok=True)
    bundle_path=folder/'selected_models.joblib'
    digest=sha(raw)
    if args.evaluate_test:
        if not bundle_path.exists(): raise SystemExit('Run development experiment first.')
        b=joblib.load(bundle_path)
        if digest!=b['data_sha256']: raise SystemExit('Raw panel changed. Do not reuse frozen evaluation on changed panel.')
        dest=folder/'historical_test_report.json'
        if dest.exists(): raise SystemExit(f'Test report already exists: {dest}. Do not repeatedly tune on test.')
        res=assess(b,s['test']); dest.write_text(json.dumps(res,indent=2),encoding='utf-8')
        print(json.dumps(res,indent=2)); return
    if bundle_path.exists() or (folder/'development_report.json').exists():
        raise SystemExit(f'Existing upgrade run at {folder}. Archive this folder before a new run; original research is not overwritten.')
    for k in ('train','calibration','tuning','selection','confirmation'):
        x=s[k]; print(f'[split] {k}: {len(x)} rows {x.date.min().date()} -> {x.date.max().date()}',flush=True)
    tr,ca,tu,se,co=(s[k] for k in ('train','calibration','tuning','selection','confirmation'))
    yc,yt,ys=(x['target_up'].to_numpy(int) for x in (ca,tu,se))
    classifiers=[]; regressors=[]; ct=[]; rt=[]
    # Classifiers and regressors selected separately. No confirmation labels used in selection.
    def evaluate_classifier(name,model,features):
        print(f'[classifier] {name}',flush=True)
        pc,pt,ps=(raw_prob(model,x[features]) for x in (ca,tu,se))
        for method in ('raw','sigmoid','isotonic'):
            cal=fit_cal(method,pc,yc)
            ptu=apply_cal(method,cal,pt); pse=apply_cal(method,cal,ps)
            for rule,t in [('fixed_0.5',0.5),('tuned',tune(ptu,yt))]:
                metrics=cls_metrics(ys,pse,t)
                entry={'name':name,'calibration':method,'rule':rule,'threshold':t,'selection':metrics,
                       'tuning':cls_metrics(yt,ptu,t)}
                ct.append(entry)
                classifiers.append({**entry,'model':model,'features':features,'calibrator':cal})
        print(f'  raw unique latest: {len(np.unique(np.round(raw_prob(model,latest[features]),6)))}',flush=True)
    def evaluate_regressor(name,model,features):
        print(f'[regressor] {name}',flush=True)
        pred=ret_pred(model,se[features])
        for factor in (0.25,0.5,1.0):
            entry={'name':name,'factor':factor,'selection':reg_metrics(se['target_return'],pred*factor)}
            rt.append(entry); regressors.append({**entry,'model':model,'features':features})
    with threadpool_limits(limits=4):
        if not args.quick:
            from stockvision.models.forecasters import SeedEnsembleForecaster, make_stacking
            print('[fit] original unshrunk stacking, 3 seeds',flush=True)
            stack=SeedEnsembleForecaster(make_stacking,SEEDS).fit(tr[base],tr['target_return'],tr['target_up'])
            evaluate_classifier('Original stacking',stack,base); evaluate_regressor('Original stacking',stack,base)
        c_specs=[('Logistic / base',make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=1500)),base),
                 ('Logistic / enhanced',make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=1500)),extra),
                 ('Extra Trees / enhanced',make_pipeline(SimpleImputer(strategy='median'),ExtraTreesClassifier(n_estimators=300,max_depth=8,min_samples_leaf=40,n_jobs=4,random_state=42)),extra),
                 ('HistGradient / shallow',HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=7,learning_rate=.035,min_samples_leaf=100,l2_regularization=5,early_stopping=False,random_state=42),extra),
                 ('HistGradient / medium',HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=15,learning_rate=.035,min_samples_leaf=100,l2_regularization=5,early_stopping=False,random_state=42),extra)]
        for name,model,features in c_specs:
            print(f'[fit] {name}',flush=True); model.fit(tr[features],tr['target_up']); evaluate_classifier(name,model,features)
        r_specs=[('Ridge / enhanced',make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=100)),extra),
                 ('HistGradient regression / enhanced',HistGradientBoostingRegressor(loss='absolute_error',max_iter=180,max_leaf_nodes=7,learning_rate=.035,min_samples_leaf=100,l2_regularization=5,early_stopping=False,random_state=42),extra)]
        for name,model,features in r_specs:
            print(f'[fit] {name}',flush=True); model.fit(tr[features],tr['target_return']); evaluate_regressor(name,model,features)
        def ckey(x):
            z=x['selection']; return (z['balanced_accuracy'],z['accuracy'],-z['brier'])
        wc=max(classifiers,key=ckey); wr=min(regressors,key=lambda x:x['selection']['mae_log_return'])
        b={'classifier':wc,'regressor':wr,'data_sha256':digest}
        confirmation=assess(b,co)
        print('[confirmation] frozen selection',flush=True)
        p=apply_cal(wc['calibration'],wc['calibrator'],raw_prob(wc['model'],latest[wc['features']]))
        rr=ret_pred(wr['model'],latest[wr['features']])*wr['factor']
        forecasts=[]
        for j,(_,row) in enumerate(latest.iterrows()):
            direction='UP' if p[j]>=wc['threshold'] else 'NON-UP'
            regdir='UP' if rr[j]>0 else 'DOWN' if rr[j]<0 else 'FLAT'
            forecasts.append({'symbol':str(row.symbol),'as_of':str(row.date.date()),'adjusted_close_pkr':float(row.adj_close),
                'predicted_adjusted_price_pkr':float(row.adj_close*np.exp(rr[j])), 'predicted_log_return':float(rr[j]),
                'predicted_simple_return_pct':float(100*np.expm1(rr[j])), 'prob_up':float(p[j]),'direction':direction,
                'regressor_direction':regdir,'mixed_signals':bool(rr[j]!=0 and ((rr[j]>0)!=(direction=='UP')))})
    direction=confirmation['direction']
    summary={'protocol':'Train -> calibration -> tuning -> selection -> confirmation; no test outcomes used in development selection. Historical test previously existed and is not a new prospective holdout.',
             'quick':args.quick,'data_sha256':digest,
             'split_rows':{k:len(s[k]) for k in ('train','calibration','tuning','selection','confirmation')},
             'selection_baseline':baseline(se),
             'classifier_candidates':sorted(ct,key=ckey,reverse=True),
             'regressor_candidates':sorted(rt,key=lambda x:x['selection']['mae_log_return']),
             'selected_classifier':{k:wc[k] for k in ('name','calibration','rule','threshold','selection')},
             'selected_regressor':{k:wr[k] for k in ('name','factor','selection')},
             'confirmation':confirmation,
             'target_60_met_on_confirmation':bool(direction['accuracy']>=.60 and direction['balanced_accuracy']>=.60),
             'latest_candidate_forecasts':forecasts,
             'warning':'Experimental forecasts, not production. No conformal interval or evidence gate revalidated. Non-up includes flat days. Adjusted prices, not guaranteed traded prices.'}
    # Save only selected fitted models; no change to production dashboard.
    temp=bundle_path.with_suffix('.tmp'); joblib.dump(b,temp,compress=3); temp.replace(bundle_path)
    (folder/'development_report.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('\n===== UPGRADE SUMMARY =====')
    print(json.dumps({k:summary[k] for k in ('selected_classifier','selected_regressor','confirmation','target_60_met_on_confirmation')},indent=2))
    print(f'\n[save] {folder / "development_report.json"}',flush=True)
    print('Original dashboard and experiments unchanged. Do not promote until evaluated.',flush=True)

if __name__=='__main__': main()
