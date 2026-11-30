"""One-shot historical audit of V6 selections; no post-boundary training or tuning.
Run in the original project root beside V6, V5 and quality pipeline.
Historical period previously used in the wider project is not a fresh holdout.
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits
import stockvision_accuracy_upgrade_v6 as v6
import stockvision_quality_pipeline as q

START = '2023-03-21'
# These configurations were selected by the V6 development procedure, not on this audit.
FROZEN = {
    1: {'full': ('logistic5', 1.), 'selective': ('logistic5', .65)},
    3: {'full': ('macro_logistic5', 1.), 'selective': ('macro_sector5', .8)},
    5: {'full': ('macro_sector5', 1.), 'selective': ('macro_logistic3', .8)},
    10: {'full': ('macro_logistic5', 1.), 'selective': ('regime_logistic5', .8)},
    15: {'full': ('macro_ensemble5', 1.), 'selective': ('macro_logistic3', .8)},
    20: {'full': ('macro_sector5', 1.), 'selective': ('macro_ensemble5', .8)},
}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def metrics(df):
    d = df.loc[df.issued.astype(bool)]
    y = d.actual_up.astype(bool); p = d.predicted_up.astype(bool)
    up = int(y.sum()); down = len(y)-up
    return dict(n=len(d), accuracy=float(accuracy_score(y,p)) if len(d) else np.nan,
                ba=float(balanced_accuracy_score(y,p)) if min(up,down)>0 else np.nan,
                majority=max(up,down)/len(d) if len(d) else np.nan,
                coverage=len(d)/len(df) if len(df) else np.nan,
                up=up, non_up=down)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path.cwd())
    ap.add_argument('--v6-run', type=Path, default=Path('results/accuracy_upgrade_v6/20261130_134848_140022'))
    ap.add_argument('--macro-dir', type=Path, default=Path('data/macro_v6/20261130_081649_476700'))
    a=ap.parse_args();root=a.root.resolve()
    run=a.v6_run if a.v6_run.is_absolute() else root/a.v6_run
    d=v6.macro_folder(root,a.macro_dir)
    manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    saved=pd.read_csv(run/'summary.csv')
    if manifest.get('historical_test_scored') is not False:
        raise ValueError('Expected the original V6 development-only manifest.')
    for h, choices in FROZEN.items():
        for kind,(name,policy) in choices.items():
            row=saved[(saved.horizon==h)&(saved.kind==kind)]
            if len(row)!=1 or row.iloc[0].model!=name or not np.isclose(row.iloc[0].policy,policy):
                raise ValueError(f'Frozen configuration differs from saved V6 selection: {h} {kind}')
    raw=root/'data/raw/psx_panel.csv'
    if sha(raw)!=manifest['raw_sha256']:
        raise ValueError('Stock CSV changed since V6; use the original data snapshot.')
    for n in v6.MACRO_NAMES:
        if sha(d/(n+'.csv'))!=manifest['macro_audit'][n]['sha256']:
            raise ValueError('Macro snapshot changed since V6: '+n)
    print('[freeze] Verified original stock and seven macro hashes and all 12 selected configurations.',flush=True)
    raw,p,s,f,base=q.build(root);f,control,expanded,sector,info=v6.expand(f,base,root,d)
    if sector!=manifest['features']:
        raise ValueError('Feature list differs from V6 manifest.')
    stop=str(p.date.max().date())
    if stop<=START: raise ValueError('No post-boundary data.')
    # v6.fold fits only targets ending before 6-month pre-start tuning window,
    # and tunes thresholds/margins only on targets ending before START.
    out=root/'results'/'v6_frozen_audit'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    config=dict(start=START,stop=stop,models=FROZEN,source_v6=str(run),macro_dir=str(d),raw_sha256=sha(raw),macro_hashes={n:sha(d/(n+'.csv')) for n in v6.MACRO_NAMES},index_sha256=sha(root/'data/fundamentals/kse100_index_history.csv'),policy_sha256=sha(root/'data/fundamentals/sbp_policy_rate.csv') if (root/'data/fundamentals/sbp_policy_rate.csv').is_file() else None,script_hashes={Path(m.__file__).name:sha(Path(m.__file__)) for m in (v6,q)},notes='Historical audit, not fresh independent test of wider project. Frozen recipe refit and thresholds tuned only before test start. No test-period updates. Proxy session calendar and uncorrected prices. Macro dates strictly older, not timestamp-verified; data revisions not ruled out. Historical index/policy hashes recorded now, not available in prior V6 manifest. Main metrics conditional on observable endpoints; clean-path metrics retrospective only. Majority baseline is realized class prevalence, not a deployable forecaster. Direction only.')
    (out/'frozen_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    rows=[]; groups=[]
    with threadpool_limits(limits=2):
        for h,choices in FROZEN.items():
            print(f'[audit] {h} sessions | {START} to {stop}',flush=True)
            keys=set(choices.values())|{('regime_logistic5',1.),('macro_logistic5',1.)}
            result,pred=v6.fold(f,base,control,expanded,sector,h,START,stop,chosen=keys)
            allchoices={**choices,'paired_control':('regime_logistic5',1.),'paired_macro':('macro_logistic5',1.)}
            for kind,key in allchoices.items():
                r=next(x.copy() for x in result if (x['model'],x['policy'])==key)
                pr=pred[key].copy();cl=metrics(pr[pr.clean_path.astype(bool)])
                r.update(kind=kind,clean_path_ba=cl['ba'],clean_path_accuracy=cl['accuracy'],clean_path_issued=cl['n'])
                rows.append(r);pr.to_csv(out/f'h{h:02}_{kind}_predictions.csv',index=False)
                if kind in ('full','selective'):
                    for dim in ('symbol','year'):
                        pr['year']=pd.to_datetime(pr.date).dt.year
                        for value,g in pr.groupby(dim):
                            groups.append(dict(horizon=h,kind=kind,dimension=dim,value=value,**metrics(g)))
            pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
            pd.DataFrame(groups).to_csv(out/'subgroups.csv',index=False)
    cols=['horizon','kind','model','accuracy','ba','coverage','origin_coverage','majority','clean_path_ba','n']
    print('\n===== V6 FROZEN HISTORICAL AUDIT =====')
    print(pd.DataFrame(rows)[cols].round(4).to_string(index=False))
    print('[saved]',out,flush=True)
    print('No dashboard changes. Do not tune on this audit; reserve future data for independent verification.')

if __name__=='__main__':main()
