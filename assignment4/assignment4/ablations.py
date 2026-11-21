"""Section 4.5 controlled ablations + Section 4.6 regression-as-classifier.
Run: python ablations.py [--data-dir /path/to/assignment4-data]
"""
from __future__ import annotations
import argparse
import json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, r2_score
from common import SEED, FEATURES, cv_classify, cv_regress, load_data, pipeline
from classify import C_VALUES, RAW_C_VALUES, RBF_C_VALUES

THRESHOLDS = [0.3,0.5,0.7,1.0]
POLY_ALPHAS = [10.0,100.0,1000.0,10000.0]
SPLIT_SEEDS = list(range(10))

def cv_poly(X, y, cv, alpha, degree=2):
    metrics=[]
    for tr,te in cv:
        p=Pipeline([('impute',SimpleImputer(strategy='median')),
                    ('scale',StandardScaler()),
                    ('poly',PolynomialFeatures(degree=degree,include_bias=False)),
                    ('ridge',Ridge(alpha=alpha))])
        p.fit(X[tr],y[tr]); pred=p.predict(X[te]); err=y[te]-pred
        from sklearn.metrics import mean_absolute_error, mean_squared_error
        metrics.append({'r2':r2_score(y[te],pred),'mae':mean_absolute_error(y[te],pred),
                        'mse':mean_squared_error(y[te],pred)})
    return {'r2':float(np.mean([r['r2'] for r in metrics])),
            'mae':float(np.mean([r['mae'] for r in metrics])),
            'rmse':float(np.sqrt(np.mean([r['mse'] for r in metrics])))}

def regression_scores_to_classification(reg_pred,yclass,cv,threshold):
    metrics=[]
    for _,te in cv:
        pred=(reg_pred[te] > threshold).astype(int)
        metrics.append({'accuracy':accuracy_score(yclass[te],pred),
                        'f1':f1_score(yclass[te],pred,zero_division=0)})
    return {k:float(np.mean([m[k] for m in metrics])) for k in ('accuracy','f1')}

def run(X,yc,yr,cv, cls, reg):
    keep=[i for i,col in enumerate(FEATURES) if col not in ('ca','thal')]
    X11=X[:,keep]
    l=cls['selected']['linear']; b=cls['selected']['rbf'];r=reg['selected']
    models_cls={'linear':SVC(kernel='linear',C=l['C']),
                'rbf':SVC(kernel='rbf',C=b['C'],gamma=b['gamma'])}
    models_reg={'tree_pre':DecisionTreeRegressor(max_depth=r['max_depth'],random_state=SEED),
                'tree_post':DecisionTreeRegressor(ccp_alpha=r['ccp_alpha'],random_state=SEED),
                'ridge':Ridge(alpha=r['ridge_alpha'])}
    no_ca_thal={}
    for name,model in models_cls.items():
        no_ca_thal[name]={'full':{k:cls['optimized'][name][k] for k in ('accuracy','f1','auc')},
                          'reduced':{k:cv_classify(X11,yc,cv,model,True)[k] for k in ('accuracy','f1','auc')}}
    for name,model in models_reg.items():
        no_ca_thal[name]={'full':{k:reg['optimized'][name][k] for k in ('r2','mae','rmse')},
                          'reduced':{k:cv_regress(X11,yr,cv,model,name=='ridge')[k] for k in ('r2','mae','rmse')}}
    scaling={}
    for name in ('linear','rbf'):
        rows=[]
        for scaled in (True,False):
            Cs=C_VALUES if (name=='linear' and scaled) else RAW_C_VALUES if name=='linear' else RBF_C_VALUES
            for C in Cs:
                model=SVC(kernel='linear',C=C) if name=='linear' else SVC(kernel='rbf',C=C,gamma='scale')
                metrics=cv_classify(X,yc,cv,model,scaled)
                rows.append({'scale':scaled,'C':C,**metrics})
        selections={}
        for scaled in (True,False):
            chosen=max((x for x in rows if x['scale']==scaled),key=lambda x:(x['auc'],x['f1'],-x['C']))
            selections['scaled' if scaled else 'unscaled']={'C':chosen['C'],'auc':chosen['auc'],'f1':chosen['f1']}
        scaling[name]={'rows':rows,'opt':selections}
    # 10 independent 80:20 splits, class-stratified to reduce severe class imbalance.
    # In this controlled experiment we freeze the model chosen by fixed fivefold CV.
    # Stratify on binary label to be comparable with course's stratified folds.
    single=[]
    for seed in SPLIT_SEEDS:
        tr,te=train_test_split(np.arange(len(yr)),test_size=0.2,random_state=seed,stratify=yc)
        m=pipeline(models_reg['tree_pre'],False)
        m.fit(X[tr],yr[tr])
        single.append({'seed':seed,'r2':float(r2_score(yr[te],m.predict(X[te])))})
    vals=[row['r2'] for row in single]
    split_stats={'runs':single, 'min':float(np.min(vals)), 'max':float(np.max(vals)),
                 'std':float(np.std(vals,ddof=1)), 'mean':float(np.mean(vals)),
                 'fixed_five_fold_r2':reg['optimized']['tree_pre']['r2']}
    poly_rows=[{'alpha':alpha,**cv_poly(X,yr,cv,alpha)} for alpha in POLY_ALPHAS]
    poly_opt=max(poly_rows,key=lambda x:(x['r2'],-x['alpha']))
    poly={'scan':poly_rows,'opt':poly_opt,'plain_ridge':reg['optimized']['ridge'],
          'n_poly_features':len(FEATURES)+len(FEATURES)*(len(FEATURES)+1)//2}
    # Foldwise AUC (continuous raw Ridge predictions), and foldwise thresholded predictions.
    raw_ridge=np.asarray(reg['optimized']['ridge']['oof_prediction'])
    auc_fold=float(np.mean([roc_auc_score(yc[te],raw_ridge[te]) for _,te in cv]))
    conversion={'ridge_score_auc':auc_fold,'thresholds':[],'svm_comparison':{
        name:{k:cls['optimized'][name][k] for k in ('auc','accuracy','f1')} for name in ('linear','rbf')}}
    for t in THRESHOLDS:
        conversion['thresholds'].append({'threshold':t,**regression_scores_to_classification(raw_ridge,yc,cv,t)})
    return {'remove_ca_thal':no_ca_thal, 'scaling':scaling,'random_split_tree':split_stats,
            'polynomial_ridge':poly,'regression_as_classifier':conversion}

if __name__=='__main__':
    from classify import run as run_cls
    from regress import run as run_reg
    ap=argparse.ArgumentParser();ap.add_argument('--data-dir',default=None)
    args=ap.parse_args()
    _,X,yc,yr,cv,_=load_data(args.data_dir)
    c=run_cls(X,yc,cv);r=run_reg(X,yr,cv)
    print(json.dumps(run(X,yc,yr,cv,c,r),ensure_ascii=False,indent=2))
