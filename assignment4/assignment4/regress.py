"""Task B: regression tree pre/post pruning, Ridge regularization and coefficients.
Run: python regress.py [--data-dir /path/to/assignment4-data]
"""
from __future__ import annotations
import argparse
import json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from common import load_data, cv_regress, mean_reference, pipeline, FEATURES, SEED

DEPTHS = [1,2,3,4,5,6,7,8,9,10,None]
RIDGE_ALPHAS = [0.0001,0.01,0.1,1.0,10.0,100.0,1000.0]
REG_KEYS = ('r2','mae','rmse')

def run(X,y,cv):
    baseline = {
        'tree': cv_regress(X,y,cv,DecisionTreeRegressor(max_depth=3,random_state=SEED),False,True),
        'ridge':cv_regress(X,y,cv,Ridge(alpha=1),True,True),
    }
    depth_scan=[]
    for d in DEPTHS:
        m=cv_regress(X,y,cv,DecisionTreeRegressor(max_depth=d,random_state=SEED),False,True)
        depth_scan.append({'max_depth':d,**m})
    ridge_scan=[]
    for alpha in RIDGE_ALPHAS:
        m=cv_regress(X,y,cv,Ridge(alpha=alpha),True)
        ridge_scan.append({'alpha':alpha,**m})
    # Candidate pruning alphas obtained from a cost_complexity_pruning_path fit on
    # the *first training fold*, never by fitting a full-data model to set the grid.
    train_first, _ = cv[0]
    first_fit = pipeline(DecisionTreeRegressor(random_state=SEED),scale=False)
    first_fit.fit(X[train_first],y[train_first])
    imputed=first_fit.named_steps['impute'].transform(X[train_first])
    path=DecisionTreeRegressor(random_state=SEED).cost_complexity_pruning_path(imputed,y[train_first])
    path_vals=path.ccp_alphas[:-1] # final terminal stump excluded
    q=np.quantile(path_vals,np.linspace(0,1,15))
    candidates=sorted(set([0.0,0.0001,0.0005,0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2]
                          + [round(float(x),8) for x in q]))
    prune_scan=[]
    for alpha in candidates:
        m=cv_regress(X,y,cv,DecisionTreeRegressor(ccp_alpha=alpha, random_state=SEED),False)
        prune_scan.append({'ccp_alpha':float(alpha),**m})
    opt_depth=max(depth_scan,key=lambda r:(r['r2'],-(100 if r['max_depth'] is None else r['max_depth'])))
    opt_prune=max(prune_scan,key=lambda r:(r['r2'],-r['ccp_alpha']))
    opt_ridge=max(ridge_scan,key=lambda r:(r['r2'],-r['alpha']))
    best={
        'tree_pre':cv_regress(X,y,cv,DecisionTreeRegressor(max_depth=opt_depth['max_depth'],random_state=SEED),False,True),
        'tree_post':cv_regress(X,y,cv,DecisionTreeRegressor(ccp_alpha=opt_prune['ccp_alpha'],random_state=SEED),False,True),
        'ridge':cv_regress(X,y,cv,Ridge(alpha=opt_ridge['alpha']),True,True),
    }
    coeff={}
    for alpha in [0.0001,1.0,opt_ridge['alpha'],1000.0]:
        p=pipeline(Ridge(alpha=alpha),True)
        p.fit(X,y)
        coeff[str(alpha)]={c:float(v) for c,v in zip(FEATURES,p.named_steps['model'].coef_)}
    final=pipeline(DecisionTreeRegressor(ccp_alpha=opt_prune['ccp_alpha'],random_state=SEED),False)
    final.fit(X,y)
    tree=final.named_steps['model']
    nodes=tree.tree_
    primary=[]
    ids=[0]
    for level in range(2):
        nxt=[]
        for idx in ids:
            feat_idx=int(nodes.feature[idx])
            if feat_idx>=0:
                primary.append({'level':level,'feature':FEATURES[feat_idx],
                                'threshold':float(nodes.threshold[idx]), 'node_samples':int(nodes.n_node_samples[idx])})
                nxt += [int(nodes.children_left[idx]),int(nodes.children_right[idx])]
        ids=nxt
    return {'baseline':baseline,'scan_depth':depth_scan, 'scan_prune':prune_scan,
            'pruning_path_first_train_fold':[float(x) for x in path.ccp_alphas],
            'scan_ridge':ridge_scan,
            'selected':{'max_depth':opt_depth['max_depth'],
                        'ccp_alpha':opt_prune['ccp_alpha'],'ridge_alpha':opt_ridge['alpha']},
            'optimized':best, 'coefficients':coeff, 'pruned_tree_splits_first_two_levels':primary,
            'pruned_tree_full_fit_depth':int(tree.get_depth()),
            'pruned_tree_full_fit_leaves':int(tree.get_n_leaves()),
            'mean_baseline':mean_reference(y,cv)}

if __name__ == '__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data-dir',default=None)
    args=ap.parse_args()
    _,X,_,y,cv,_=load_data(args.data_dir)
    print(json.dumps(run(X,y,cv), ensure_ascii=False,indent=2))
