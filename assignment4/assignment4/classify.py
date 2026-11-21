"""Task A: independent SVM dual-kernel CV, C/gamma sweeps, train-test AUC.
Run: python classify.py [--data-dir /path/to/assignment4-data]
"""
from __future__ import annotations
import argparse
import json
from sklearn.svm import SVC
from common import load_data, cv_classify, majority_reference

C_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]
RAW_C_VALUES = [0.0001, 0.001, 0.01, 0.1, 1.0]  # raw-scale linear SVC becomes very slow at C>>1
RBF_C_VALUES = [0.1, 1.0, 10.0, 100.0]
GAMMA_VALUES = ['scale', 0.01, 0.1, 1.0, 10.0]
CLS_KEYS = ('accuracy', 'precision', 'recall', 'f1', 'auc')

def run(X, y, cv):
    fixed = {
        'linear': cv_classify(X, y, cv, SVC(C=1.0, kernel='linear'), True, True),
        'rbf': cv_classify(X, y, cv, SVC(C=1.0, kernel='rbf', gamma='scale'), True, True),
    }
    linear_scan = []
    for scale in (True, False):
        for C in (C_VALUES if scale else RAW_C_VALUES):
            m = cv_classify(X, y, cv, SVC(kernel='linear', C=C), scale)
            linear_scan.append({'scale': scale, 'C': C, **m})
    rbf_scan = []
    for C in RBF_C_VALUES:
        for gamma in GAMMA_VALUES:
            m = cv_classify(X, y, cv, SVC(kernel='rbf', C=C, gamma=gamma), True)
            rbf_scan.append({'C':C,'gamma':gamma, **m})
    rbf_unscaled_scan = []
    for C in RBF_C_VALUES:
        m = cv_classify(X, y, cv, SVC(kernel='rbf', C=C, gamma='scale'), False)
        rbf_unscaled_scan.append({'scale': False, 'C': C,'gamma':'scale', **m})
    opt_l = max((r for r in linear_scan if r['scale']), key=lambda r: (r['auc'], r['f1'], -r['C']))
    opt_r = max(rbf_scan, key=lambda r: (r['auc'], r['f1'], -r['C']))
    opt_l = {'C': opt_l['C'], 'scale':True}
    opt_r = {'C': opt_r['C'], 'gamma': opt_r['gamma'], 'scale': True}
    best = {
        'linear': cv_classify(X,y,cv,SVC(kernel='linear',C=opt_l['C']),True,True),
        'rbf': cv_classify(X,y,cv,SVC(kernel='rbf',C=opt_r['C'],gamma=opt_r['gamma']),True,True)
    }
    return {'baseline':fixed, 'scan_linear':linear_scan,'scan_rbf':rbf_scan,
            'scan_rbf_unscaled':rbf_unscaled_scan,'selected':{'linear':opt_l,'rbf':opt_r},
            'optimized':best,'majority':majority_reference(y,cv)}

if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=None)
    args=ap.parse_args()
    _,X,y,_,cv,_=load_data(args.data_dir)
    print(json.dumps(run(X,y,cv), ensure_ascii=False,indent=2))
