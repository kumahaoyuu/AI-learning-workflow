"""Shared, independently implemented evaluation utilities for Assignment 4.

All imputation and scaling are fitted separately within each fixed CV training fold.
We deliberately reproduce the instructor's aggregation: arithmetic fold means,
and RMSE=sqrt(mean(fold MSE)), NOT mean(fold RMSE).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

def locate_data(data_dir=None):
    p = Path(__file__).resolve().parent
    candidates = ([Path(data_dir)] if data_dir else []) + (
        [Path(os.environ['ASSIGNMENT4_DATA_DIR'])] if os.environ.get('ASSIGNMENT4_DATA_DIR') else []) + [
        p.parent / 'assignment4-data', p / 'assignment4-data', Path.cwd() / 'assignment4-data']
    for d in candidates:
        if (d / 'heart_cleveland.csv').is_file() and (d / 'splits.json').is_file():
            return d.resolve()
    raise FileNotFoundError('找不到课程数据：请将 assignment4-data/ 放在 assignment4/ 同级，或用 --data-dir 指定该目录。')

def load_data(data_dir=None):
    root = locate_data(data_dir)
    df = pd.read_csv(root / 'heart_cleveland.csv')
    assert len(df) == 303 and list(df.columns) == FEATURES + ['num']
    X = df[FEATURES].to_numpy(dtype=float)
    y_reg = df['num'].to_numpy(dtype=float)
    y_cls = (y_reg > 0).astype(int)
    with (root / 'splits.json').open(encoding='utf-8') as fh:
        data = json.load(fh)['cleveland']
    testsets = [np.asarray(f, dtype=int) for f in data['folds']]
    assert len(testsets) == 5 and sorted(np.concatenate(testsets).tolist()) == list(range(len(df)))
    universe = np.arange(len(df))
    cv = [(np.setdiff1d(universe, idx), idx) for idx in testsets]
    return df, X, y_cls, y_reg, cv, root

def pipeline(model, scale):
    steps = [('impute', SimpleImputer(strategy='median'))]
    if scale:
        steps.append(('scale', StandardScaler()))
    return Pipeline(steps + [('model', model)])

def cv_classify(X, y, cv, model, scale=True, detail=False):
    fold_metrics = []
    out_label = np.full(y.shape, -1, dtype=int)
    out_score = np.full(len(y), np.nan)
    train_auc = []
    folds_info = []
    for tr, te in cv:
        p = pipeline(clone(model), scale)
        p.fit(X[tr], y[tr])
        pred = p.predict(X[te])
        score = p.decision_function(X[te]) if hasattr(p, 'decision_function') else p.predict_proba(X[te])[:, 1]
        s_train = p.decision_function(X[tr]) if hasattr(p, 'decision_function') else p.predict_proba(X[tr])[:, 1]
        out_label[te], out_score[te] = pred, score
        fold_metrics.append({
            'accuracy': accuracy_score(y[te], pred),
            'precision': precision_score(y[te], pred, zero_division=0),
            'recall': recall_score(y[te], pred, zero_division=0),
            'f1': f1_score(y[te], pred, zero_division=0),
            'auc': roc_auc_score(y[te], score),
        })
        train_auc.append(roc_auc_score(y[tr], s_train))
        folds_info.append({'train_auc': train_auc[-1], 'test_auc': fold_metrics[-1]['auc']})
    m = {key: float(np.mean([f[key] for f in fold_metrics])) for key in fold_metrics[0]}
    m['train_auc'] = float(np.mean(train_auc))
    if detail:
        cm = confusion_matrix(y, out_label, labels=[0,1])
        per_class = {}
        for cls in (0, 1):
            yy = (y == cls).astype(int)
            pp = (out_label == cls).astype(int)
            ss = out_score * (1 if cls else -1)
            per_class[str(cls)] = {
                'precision': float(precision_score(yy, pp, zero_division=0)),
                'recall': float(recall_score(yy, pp, zero_division=0)),
                'f1': float(f1_score(yy, pp, zero_division=0)),
                'auc_oof': float(roc_auc_score(yy, ss)),
                'support': int(yy.sum()),
            }
        m.update({'confusion': cm.tolist(), 'per_class': per_class,
                  'oof_prediction': out_label.tolist(), 'oof_score': out_score.tolist(),
                  'folds': folds_info})
    return m

def cv_regress(X, y, cv, model, scale=True, detail=False):
    fold_metrics = []
    oof = np.full(len(y), np.nan)
    depths, leaves, leaf_min, leaf_singletons = [], [], [], []
    for tr, te in cv:
        p = pipeline(clone(model), scale)
        p.fit(X[tr], y[tr])
        pred = p.predict(X[te])
        oof[te] = pred
        fold_metrics.append({'r2': r2_score(y[te], pred),
                             'mae': mean_absolute_error(y[te], pred),
                             'mse': mean_squared_error(y[te], pred)})
        tree = p.named_steps['model']
        if hasattr(tree, 'get_depth'):
            depths.append(tree.get_depth())
            leaves.append(tree.get_n_leaves())
            samples = tree.tree_.n_node_samples
            counts = samples[tree.tree_.children_left == -1]
            leaf_min.append(int(np.min(counts)))
            leaf_singletons.append(float(np.mean(counts <= 3)))
    m = {'r2': float(np.mean([f['r2'] for f in fold_metrics])),
         'mae': float(np.mean([f['mae'] for f in fold_metrics])),
         'rmse': float(np.sqrt(np.mean([f['mse'] for f in fold_metrics])))}
    if depths:
        m.update({'tree_depth': float(np.mean(depths)), 'leaves': float(np.mean(leaves)),
                  'min_leaf_samples': int(np.min(leaf_min)),
                  'fraction_leaves_n_le_3': float(np.mean(leaf_singletons))})
    if detail:
        m['oof_prediction'] = oof.tolist()
        m['absolute_error_gt_1'] = int(np.sum(np.abs(y-oof)>1))
        m['sqerr_large_fraction'] = float(np.sum((y-oof)[np.abs(y-oof)>1]**2) / np.sum((y-oof)**2))
        m['abserr_large_fraction'] = float(np.sum(np.abs(y-oof)[np.abs(y-oof)>1]) / np.sum(np.abs(y-oof)))
    return m

def majority_reference(y, cv):
    folds=[]
    for tr,te in cv:
        major = int(np.mean(y[tr]) > 0.5)
        pred = np.full(len(te), major)
        folds.append({'accuracy': accuracy_score(y[te], pred),
                      'precision': precision_score(y[te], pred, zero_division=0),
                      'recall': recall_score(y[te], pred, zero_division=0),
                      'f1': f1_score(y[te], pred, zero_division=0),
                      'auc': 0.5})
    return {k: float(np.mean([f[k] for f in folds])) for k in folds[0]}

def mean_reference(y, cv):
    folds=[]
    for tr,te in cv:
        pred = np.full(len(te), np.mean(y[tr]))
        folds.append({'r2': r2_score(y[te], pred), 'mae':mean_absolute_error(y[te], pred),
                      'mse':mean_squared_error(y[te], pred)})
    return {'r2':float(np.mean([f['r2'] for f in folds])),
            'mae':float(np.mean([f['mae'] for f in folds])),
            'rmse':float(np.sqrt(np.mean([f['mse'] for f in folds])))}

def compact(m, keys):
    return {k: float(m[k]) for k in keys}

def f(v, n=3):
    return f'{v:.{n}f}'

def table(headers, rows):
    return '| '+' | '.join(str(h) for h in headers)+' |\n|'+ '|'.join('---' for _ in headers)+'|\n'+''.join('| '+' | '.join(str(x) for x in row)+' |\n' for row in rows)
