"""Assignment 4: one-command reproduction of all tables, figures and discussions.

Python >= 3.11; numpy 2.3.5; pandas 2.2.3; scikit-learn 1.8.0;
matplotlib 3.10.8; scipy 1.17.0. See requirements.txt.

Usage:
    python3 main.py
    python3 main.py --data-dir ../assignment4-data

Do not commit the course-provided CSV or splits.json inside assignment4/.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path
from common import load_data, SEED
from classify import run as run_classify
from regress import run as run_regress
from ablations import run as run_ablations
from reporting import save_figures, make_analysis, make_report, reference_table


def teacher_baseline(data_dir):
    script=data_dir/'baselines.py'
    if not script.is_file():
        raise FileNotFoundError(f'课程基线脚本不存在: {script}')
    proc=subprocess.run([sys.executable,str(script),'--json'],cwd=data_dir,
                        capture_output=True,text=True,check=True)
    stdout=proc.stdout
    start=stdout.rfind('\n{\n')
    if start<0:
        raise RuntimeError('无法从课程基线脚本的 --json 输出中读取 JSON')
    return json.loads(stdout[start+1:])


def main():
    parser=argparse.ArgumentParser(description='运行所有固定五折实验并重建 Assignment 4 报告与图表。')
    parser.add_argument('--data-dir',help='课程数据目录，默认查找 assignment4/ 的同级 assignment4-data/。')
    args=parser.parse_args()
    out=Path(__file__).resolve().parent
    df,X,yc,yr,cv,data_dir=load_data(args.data_dir)
    print(f'[1/7] 数据: {len(df)} 条, {X.shape[1]} 项特征; 五折固定划分; seed={SEED}',flush=True)
    c=run_classify(X,yc,cv)
    print('[2/7] 已完成 SVM 双核扫描及逐类评估。',flush=True)
    r=run_regress(X,yr,cv)
    print('[3/7] 已完成回归树深度/后剪枝与岭回归正则化扫描。',flush=True)
    a=run_ablations(X,yc,yr,cv,c,r)
    print('[4/7] 已完成四项消融、10 次随机划分和回归作为分类器的对照。',flush=True)
    baseline=teacher_baseline(data_dir)
    _,maxdiff=reference_table(baseline,c,r)
    if maxdiff > 0.01:
        raise AssertionError(f'基线未对齐: 最大差值 {maxdiff:.6f} > 0.01')
    print(f'[5/7] 教师 baselines.py 核对完成；最大绝对差 {maxdiff:.8f}。',flush=True)
    # File for the instructor's baselines.py --verify command.
    mine={
        'cleveland/cls/SVM (linear)':{k:round(c['baseline']['linear'][k],6) for k in ('accuracy','precision','recall','f1','auc')},
        'cleveland/cls/SVM (RBF)':{k:round(c['baseline']['rbf'][k],6) for k in ('accuracy','precision','recall','f1','auc')},
        'cleveland/reg/Regression Tree (d=3)':{k:round(r['baseline']['tree'][k],6) for k in ('r2','mae','rmse')},
        'cleveland/reg/Ridge (alpha=1)':{k:round(r['baseline']['ridge'][k],6) for k in ('r2','mae','rmse')},
    }
    (out/'mine.json').write_text(json.dumps(mine,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/'baseline.json').write_text(json.dumps(baseline,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/'results.json').write_text(json.dumps({'classification':c,'regression':r,'ablations':a,
                                                'baseline_max_abs_diff':maxdiff},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    save_figures(out,df,X,yc,yr,cv,c,r,a)
    print('[6/7] figures/ 中全部图已重新生成。',flush=True)
    analysis=make_analysis(c,r,a)
    report=make_report(df,X,yc,yr,cv,baseline,c,r,a,maxdiff,analysis)
    (out/'analysis.md').write_text(analysis,encoding='utf-8')
    (out/'report.md').write_text(report,encoding='utf-8')
    print('[7/7] 已重建 analysis.md、report.md、mine.json、baseline.json、results.json。',flush=True)
    print('校验命令: cd ../assignment4-data && python3 baselines.py --verify ../assignment4/mine.json')
    print('所有数值来自新计算；勿将老师提供的 CSV/splits.json 上传到 GitHub。')

if __name__=='__main__':main()
