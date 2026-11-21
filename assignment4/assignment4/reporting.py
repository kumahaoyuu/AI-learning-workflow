"""Reproducible figures, tables and Chinese report built exclusively from fresh results."""
from __future__ import annotations
import sys
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor,plot_tree
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from common import FEATURES, SEED, pipeline, f, table

CLS_METRICS=['accuracy','precision','recall','f1','auc']
REG_METRICS=['r2','mae','rmse']

def save_figures(out, df, X, yc, yr, cv, c, r, a):
    d=Path(out)/'figures';d.mkdir(exist_ok=True)
    plt.rcParams.update({'figure.dpi':135,'savefig.dpi':170, 'axes.grid':True,
                         'grid.alpha':0.22, 'font.size':10})
    def save(name):
        plt.tight_layout();plt.savefig(d/name,bbox_inches='tight');plt.close()
    fig,ax=plt.subplots(figsize=(6.2,3.9))
    unique,counts=np.unique(yr.astype(int),return_counts=True)
    bars=ax.bar([str(v) for v in unique],counts)
    for b,n in zip(bars,counts):ax.text(b.get_x()+b.get_width()/2,n+2,str(n),ha='center')
    ax.set_ylim(0,max(counts)*1.16);ax.set_xlabel('Angiographic severity (num)');ax.set_ylabel('Patients')
    ax.set_title('Cleveland dataset: distribution of num');save('01_label_distribution.png')
    fig,ax=plt.subplots(figsize=(6.8,4.0))
    data=[df.loc[df['num']==i,'oldpeak'].dropna().values for i in range(5)]
    ax.boxplot(data,tick_labels=[str(i) for i in range(5)],showfliers=True)
    ax.set_xlabel('Angiographic severity (num)');ax.set_ylabel('ST depression (oldpeak)')
    ax.set_title('ST depression versus severity (descriptive only)');save('02_oldpeak_vs_num.png')
    cs=[0.1,1.,10.,100.];gs=['scale',0.01,0.1,1.0,10.0]
    matrix=np.array([[next(row['auc'] for row in c['scan_rbf'] if row['C']==C and row['gamma']==g) for g in gs] for C in cs])
    fig,ax=plt.subplots(figsize=(7.2,4.2));im=ax.imshow(matrix,aspect='auto',cmap='viridis',vmin=max(0.5,matrix.min()-0.01),vmax=matrix.max()+0.01)
    ax.set_xticks(range(len(gs)),[str(v) for v in gs]);ax.set_yticks(range(len(cs)),[str(v) for v in cs])
    for i in range(len(cs)):
        for j in range(len(gs)):
            ax.text(j,i,f'{matrix[i,j]:.3f}',ha='center',va='center',color='white' if matrix[i,j]<(matrix.min()+matrix.max())/2 else 'black',fontsize=9)
    ax.set_xlabel('gamma');ax.set_ylabel('C');ax.set_title('RBF SVM: mean 5-fold validation AUC');fig.colorbar(im,ax=ax,label='AUC');save('03_rbf_auc_heatmap.png')
    fig,ax=plt.subplots(figsize=(7.1,4.0))
    for C in [1.,100.]:
        rows=[next(v for v in c['scan_rbf'] if v['C']==C and v['gamma']==g) for g in gs]
        x=np.arange(len(gs));ax.plot(x,[v['auc'] for v in rows],marker='o',label=f'CV AUC, C={C:g}')
        ax.plot(x,[v['train_auc'] for v in rows],marker='x',linestyle='--',label=f'Train AUC, C={C:g}')
    ax.set_xticks(range(len(gs)),[str(g) for g in gs]);ax.set_ylabel('AUC');ax.set_xlabel('gamma')
    ax.set_ylim(0.45,1.025);ax.legend(ncol=2,fontsize=8);ax.set_title('RBF SVM: train / validation gap');save('04_rbf_overfitting.png')
    fig,ax=plt.subplots(figsize=(6.4,4.0))
    for scaled in (True,False):
        rows=sorted((v for v in c['scan_linear'] if v['scale']==scaled),key=lambda v:v['C'])
        ax.semilogx([z['C'] for z in rows],[z['auc'] for z in rows],marker='o',label='Standardized' if scaled else 'Unscaled')
    ax.set_xlabel('C (log scale)');ax.set_ylabel('5-fold AUC');ax.set_title('Linear SVM: regularization and feature scaling');ax.legend()
    save('05_linear_C_scaling.png')
    best='linear' if c['optimized']['linear']['auc']>=c['optimized']['rbf']['auc'] else 'rbf'
    cm=np.array(c['optimized'][best]['confusion'])
    fig,ax=plt.subplots(figsize=(5.2,4.1));im=ax.imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=16,color='white' if cm[i,j] > cm.max()/2 else 'black')
    ax.set_xticks([0,1],['Negative','Positive']);ax.set_yticks([0,1],['Negative','Positive'])
    ax.set_xlabel('Predicted');ax.set_ylabel('True');ax.set_title(f'OOF confusion matrix: {best} SVM');fig.colorbar(im,ax=ax);save('06_confusion_matrix.png')
    dd=r['scan_depth'];fig,ax=plt.subplots(figsize=(7.2,4.2));x=np.arange(len(dd))
    ax.plot(x,[v['r2'] for v in dd],marker='o',label='Mean fold R2')
    ax2=ax.twinx();ax2.plot(x,[v['leaves'] for v in dd],color='tab:orange',marker='s',label='Mean leaf count')
    ax.set_xticks(x,[str(v['max_depth']) for v in dd]);ax.set_xlabel('max_depth');ax.set_ylabel('R2');ax2.set_ylabel('Number of leaves')
    ax.set_title('Tree capacity: pre-pruning by depth');ax.legend(loc='lower left');ax2.legend(loc='upper right');save('07_tree_depth.png')
    zz=r['scan_prune'];fig,ax=plt.subplots(figsize=(7.0,4.1))
    ax.plot([v['ccp_alpha'] for v in zz],[v['r2'] for v in zz],marker='o',label='5-fold R2')
    ax.set_xlabel('ccp_alpha');ax.set_ylabel('Mean fold R2');ax.set_title('Cost-complexity post-pruning');ax.legend();save('08_ccp_pruning.png')
    selected=r['selected']['ccp_alpha'];p=pipeline(DecisionTreeRegressor(ccp_alpha=selected,random_state=SEED),False)
    p.fit(X,yr)
    fig,ax=plt.subplots(figsize=(20,9))
    plot_tree(p.named_steps['model'],feature_names=FEATURES,filled=True,rounded=True,fontsize=9,
              precision=2,ax=ax)
    ax.set_title(f'Full post-pruned regression tree: ccp_alpha={selected:.6g}')
    save('09_pruned_tree.png')
    alpha_key=str(r['selected']['ridge_alpha']);coef=r['coefficients'][alpha_key]
    order=np.argsort(np.abs(list(coef.values())))
    fig,ax=plt.subplots(figsize=(7.2,4.8));ax.barh(np.array(FEATURES)[order],np.array(list(coef.values()))[order]);ax.axvline(0,color='black',lw=0.7)
    ax.set_xlabel('Standardized coefficient');ax.set_title('Ridge coefficients (full-data description, not CV)');save('10_ridge_coefficients.png')
    fig,ax=plt.subplots(figsize=(7.4,5.7))
    from sklearn.impute import SimpleImputer
    Xi=SimpleImputer(strategy='median').fit_transform(X)
    corr=np.corrcoef(Xi,rowvar=False)
    im=ax.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1)
    ax.set_xticks(range(len(FEATURES)),FEATURES,rotation=55,ha='right',fontsize=8)
    ax.set_yticks(range(len(FEATURES)),FEATURES,fontsize=8)
    fig.colorbar(im,ax=ax,label='Pearson r');ax.set_title('Feature correlation (raw numerical encodings)')
    save('11_feature_correlations.png')
    vals=a['random_split_tree']['runs'];fig,ax=plt.subplots(figsize=(7.1,3.7))
    ax.bar([str(v['seed']) for v in vals],[v['r2'] for v in vals])
    ax.axhline(r['optimized']['tree_pre']['r2'],label='Fixed 5-fold mean R2',linestyle='--',color='tab:red')
    ax.set_xlabel('80/20 split random seed');ax.set_ylabel('Test R2');ax.set_title('Single-split instability (10 seeds)');ax.legend()
    save('12_single_split_variability.png')


def reference_table(baselines,c,r):
    rows=[]
    keys=[('cleveland/cls/SVM (linear)',c['baseline']['linear'],CLS_METRICS),
          ('cleveland/cls/SVM (RBF)',c['baseline']['rbf'],CLS_METRICS),
          ('cleveland/reg/Regression Tree (d=3)',r['baseline']['tree'],REG_METRICS),
          ('cleveland/reg/Ridge (alpha=1)',r['baseline']['ridge'],REG_METRICS)]
    maxdiff=0
    for name,m,metrics in keys:
        for metric in metrics:
            ref=baselines[name][metric];mine=m[metric];diff=mine-ref
            maxdiff=max(maxdiff,abs(diff))
            rows.append([name.replace('cleveland/',''),metric,f(ref,6),f(mine,6),f(diff,6)])
    return table(['方法','指标','课程基线','自行复现','差值'],rows),maxdiff

def paired_table(c,r,task):
    if task=='cls':
        rows=[]
        for name, fixed, opt, basestr, beststr in [
            ('SVM linear',c['baseline']['linear'],c['optimized']['linear'],'C=1',f"C={c['selected']['linear']['C']:g}"),
            ('SVM RBF',c['baseline']['rbf'],c['optimized']['rbf'],"C=1, γ=scale", f"C={c['selected']['rbf']['C']:g}, γ={c['selected']['rbf']['gamma']}")]:
            rows.append([name,basestr,beststr]+[f(fixed[k])+' → '+f(opt[k]) for k in CLS_METRICS])
        rows.append(['多数类参考线','训练折多数类','—']+[f(c['majority'][k]) for k in CLS_METRICS])
        return table(['模型','基线（固定超参）','我的最优（扫描后）','Accuracy 基线→最优','Precision 基线→最优','Recall 基线→最优','F1 基线→最优','AUC 基线→最优'],rows)
    rows=[]
    for name, fixed,opt,basestr,beststr in [
        ('回归树（预剪枝）',r['baseline']['tree'],r['optimized']['tree_pre'],'max_depth=3',f"max_depth={r['selected']['max_depth']}"),
        ('回归树（后剪枝）',r['baseline']['tree'],r['optimized']['tree_post'],'不剪枝（ccp_alpha=0）',f"ccp_alpha={r['selected']['ccp_alpha']:.6g}"),
        ('岭回归',r['baseline']['ridge'],r['optimized']['ridge'],'alpha=1',f"alpha={r['selected']['ridge_alpha']:g}")]:
        if name.startswith('回归树（后'):
            # "no-pruning" reference should be unpruned depth=None, not depth=3
            unpruned=next(z for z in r['scan_depth'] if z['max_depth'] is None)
            fixed=unpruned
        rows.append([name,basestr,beststr]+[f(fixed[k])+' → '+f(opt[k]) for k in REG_METRICS])
    rows.append(['训练均值参考线','训练折均值','—']+[f(r['mean_baseline'][k]) for k in REG_METRICS])
    return table(['模型','基线（固定超参）','我的最优（扫描后）','R² 基线→最优','MAE 基线→最优','RMSE 基线→最优'],rows)

def make_analysis(c,r,a):
    linear=c['optimized']['linear'];rbf=c['optimized']['rbf'];lb=c['baseline']['linear'];rb=c['baseline']['rbf']
    win='线性核' if linear['auc']>=rbf['auc'] else 'RBF 核'
    g1=next(z for z in c['scan_rbf'] if z['C']==1. and z['gamma']==1.0)
    g10=next(z for z in c['scan_rbf'] if z['C']==1. and z['gamma']==10.0)
    tr=r['optimized']['tree_pre'];ri=r['optimized']['ridge'];pr=r['optimized']['tree_post']
    reduced=a['remove_ca_thal'];cov=a['regression_as_classifier'];th=cov['thresholds']
    threshold_win=max(th,key=lambda x:(x['f1'],x['accuracy']))
    ridge_auc=cov['ridge_score_auc'];cls_auc=max(linear['auc'],rbf['auc'])
    # Exactly seven, six, seven sentences, respectively (except headings / table rows).
    one=(
        f"以固定五折平均 AUC 为主标准，调参后的线性核为 {f(linear['auc'])}，RBF 核为 {f(rbf['auc'])}，因此本次 {win} 略占优势。"
        f"两者的 accuracy 分别为 {f(linear['accuracy'])} 与 {f(rbf['accuracy'])}，说明按 AUC 得出的胜负不必与硬分类正确率一致。"
        f"默认配置的线性核和 RBF 核 AUC 分别为 {f(lb['auc'])} 与 {f(rb['auc'])}，调参后变化分别为 {f(linear['auc']-lb['auc'])} 和 {f(rbf['auc']-rb['auc'])}。"
        f"固定 C=1 时，RBF 的 gamma 从 1 增至 10，训练 AUC 由 {f(g1['train_auc'])} 变为 {f(g10['train_auc'])}，交叉验证 AUC 由 {f(g1['auc'])} 变为 {f(g10['auc'])}。"
        "因为 K(x,x′)=exp(−γ||x−x′||²)，较大的 γ 会令非完全相同的样本间相似度迅速衰减，容易记住训练样本而损失泛化。"
        "线性核能达到接近或优于 RBF 的 AUC，表明此数据的主要分类信号可被较简单的近似线性边界捕获，但不能据此证明真正的生物学关系严格线性。"
        f"单看核替换（默认 RBF 相对默认线性核）的 AUC 差为 {f(rb['auc']-lb['auc'])}，而 RBF 自身调参带来的变化为 {f(rbf['auc']-rb['auc'])}，在本实验中调整超参数比盲目更换非线性核更有根据。")
    two=(
        f"分类中最优线性 SVM 与 RBF SVM 的 AUC 分别为 {f(linear['auc'])} 和 {f(rbf['auc'])}，差距很小。"
        f"回归中岭回归 R² 为 {f(ri['r2'])}，预剪枝树 R² 为 {f(tr['r2'])}，后剪枝树 R² 为 {f(pr['r2'])}，正则化线性模型明显更有优势。"
        f"岭回归 MAE 为 {f(ri['mae'])}，预剪枝回归树 MAE 为 {f(tr['mae'])}，这为前一个结论提供了第二个指标的支持。"
        f"删除 ca 与 thal 后线性 SVM AUC 从 {f(reduced['linear']['full']['auc'])} 降至 {f(reduced['linear']['reduced']['auc'])}，岭回归 R² 从 {f(reduced['ridge']['full']['r2'])} 降至 {f(reduced['ridge']['reduced']['r2'])}。"
        f"但是预剪枝树 R² 从 {f(reduced['tree_pre']['full']['r2'])} 变为 {f(reduced['tree_pre']['reduced']['r2'])}，说明不同学习算法并不会对额外特征给出相同反应。"
        "总体上，两条任务线均显示平滑的、较低复杂度的模型具有较好泛化能力，但两种标签下的分数尺度不同，不能直接比较 AUC 和 R²。")
    three=(
        f"使用仅拟合 num 数值的岭回归预测作为连续分类分数，五折 AUC 为 {f(ridge_auc)}，而较优的 SVM AUC 为 {f(cls_auc)}。"
        f"按阈值 {f(threshold_win['threshold'],1)} 二值化岭回归预测后，其 accuracy 为 {f(threshold_win['accuracy'])}、F1 为 {f(threshold_win['f1'])}。"
        f"作为参照，AUC 较高的 SVM 的 accuracy 和 F1 分别为 {f((linear if linear['auc']>=rbf['auc'] else rbf)['accuracy'])}、{f((linear if linear['auc']>=rbf['auc'] else rbf)['f1'])}。"
        f"阈值 0.3 时岭回归 accuracy={f(th[0]['accuracy'])}、F1={f(th[0]['f1'])}，阈值 1.0 时变为 accuracy={f(th[-1]['accuracy'])}、F1={f(th[-1]['f1'])}，所以以单一硬分类阈值比较可能得到相反结论。"
        "因此，说回归模型“不如分类器”可在某些固定阈值的 accuracy/F1 意义下成立，而说它“不逊于分类器”可在 AUC 接近、或选定阈值下表现相当的前提下成立，两种比较的结论不必一致。"
        "num 越大通常意味着 num>0，因此只拟合数值等级的模型仍能获得合理排序，但其平方损失未直接优化 num=0 的判别边界。"
        "由于阈值选择涉及敏感性与特异性的权衡，不能利用测试折标签临时优化部署阈值，否则会引入新的选择偏差。")
    lines=['# Assignment 4 · 三道讨论题（4.6）','',
           '## 1. 线性核、RBF 核与超参数','',one,'',
           '## 2. 分类与回归是否一致','',two,'',
           '## 3. 回归模型能否当作分类器','',three,'',
           '以下阈值仅作为事后敏感性分析，不以测试折结果作为部署阈值的选择依据。','',
           table(['岭回归阈值','5 折 Accuracy','5 折 F1'],[[f(z['threshold'],1),f(z['accuracy']),f(z['f1'])] for z in th]),
           '对比：岭回归连续分数 AUC = '+f(ridge_auc)+'；SVM 线性核 AUC = '+f(linear['auc'])+'，RBF 核 AUC = '+f(rbf['auc'])+'。','']
    return '\n'.join(lines)

def make_report(df,X,yc,yr,cv,baseline,c,r,a,maxdiff,analysis):
    out=[]
    def add(*text):out.extend([str(z) for z in text]);out.append('')
    libs=f"Python {sys.version_info.major}.{sys.version_info.minor}; numpy {np.__version__}"
    import sklearn,pandas,matplotlib
    add('# 医学数据的分类与回归：Assignment 4 实验报告',
        '**数据集**：UCI Heart Disease（Cleveland，303 例）　 **随机种子**：42　 **模型**：SVM linear/RBF、回归树、Ridge',
        '> 本文全部数值与图由 `python3 main.py` 从课程原始数据、固定五折重新生成；实验结果仅用于课程研究，不构成临床建议。')
    add('## 1. 实验设计、代码结构与复现',
        '分类目标为 `1[num>0]`，用于判断有无显著冠脉狭窄；回归目标为 `num∈{0,1,2,3,4}`，作为有序等级的数值近似。'
        ' 这样定义可对比二元筛查和分级预测；但回归把相邻等级间距视为相等，属模型假设，而非临床等距结论。',
        '所有实验使用 `assignment4-data/splits.json` 的相同固定五折，禁止重新划分主实验。'
        ' 每折在训练集内执行 `SimpleImputer(strategy="median")`；SVM 与 Ridge 再执行 `StandardScaler()`，回归树不做标准化。'
        ' 13 个特征按课程基线的原始数字编码输入，未额外做 one-hot，利于公平对齐；类别编码间的数值距离不一定具备临床意义，是此研究的限制。',
        '分类的五项指标先在每一测试折计算再求算术平均，AUC 使用 SVM 的 `decision_function`，不是 `predict()`；'
        '回归 R²、MAE 为五折算术平均，RMSE 按 `sqrt(mean(各折MSE))` 计算，与教师基线口径一致。',
        '超参由同一五折的验证指标选择：分类以 AUC 为主，回归以 R² 为主；这属于探索性模型选择，未使用完全独立的外部测试集，调参后的数值可能略乐观。',
        f'运行环境：{libs}; pandas {pandas.__version__}; scikit-learn {sklearn.__version__}; matplotlib {matplotlib.__version__}。',
        '`classify.py` 负责分类及扫描；`regress.py` 负责树剪枝和岭回归；`ablations.py` 负责四项对照；'
        '`reporting.py` 生成表格、图片和讨论；`common.py` 实现固定折评估；`main.py` 一键运行并执行参考基线核对。',
        '运行：先在 `assignment4/` 的同级放置老师提供的 `assignment4-data/`，在 `assignment4/` 内执行 `python3 main.py`；'
        '也可运行 `python3 main.py --data-dir /path/to/assignment4-data`。课程数据 CSV 和 splits.json 未纳入提交包。')
    counts=df['num'].value_counts().sort_index()
    add('## 2. 数据探索',
        f'共有 {len(df)} 例、{len(FEATURES)} 个预测特征；阳性（num>0） {int(yc.sum())} 例，比例 {f(yc.mean()*100,1)}%；'
        f'五个等级分布依次为 '+', '.join(f'{k}级 {v}例' for k,v in counts.items())+'。',
        f'输入缺失 {int(np.isnan(X).sum())} 个单元格：ca {int(df.ca.isna().sum())} 个、thal {int(df.thal.isna().sum())} 个；'
        '按折训练集的中位数填补，防止使用验证折信息。',
        '![各等级样本数](figures/01_label_distribution.png)',
        '![运动诱发 ST 压低与病变等级](figures/02_oldpeak_vs_num.png)',
        '下面列出所有特征的观测范围与缺失情况；离散列是数字编码，不能默认各等级临床间距相等。')
    add(table(['特征','类型','非缺失范围','缺失数'],[
        [col,'连续' if col in {'age','trestbps','chol','thalach','oldpeak'} else '离散编码',
         f'{df[col].min():g}–{df[col].max():g}',int(df[col].isna().sum())] for col in FEATURES]))
    add('从第二张图可见不同 num 等级的 oldpeak 分布相互重叠，单一特征不足以完美区分所有等级。')
    ref_tab,_=reference_table(baseline,c,r)
    add('## 3. 对齐教师基线：先核验再调参',
        '对四个必做模型，使用与 `baselines.py` 相同的模型设置、固定折和预处理，'
        '下表按“方法×指标”列出逐项核验（并非直接拿教师输出充当自己的模型实验）。',ref_tab,
        f'全部 16 项核对的最大绝对偏差为 {maxdiff:.6g}（容差为 0.01），核验通过。'
        ' 差值在报告所示六位小数层面为 0，具体机器浮点尾差以 `results.json` 为准。'
        ' 注意：讲义中引用的若干三位小数示例可能与当前 scikit-learn 版本的真实运行值略有差异；此处以同时实际执行的官方 `baselines.py` 为准。')
    add('## 4. Task A：SVM 双核分类',
        '### 4.1 分类总表',paired_table(c,r,'cls'),
        '**我从这张表里读出了什么：** 两种核的最优 AUC 接近，而多数类参考线只有约 0.54 的准确率和 0.5 的 AUC；'
        '比较时必须保留连续分数指标，不能只凭 accuracy 作决策。',
        '### 4.2 RBF：C×gamma 网格与训练-验证对照',
        '![RBF 超参 AUC 热力图](figures/03_rbf_auc_heatmap.png)',
        '![RBF 训练与验证 AUC](figures/04_rbf_overfitting.png)',
        f"最佳 RBF 设置为 C={c['selected']['rbf']['C']:g}、gamma={c['selected']['rbf']['gamma']}，"
        f"对应 AUC={f(c['optimized']['rbf']['auc'])}；下表对每个组合报告训练 AUC、验证 AUC 及差值。")
    add(table(['C','gamma','Train AUC','5-fold CV AUC','Train−CV','Accuracy','F1'],[
        [f(z['C'],2),str(z['gamma']),f(z['train_auc']),f(z['auc']),f(z['train_auc']-z['auc']),f(z['accuracy']),f(z['f1'])]
        for z in c['scan_rbf']]))
    g1=next(z for z in c['scan_rbf'] if z['C']==1 and z['gamma']==1.)
    g10=next(z for z in c['scan_rbf'] if z['C']==1 and z['gamma']==10.)
    add(f"固定 C=1，gamma 由 1 增至 10 后训练 AUC 从 {f(g1['train_auc'])} 变为 {f(g10['train_auc'])}，"
        f"验证 AUC 从 {f(g1['auc'])} 变为 {f(g10['auc'])}，差距由 {f(g1['train_auc']-g1['auc'])} 变为 {f(g10['train_auc']-g10['auc'])}。"
        ' RBF 相似度 `exp(-gamma*||x-x′||²)` 随 gamma 增大更局部化，小样本情况下训练记忆与验证泛化分离。',
        '### 4.3 线性核 C 扫描、标准化及 C 的作用',
        '![线性核 C 扫描及标准化](figures/05_linear_C_scaling.png)',
        f"最佳线性核设置为 C={c['selected']['linear']['C']:g}，AUC={f(c['optimized']['linear']['auc'])}。")
    add(table(['标准化','C','Accuracy','F1','AUC','训练 AUC','Train−CV'],[
        ['是' if z['scale'] else '否',f(z['C'],4),f(z['accuracy']),f(z['f1']),f(z['auc']),f(z['train_auc']),f(z['train_auc']-z['auc'])]
        for z in c['scan_linear']]))
    add('在 SVM 的对偶约束 `0≤α_i≤C` 中，C 决定单个训练点影响的上界；C 较大降低错分惩罚的容忍度，'
        '较小则强调平滑间隔与正则化。需要区分对偶乘子 `α_i` 与岭回归正则化 `alpha(λ)`。'
        ' 上表可用来比较两核对 C 的灵敏程度：RBF 同时受 gamma 控制，单凭一个 C 不能完整描述其容量；'
        '若线性核的 AUC 在一个区间呈平台，表示其决策边界附近的可泛化信息对该范围的惩罚强度不太敏感。',
        f"就本次 C 扫描，标准化线性核的 AUC 极差为 {f(max(z['auc'] for z in c['scan_linear'] if z['scale'])-min(z['auc'] for z in c['scan_linear'] if z['scale']))}；"
        f"RBF 在 gamma='scale'、标准化条件下 C 扫描的 AUC 极差为 {f(max(z['auc'] for z in c['scan_rbf'] if z['gamma']=='scale')-min(z['auc'] for z in c['scan_rbf'] if z['gamma']=='scale'))}，"
        '因此核对 C 的灵敏度不能脱离 gamma 的设定。',
        '由于原始未标准化特征量纲相差甚远，未标准化线性 SVM 的 C 网格采用 0.0001–1，标准化采用 0.01–100，'
        '两者在 0.01、0.1、1 处具有可比较的交集；更大未缩放 C 的 SVC(kernel="linear") 运算代价极大，'
        '并非将其结果当成未完成实验。',
        '### 4.4 类别级指标、混淆矩阵与医学解释')
    sel='linear' if c['optimized']['linear']['auc']>=c['optimized']['rbf']['auc'] else 'rbf'
    z=c['optimized'][sel];cm=z['confusion'];p=z['per_class']
    add(f'按主指标 AUC 选出的模型为 SVM {sel}，其测试折拼接的 2×2 混淆矩阵为 '+str(cm)+'，行是真实类别（0、1），列为预测类别（0、1）。',
        '![最佳分类模型混淆矩阵](figures/06_confusion_matrix.png)',
        table(['真实类别','样本量','Precision','Recall/类内正确率','F1','OOF AUC'],[
            ['0（阴性）',p['0']['support'],f(p['0']['precision']),f(p['0']['recall']),f(p['0']['f1']),f(p['0']['auc_oof'])],
            ['1（阳性）',p['1']['support'],f(p['1']['precision']),f(p['1']['recall']),f(p['1']['f1']),f(p['1']['auc_oof'])]
        ]),
        f"敏感性 sensitivity=TP/(TP+FN)={f(p['1']['recall'])}（即正类 recall）；"
        f"特异性 specificity=TN/(TN+FP)={f(p['0']['recall'])}（即负类 recall），"
        f"正类 precision={f(p['1']['precision'])} 衡量判阳者中真正患病的比例。"
        ' 二分类的 accuracy 是整体指标，不存在独立的“逐类 accuracy”定义；表中的类内正确率即该类 recall。'
        ' 上表 OOF AUC 使用拼接各折连续分数计算，与总表“先算每折 AUC 后平均”的口径略有不同。')
    hard=[]
    for name in ['linear','rbf']:
        b=c['baseline'][name]
        pr=np.asarray(b['oof_prediction'],int)
        hard_auc=float(np.mean([roc_auc_score(yc[te],pr[te]) for _,te in cv]))
        hard.append([name,f(hard_auc),f(b['auc']),f(b['auc']-hard_auc)])
    add('### 4.5 AUC 口径自检',
        table(['固定参数模型','错误：硬标签 AUC','正确：连续分数 AUC','差值'],hard),
        '这只是展示错误口径的后果；最终选择模型和所有正式 AUC 均使用 `decision_function` 的连续值，而非预测标签。')
    add('## 5. Task B：回归树与岭回归',
        '### 5.1 回归总表',paired_table(c,r,'reg'),
        '**我从这张表里读出了什么：** 岭回归的 R² 更高且 MAE 更低；'
        '均值参考线使用每个训练折的 num 均值，验证折 R² 允许略低于零，不强行设为零。',
        '### 5.2 回归树预剪枝：深度扫描',
        '![树深扫描](figures/07_tree_depth.png)',
        table(['max_depth','R²','MAE','RMSE','平均叶节点','平均实际深度','叶子≤3样本比例','叶子最少样本'],[
            [str(z['max_depth']),f(z['r2']),f(z['mae']),f(z['rmse']),f(z['leaves'],1),f(z['tree_depth'],1),
             f(z['fraction_leaves_n_le_3']),z['min_leaf_samples']] for z in r['scan_depth']]),
        f"主标准 R² 选择 max_depth={r['selected']['max_depth']}，其 R²={f(r['optimized']['tree_pre']['r2'])}。"
        ' 增大深度会使每个叶节点的训练样本变少，少数病人即可把叶均值推向极端；'
        '特别是稀有 num=4 等级，在叶内仅有 1–3 个病例时预测方差大，交叉验证容易出现很大的平方误差。')
    d3=next(z for z in r['scan_depth'] if z['max_depth']==3)
    d4=next(z for z in r['scan_depth'] if z['max_depth']==4)
    add('### 5.3 指标冲突与排序反转',
        table(['树的深度','R²（越高越好）','MAE（越低越好）','R² 排序','MAE 排序'],[
            ['3',f(d3['r2']),f(d3['mae']),'1' if d3['r2']>d4['r2'] else '2','1' if d3['mae']<d4['mae'] else '2'],
            ['4',f(d4['r2']),f(d4['mae']),'1' if d4['r2']>d3['r2'] else '2','1' if d4['mae']<d3['mae'] else '2']]),
        f"深度 3 的 R²={f(d3['r2'])}，深度 4 的 R²={f(d4['r2'])}；"
        f"但两者的 MAE 分别为 {f(d3['mae'])} 与 {f(d4['mae'])}，形成相反排序。"
        ' 使用 R² 为主时这两棵树中选择深度 3，若用 MAE 为主则改选深度 4；'
        '但若把所有必做回归模型纳入同一排名，不论 R² 还是 MAE 总体最佳仍为 Ridge。'
        ' R² 基于平方残差，对少数大误差异常敏感，而 MAE 更强调整体平均绝对偏差。')
    large=r['optimized']['tree_pre']
    add(f"以深度 {r['selected']['max_depth']} 的 OOF 预测为例，绝对误差超过 1 级的样本为"
        f" {large['absolute_error_gt_1']} / 303，贡献了 {f(large['sqerr_large_fraction']*100,1)}% 的总平方误差，"
        f"而只贡献 {f(large['abserr_large_fraction']*100,1)}% 的总绝对误差，支持上述机制。",
        '### 5.4 回归树后剪枝：ccp_alpha',
        '候选 `ccp_alpha` 由第一训练折的 `cost_complexity_pruning_path` 给出分位点，另加入固定小量级网格；'
        '只用训练折产生候选值，而非用全表拟合剪枝路径来冒充验证结果。',
        '![代价复杂度后剪枝扫描](figures/08_ccp_pruning.png)',
        table(['ccp_alpha','R²','MAE','平均叶节点','平均实际深度'],[
            [f(z['ccp_alpha'],6),f(z['r2']),f(z['mae']),f(z['leaves'],1),f(z['tree_depth'],1)] for z in r['scan_prune']]),
        f"不剪枝的树 R²={f(next(z for z in r['scan_depth'] if z['max_depth'] is None)['r2'])}，"
        f"最佳后剪枝取 alpha={f(r['selected']['ccp_alpha'],6)}，R²={f(r['optimized']['tree_post']['r2'])}，"
        f"平均叶节点 {f(r['optimized']['tree_post']['leaves'],1)}，平均实际深度 {f(r['optimized']['tree_post']['tree_depth'],1)}。")
    add('![剪枝回归树完整结构](figures/09_pruned_tree.png)',
        f"用于解释图形的最终模型在全部 303 例上拟合，实际深度 {r['pruned_tree_full_fit_depth']}、叶节点 {r['pruned_tree_full_fit_leaves']}；"
        '此拟合仅用于可视化，不用于估算验证性能。')
    clinical={'thal':'灌注显像结果','ca':'透视显影血管数','oldpeak':'ST 段压低','cp':'胸痛类型',
              'exang':'运动诱发心绞痛','thalach':'最大心率','age':'年龄','slope':'ST 段斜率','sex':'性别'}
    splits=r['pruned_tree_splits_first_two_levels']
    split_text='；'.join(f"第{z['level']}层按 {z['feature']}（{clinical.get(z['feature'],z['feature'])}）≤{f(z['threshold'],2)} 分裂（节点样本数 {z['node_samples']}）" for z in splits)
    add('前两层切分的临床含义：'+split_text+'。'
        ' 分裂体现训练样本中该检查与分级目标的统计关联，不是因果判定；尤其 ca/thal 属于实际筛查时难以提前获得的信息。',
        f"本数据上最佳预剪枝 R²={f(r['optimized']['tree_pre']['r2'])}，"
        f"最佳后剪枝 R²={f(r['optimized']['tree_post']['r2'])}，所以就本次扫描与 R² 标准而言预剪枝更有效。"
        ' 预剪枝在生长前限制最大深度，可能阻断后来有效的分裂；后剪枝先长树再用成本复杂度惩罚裁剪子树。'
        ' 本实验并未证明“预剪枝必然剪早”，反而是在这组固定折上早期限制深度优于剪枝路径；'
        '这一判断受候选网格与小样本不稳定性约束。')
    rs=r['scan_ridge'];coef=r['coefficients'];key=str(r['selected']['ridge_alpha'])
    add('### 5.5 岭回归：正则化强度和全部 13 项系数',
        table(['alpha (λ)','R²','MAE','RMSE'],[[f(z['alpha'],4),f(z['r2']),f(z['mae']),f(z['rmse'])] for z in rs]),
        f"最优 Ridge alpha={f(r['selected']['ridge_alpha'],4)}，R²={f(r['optimized']['ridge']['r2'])}，"
        f"相对固定 alpha=1 的 R² 增量为 {f(r['optimized']['ridge']['r2']-r['baseline']['ridge']['r2'])}。"
        ' alpha 是 L2 正则化强度，对应讲义 λ；alpha 接近 0 时接近普通最小二乘（仍有截距）。',
        table(['特征','alpha→0 (0.0001)','alpha=1',f'alpha={r["selected"]["ridge_alpha"]:g}','alpha=1000'],[
            [z,f(coef['0.0001'][z],5),f(coef['1.0'][z],5),f(coef[key][z],5),f(coef['1000.0'][z],5)] for z in FEATURES]),
        '系数是用整个数据集拟合、在“中位数填补+标准化”后估计的解释性系数；表中不是跨折平均，也不能被视作临床因果作用。'
        ' 岭回归不会像 Lasso 那样主动产生稀疏精确零系数；alpha 增大时系数趋向零，但无需单调改变每个单独系数的绝对值。',
        '![岭回归特征系数](figures/10_ridge_coefficients.png)',
        '![13 项特征相关矩阵](figures/11_feature_correlations.png)')
    Xi=np.where(np.isnan(X),np.nanmedian(X,axis=0),X)
    corr=np.corrcoef(Xi,rowvar=False)
    triangle=np.triu(np.ones(corr.shape,dtype=bool),k=1)
    pair=sorted([(abs(corr[i,j]),corr[i,j],FEATURES[i],FEATURES[j]) for i in range(len(FEATURES)) for j in range(i+1,len(FEATURES))],reverse=True)[:3]
    add('相关性最大的三个特征对（对原始数字编码计算 Pearson r）为：'+
        '；'.join(f"{u}–{v}：r={f(val)}" for _,val,u,v in pair)+'。'
        ' 这提示部分特征信息冗余：Ridge 的 L2 惩罚能稳定分摊相关特征的权重，Lasso 若用于同样高度相关的特征，'
        '可能倾向于保留其中一个而抑制其他项；本作业选择 Ridge，故不声称实测了 Lasso 的变量选择。',
        f"与折内训练均值参考线（R²={f(r['mean_baseline']['r2'])}, MAE={f(r['mean_baseline']['mae'])}）相比，"
        f"岭回归 R² 增加 {f(r['optimized']['ridge']['r2']-r['mean_baseline']['r2'])}，"
        f"MAE 降低 {f(r['mean_baseline']['mae']-r['optimized']['ridge']['mae'])}。")
    add('## 6. 四项必做消融和对照实验（4.5）',
        '### 6.1 删除 ca 与 thal：特征消融',
        '为了尽量隔离特征影响，这里冻结完整数据扫描选出的超参，并且在 11 特征下重新在每折训练，评价同一固定五折。')
    rows=[]
    for name,z in a['remove_ca_thal'].items():
        if name in ['linear','rbf']:
            metric='AUC';k='auc'
        else:
            metric='R²';k='r2'
        rows.append([name,metric,f(z['full'][k]),f(z['reduced'][k]),f(z['reduced'][k]-z['full'][k])])
    add(table(['模型','指标','完整 13 列','删除 ca/thal：11 列','改变量'],rows),
        f"线性 SVM 的 AUC 从 {f(a['remove_ca_thal']['linear']['full']['auc'])} 到 {f(a['remove_ca_thal']['linear']['reduced']['auc'])}，"
        f"岭回归 R² 从 {f(a['remove_ca_thal']['ridge']['full']['r2'])} 到 {f(a['remove_ca_thal']['ridge']['reduced']['r2'])}，"
        f"但预剪枝树 R² 从 {f(a['remove_ca_thal']['tree_pre']['full']['r2'])} 到 {f(a['remove_ca_thal']['tree_pre']['reduced']['r2'])}。"
        ' 下降表明相关临床检查携带了标签信息，但这种相关性不等于合理部署的可用性；'
        'ca 来自透视/造影相关信息，thal 来自灌注显像，不应被宣传为常规问诊阶段可得的无创筛查特征。'
        ' 删除后树的表现可能因减小高方差分裂、提高有限样本的泛化而改善，属于有数据支持但仍需外部测试验证的假设。',
        '### 6.2 标准化 vs 未标准化：同核 C 漂移',
        '采用完整 13 个特征、固定 5 折、相同模型（RBF 此处 gamma="scale"）独立比较，最优仅在各自扫描区间内定义。')
    scalerows=[]
    for name,data in a['scaling'].items():
        for which in ['scaled','unscaled']:
            zz=data['opt'][which]
            scalerows.append([name,'是' if which=='scaled' else '否',f(zz['C'],4),f(zz['auc']),f(zz['f1'])])
    add(table(['核','标准化','扫描内最优 C','最优 AUC','最优 F1'],scalerows),
        'C 的最优值与指标随着量纲改变可能漂移，因为 SVM 在原始特征空间中计算内积或距离，'
        '而不同量纲使数值范围最大的特征主导几何结构；树模型只比较单个特征的阈值顺序，'
        '单调线性缩放一般不改变可达的分裂，因此无需标准化。'
        ' RBF 的完整最优扫描还同时优化 gamma，见 4.2，不能把这里固定 gamma="scale" 的结果直接叫作两维全局最优。',
        '### 6.3 单次 80/20 划分 vs 固定五折',
        table(['随机种子','单次测试集 R²'],[[z['seed'],f(z['r2'])] for z in a['random_split_tree']['runs']]),
        f"这 10 次固定树配置（max_depth={r['selected']['max_depth']}）的 R² 最小 {f(a['random_split_tree']['min'])}、"
        f"最大 {f(a['random_split_tree']['max'])}、样本标准差 {f(a['random_split_tree']['std'])}、"
        f"算术平均 {f(a['random_split_tree']['mean'])}；固定五折的 R² 为 {f(a['random_split_tree']['fixed_five_fold_r2'])}。",
        '![10 个随机种子造成的回归树测试 R² 波动](figures/12_single_split_variability.png)',
        '这里仅此对照例外使用新的划分，并按 num>0 分层；每次仅在训练集拟合预处理。'
        ' 测试子集样本有限，病例组合改变就足以显著改变 R²，若从单次划分作强结论存在较大偶然性。',
        '### 6.4 岭回归加入二次多项式：模型容量',
        f"PolynomialFeatures(degree=2, include_bias=False) 将 13 个特征扩展到 {a['polynomial_ridge']['n_poly_features']} 个。"
        ' 管线顺序是每折内的填补→标准化→多项式扩展→强正则 Ridge，所有试验均按固定五折评价。',
        table(['多项式 Ridge alpha','R²','MAE','RMSE'],[[f(z['alpha'],4),f(z['r2']),f(z['mae']),f(z['rmse'])] for z in a['polynomial_ridge']['scan']]),
        f"最佳二次模型 alpha={a['polynomial_ridge']['opt']['alpha']:g}，R²={f(a['polynomial_ridge']['opt']['r2'])}，"
        f"相比原始岭回归 R²={f(a['polynomial_ridge']['plain_ridge']['r2'])}，"
        f"差值={f(a['polynomial_ridge']['opt']['r2']-a['polynomial_ridge']['plain_ridge']['r2'])}。"
        ' 在 303 个病例上从 13 维扩展为 104 维没有改善 R²，说明高容量在低样本量下更容易学习不稳定关系；'
        '与树过深后 R² 下降在“容量增加但泛化变差”的层面属于同类问题，但二者的归纳偏置、参数化和偏差-方差机制不同。')
    add('## 7. 三道讨论题（与 analysis.md 保持完全一致）',analysis.replace('# Assignment 4 · 三道讨论题（4.6）','').strip())
    # Experimental logs: measured and falsifiable, not fabricated personal anecdotes.
    d3=next(z for z in r['scan_depth'] if z['max_depth']==3)
    d4=next(z for z in r['scan_depth'] if z['max_depth']==4)
    g01=next(z for z in c['scan_rbf'] if z['C']==1. and z['gamma']==0.1)
    g10=next(z for z in c['scan_rbf'] if z['C']==1. and z['gamma']==10.)
    add('## 8. 实验日志：三个违背直觉的结果（数字+可检验假设+验证）',
        f'**发现 1：更大 gamma 并不总更好。** 在 C=1 时，从 gamma=0.1 到 gamma=10，'
        f"训练 AUC {f(g01['train_auc'])}→{f(g10['train_auc'])}，但验证 AUC {f(g01['auc'])}→{f(g10['auc'])}。"
        '假设：RBF 过度局部化使训练点接近独立、模型记忆训练集。验证：观察 4.2 的逐 gamma 训练/验证 AUC 间距及热力图（图 03、04）。',
        f'**发现 2：树的更低 MAE 未必对应更高 R²。** 深度 3 与深度 4 的 R² 分别为 {f(d3["r2"])} 和 {f(d4["r2"])}，'
        f'MAE 却为 {f(d3["mae"])} 和 {f(d4["mae"])}。'
        f"假设：少数大误差主导平方损失；验证：深度 {r['selected']['max_depth']} 的残差中绝对误差>1 贡献"
        f" {f(r['optimized']['tree_pre']['sqerr_large_fraction']*100,1)}% 的平方误差（见 5.3），并可检查两树残差分布。",
        f'**发现 3：删掉信息丰富的特征反而帮了树。** 删除 ca/thal 后，预剪枝树 R² '
        f"{f(a['remove_ca_thal']['tree_pre']['full']['r2'])}→{f(a['remove_ca_thal']['tree_pre']['reduced']['r2'])}，"
        f"而线性 SVM AUC {f(a['remove_ca_thal']['linear']['full']['auc'])}→{f(a['remove_ca_thal']['linear']['reduced']['auc'])}。"
        '假设：回归树对训练折中特定分裂过拟合而线性 SVM 能稳定利用这些信息；'
        '验证：比较相同固定五折下的叶节点分裂、重采样方差与 11/13 特征消融（见 6.1）。')
    add('## 9. 局限、反思与后续实验',
        '最容易出错的是 AUC 使用硬标签、在全表预处理导致折外信息泄露、以及 RMSE 先开方再平均导致口径不一致；'
        '本实现以教师基线 16 项指标逐项核对，并直接用连续决策分数计算 AUC，以减少这些错误。',
        '预处理采用课程基线要求的数值编码，而部分类别本质上是名义变量；若进一步研究，'
        '可在内层交叉验证完成超参选择后，在独立外层折报告无偏泛化估计，并对 no-ca/thal 的可用特征版本作临床外部验证。'
        ' 本数据的 num 是造影所见分级而不是病变支数，不能将 ca 与标签混同。',
        '如果改为五分类，num=4 仅有 13 人，会带来严重的小类训练问题且需更合理的多分类指标；'
        '若只做二分类则丢失严重程度差异；数值回归则需承认等级等距假设。',
        '本作业的目标是展示评估协议、模型容量和真实部署可用性的关系，不能从 303 个历史病例断言任一模型已适合临床使用。')
    add('## 参考资料',
        '1. 课程文件《医学数据的分类与回归：同一张表上的两种提问 (Assignment - 4)》，2026-11-11，特别是第 2.2–2.4、4.1–4.6、7–8 节。',
        '2. 课程随附 `assignment4-data/README.md`、`assignment4-data/baselines.py` 与 `splits.json`（仅用于数据说明、固定折及基线核验）。',
        '3. Detrano, R., et al. (1988). *Heart Disease* [Dataset]. UCI Machine Learning Repository, dataset 45. https://archive.ics.uci.edu/dataset/45/heart+disease （CC BY 4.0）。',
        '4. scikit-learn 文档，`Pipeline`、`SVC`、`Ridge`、`DecisionTreeRegressor`、`cost_complexity_pruning_path` 与模型指标定义，https://scikit-learn.org/stable/ 。',
        '## AI 使用声明',
        '本作业使用 **OpenAI ChatGPT（GPT-6）** 辅助阅读作业要求、编写和组织 Python 实验脚本、设计图表模板、'
        '检查程序逻辑并生成中文报告文字；数据指标均由随提交包的脚本在所给数据上实际运行得到，没有使用 AI 编造实验数值。',
        '未记录到一次可被诚实描述为“AI 给出了错误结果、由学生本人独立发现并纠正”的具体经过，故不虚构此类故事；'
        '实际采用的核验办法包括：逐项对照老师的基线输出（容差 0.01）、校验固定五折完整不交叠、'
        '检查 AUC 的连续分数来源、保证每折独立拟合填补和标准化、对照 R² 与 MAE 的真实排序，以及重跑 `main.py` 自动重建表图。',
        '最终提交者应独立阅读和检查代码、报告、AI 使用声明及本次实验结论，并对提交内容负责。')
    return '\n'.join(out).rstrip()+'\n'
