# Assignment 4 — 医学数据分类与回归

本目录包含 **课程要求的所有代码、Markdown 报告与生成图表**，不包含课程禁止提交的 CSV / splits.json。

## 目录关系

请把老师提供的数据目录和要提交的代码目录放在同一层：

```text
course-repository/
├── assignment4/             # 仅提交这个目录到 GitHub
│   ├── main.py
│   ├── classify.py
│   ├── regress.py
│   ├── ablations.py
│   ├── common.py
│   ├── reporting.py
│   ├── requirements.txt
│   ├── report.md
│   ├── analysis.md
│   ├── figures/
│   └── results.json, mine.json, baseline.json
└── assignment4-data/        # 本地保留，不要推送到 GitHub
    ├── heart_cleveland.csv
    ├── splits.json
    ├── baselines.py
    └── README.md
```

## 复现

```bash
cd assignment4
python3 -m pip install -r requirements.txt
python3 main.py
```

也可明确指定课程数据的位置：

```bash
python3 main.py --data-dir ../assignment4-data
```

`main.py` 会重算所有表与图，覆盖当前目录中的 `report.md`、`analysis.md`、
`figures/*.png`、`results.json`、`mine.json`、`baseline.json`。
所有预处理均在固定交叉验证训练折内部重新拟合。

老师的 `--verify` 也可手工运行：

```bash
cd ../assignment4-data
python3 baselines.py --verify ../assignment4/mine.json
```

如果你打算修改报告，请先修改 `reporting.py` 的模板再重新运行，避免 `main.py` 覆盖手动文字修改。

**重要**：报告附有真实的 AI 使用说明；提交人应阅读报告、核对内容，并确保符合课程独立完成的规定。
