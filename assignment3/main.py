"""Reproduce every reported experiment, figure, table, and short answer.

From the course-repository root: python assignment3/main.py
Place the course-provided glucose_env.py next to the assignment3 directory.
No training trajectories or learned model weights are written to disk.
"""

import argparse
import hashlib
import platform
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
try:
    from glucose_env import GlucoseEnv, collect_random_episodes
except ModuleNotFoundError as exc:
    raise SystemExit("Place the provided glucose_env.py next to assignment3/, then rerun.") from exc
from model_based import ModelBasedAgent
from q_learning import QLearningAgent

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

STATES = [f"B{i}" for i in range(1, 10)]
ACTIONS = ["w", "g", "i1", "i2"]
ONLINE_SEEDS = [11, 22, 33, 44, 55]


BLUE, ORANGE = "#0072B2", "#D55E00"


def moving_average(values, window=50):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not isinstance(window, int) or not 1 <= window <= len(values):
        raise ValueError("window must be an integer between 1 and the 1-D series length")
    return np.convolve(values, np.ones(window) / window, mode="valid")


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "figure.dpi": 110, "savefig.dpi": 300,
    })


def save_figure(fig, name, output_dir, audits):
    """Save a 300 dpi PNG and audit the rendered text boundaries."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    issues = []
    # Matplotlib may allocate tick artists outside the current view interval;
    # those artists are not actually drawn and must not trigger false alarms.
    outside_ticks = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if tick.get_loc() < lo - 1e-9 or tick.get_loc() > hi + 1e-9:
                    outside_ticks.update((id(tick.label1), id(tick.label2)))
    for text in fig.findobj(match=matplotlib.text.Text):
        if text.get_visible() and text.get_text() and id(text) not in outside_ticks:
            bounds = text.get_window_extent(renderer)
            if bounds.width and bounds.height:
                if (bounds.x0 < -1 or bounds.y0 < -1 or
                        bounds.x1 > fig.bbox.width + 1 or bounds.y1 > fig.bbox.height + 1):
                    issues.append("outside canvas: " + text.get_text())
    for ax in fig.axes:
        for tick_labels in (ax.get_xticklabels(), ax.get_yticklabels()):
            boxes = [t.get_window_extent(renderer) for t in tick_labels
                     if t.get_visible() and t.get_text() and id(t) not in outside_ticks]
            if any(first.overlaps(second) for first, second in zip(boxes, boxes[1:])):
                issues.append("overlapping adjacent tick labels")
    audits[name] = issues
    if issues:
        raise RuntimeError(f"Figure layout audit failed for {name}: {issues}")
    fig.savefig(output_dir / f"{name}.png", dpi=300)
    plt.close(fig)


def interval_figure(row_labels, results, colors, markers, title, note):
    """Aligned horizontal estimates and intervals, with explicit detail scales.

    Horizontal intervals make small rates legible without encoding magnitudes
    as bars on a truncated baseline. Each numeric interval is printed as well.
    """
    n_rows = len(row_labels)
    if not n_rows or not all(len(items) == n_rows for items in (results, colors, markers)):
        raise ValueError("each row needs a label, result, color and marker")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.0 + 0.66 * n_rows),
                             sharey=True, layout="constrained")
    specs = [
        ("mean_return", "return_ci", 1, "a   Mean return", "Undiscounted return", "Detail scale", 8),
        ("target_fraction", "target_ci", 100, "b   Time in target B3", "Target occupancy", "Zoomed percentage axis", 3),
        ("failure_rate", "failure_ci", 100, "c   B1 termination", "Termination rate", "Axis starts at 0%", 0.5),
    ]
    y_positions = np.arange(n_rows - 1, -1, -1)
    for ax, (key, ci_key, factor, heading, xlabel, scale_note, min_span) in zip(axes, specs):
        points = np.array([result[key] * factor for result in results])
        intervals = np.array([result[ci_key] for result in results]) * factor
        low, high = float(intervals.min()), float(intervals.max())
        if key == "failure_rate":
            xmin, xmax = 0.0, min(100, max(min_span, high * 1.25))
        else:
            center = (low + high) / 2
            span = max(min_span, (high - low) * 1.65)
            xmin, xmax = center - span / 2, center + span / 2
            if factor == 100:
                xmin, xmax = max(0, xmin), min(100, xmax)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.55, n_rows - 0.25)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E2E8F0", linewidth=0.7)
        for y in y_positions:
            ax.axhline(y, color="#F1F5F9", linewidth=0.7, zorder=0)
        for y, value, (lo, hi), color, marker in zip(y_positions, points, intervals, colors, markers):
            ax.hlines(y, lo, hi, color=color, linewidth=2.1, zorder=2)
            ax.plot([lo, hi], [y, y], "|", color=color, markersize=8, markeredgewidth=1.5, zorder=2)
            ax.plot(value, y, marker=marker, color=color, markersize=6.5,
                    markeredgecolor="white", markeredgewidth=0.6, zorder=3)
            suffix = "%" if factor == 100 else ""
            label = f"{value:.2f}{suffix}  [{lo:.2f}, {hi:.2f}]"
            ax.annotate(label, (value, y), xytext=(0, 10), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color="#0F172A")
        ax.set_title(heading, loc="left", fontweight="bold", pad=24)
        ax.text(0, 1.025, scale_note, transform=ax.transAxes, fontsize=7.5, color="#64748B")
        ax.set_xlabel(xlabel, labelpad=7)
        ax.xaxis.set_major_locator(MaxNLocator(4, min_n_ticks=4))
        if factor == 100:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
        ax.tick_params(axis="y", length=0, pad=10)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#CBD5E1")
    axes[0].set_yticks(y_positions, labels=row_labels)
    axes[0].tick_params(axis="y", labelsize=9)
    fig.suptitle(title, fontsize=12, fontweight="bold", x=0.02, ha="left")
    fig.supxlabel(note, fontsize=7.5, color="#475569")
    return fig


def make_figures(model, q_agent, evaluations, ablation, online, figures_dir):
    setup_style()
    states, actions = model.states, model.actions
    audits = {}
    counts = np.array([[model.counts[(s, a)] for a in actions] for s in states])
    # Each of the 36 categorical pairs is shown, plus the count distribution.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained", width_ratios=[1.8, 1])
    x = np.arange(9)
    for i, (action, color, hatch) in enumerate(zip(
            actions, [BLUE, ORANGE, "#009E73", "#CC79A7"], ["", "//", "..", "xx"])):
        axes[0].bar(x + (i - 1.5) * 0.2, counts[:, i], 0.2, label=action,
                    color=color, hatch=hatch, edgecolor="white", linewidth=0.3)
    axes[0].set(xticks=x, xticklabels=states, xlabel="State", ylabel="Observed transitions",
                title="a  Visits to every state-action pair")
    axes[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    axes[0].set_ylim(0, counts.max() * 1.2)
    axes[1].hist(counts.ravel(), bins=10, color=BLUE, edgecolor="white")
    axes[1].set(xlabel="Visits per pair", ylabel="Number of pairs",
                title="b  Count distribution (36 pairs)")
    save_figure(fig, "01_visitation", figures_dir, audits)

    methods = ["Model-based", "Q-Learning"]
    results = [evaluations[name] for name in methods]
    fig = interval_figure(
        methods, results, [BLUE, ORANGE], ["o", "s"], "Greedy policy evaluation",
        "500 episodes per method | Estimates [95% intervals] | Bootstrap: return / B3; Wilson: B1",
    )
    save_figure(fig, "02_evaluation", figures_dir, audits)

    budgets = sorted(ablation)
    same_policy = all(ablation[n]["policy"] == ablation[budgets[0]]["policy"] for n in budgets)
    note = "Identical greedy policies at all budgets | " if same_policy else ""
    note += "Same 500 evaluation seeds | Estimates [95% intervals]"
    fig = interval_figure(
        [f"{budget:,} episodes" for budget in budgets], [ablation[n] for n in budgets],
        [BLUE] * len(budgets), ["o", "s", "D"][:len(budgets)],
        "Training-data ablation", note,
    )
    save_figure(fig, "03_data_ablation", figures_dir, audits)

    arrays = [np.array([[model.get_action_value(s, a) for a in actions] for s in states]),
              np.array([[q_agent.get_q_value(s, a) for a in actions] for s in states])]
    extent = max(1, max(float(np.abs(array).max()) for array in arrays))
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 5.0), layout="constrained")
    for ax, values, title in zip(axes, arrays, ["a  Planned action values", "b  Learned Q table"]):
        im = ax.imshow(values, cmap="RdBu_r", vmin=-extent, vmax=extent, aspect="auto")
        ax.set(xticks=range(4), xticklabels=actions, yticks=range(9), yticklabels=states,
               xlabel="Action", ylabel="State", title=title)
        for row in range(9):
            for col in range(4):
                ax.text(col, row, f"{values[row, col]:.2f}", ha="center", va="center",
                        color="white" if abs(values[row, col]) > extent * 0.6 else "black", fontsize=8)
    fig.colorbar(im, ax=axes, label="Discounted action value", shrink=0.85)
    save_figure(fig, "04_action_values", figures_dir, audits)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), layout="constrained")
    for mode, label, color, style in [("fixed", "Fixed epsilon", BLUE, "-"),
                                      ("decay", "Decaying epsilon", ORANGE, "--")]:
        x = np.arange(50, len(online[mode][0]["returns"]) + 1)
        for ax, key in zip(axes[:2], ["returns", "failures"]):
            curves = np.array([moving_average(run[key]) for run in online[mode]])
            mean, sd = curves.mean(axis=0), curves.std(axis=0, ddof=1)
            if key == "failures":
                mean, sd = mean * 100, sd * 100
            ax.plot(x, mean, label=label, color=color, linestyle=style, linewidth=1.4)
            lower, upper = mean - sd, mean + sd
            if key == "failures":
                lower, upper = np.maximum(0, lower), np.minimum(100, upper)
            ax.fill_between(x, lower, upper, color=color, alpha=0.15)
        eps = online[mode][0]["epsilon"]
        axes[2].plot(np.arange(1, len(eps) + 1), eps, color=color, linestyle=style, label=label)
    for ax, label, title in zip(axes, ["Training return (window=50)", "B1 termination (%)", "Epsilon"],
                                ["a  Online learning", "b  Exploration safety cost", "c  Exploration schedules"]):
        ax.set(xlabel="Online training episode", ylabel=label, title=title)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
    axes[1].set_ylim(0, 100)
    axes[2].set_ylim(0, 0.34)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    save_figure(fig, "05_online_exploration", figures_dir, audits)
    return audits


def evaluate(agent, n_episodes=500, seed_base=50000, env_factory=GlucoseEnv):
    """Greedy rollouts; post-action states define the pooled time fraction.

    Returns are undiscounted. Episode resampling preserves within-episode
    dependence when estimating uncertainty in the pooled time fraction.
    info, including true_glucose and meal information, is never inspected.
    """
    if not isinstance(n_episodes, int) or n_episodes < 1:
        raise ValueError("n_episodes must be a positive integer")
    # Evaluation is greedy and frozen. Extract once rather than recomputing
    # four action values at every step of every episode.
    policy = {state: agent.get_policy(state) for state in STATES}
    returns, lengths, targets, failures = [], [], [], []
    for episode in range(n_episodes):
        env = env_factory(seed=seed_base + episode)
        state = env.reset()
        total, steps, target_steps, failed = 0.0, 0, 0, False
        done = False
        while not done:
            action = policy[state]
            next_state, reward, done, _ = env.step(action)
            total += reward
            steps += 1
            target_steps += int(next_state == "B3")
            failed = failed or (done and next_state == "B1")
            state = next_state
        returns.append(total)
        lengths.append(steps)
        targets.append(target_steps)
        failures.append(int(failed))
    returns, lengths, targets, failures = map(np.asarray, (returns, lengths, targets, failures))
    rng = np.random.default_rng(991)
    indices = rng.integers(0, n_episodes, size=(1000, n_episodes))
    return_samples = returns[indices].mean(axis=1)
    time_samples = targets[indices].sum(axis=1) / lengths[indices].sum(axis=1)
    rate = float(failures.mean())
    # Wilson interval avoids a spurious zero-width interval for 0/500 failures.
    z = 1.959963984540054
    denom = 1 + z * z / n_episodes
    center = (rate + z * z / (2 * n_episodes)) / denom
    half = z * np.sqrt(rate * (1 - rate) / n_episodes + z * z / (4 * n_episodes**2)) / denom
    return {
        "n_episodes": n_episodes,
        "policy": policy,
        "mean_return": float(returns.mean()),
        "return_sd": float(returns.std(ddof=1)) if n_episodes > 1 else 0.0,
        "return_ci": np.quantile(return_samples, [0.025, 0.975]).tolist(),
        "target_fraction": float(targets.sum() / lengths.sum()),
        "target_ci": np.quantile(time_samples, [0.025, 0.975]).tolist(),
        "failure_rate": rate,
        "failure_ci": [float(max(0, center - half)), float(min(1, center + half))],
        "failures": int(failures.sum()),
        "mean_length": float(lengths.mean()),
        "returns": returns, "lengths": lengths,
    }


def train_online(mode, seed, n_episodes):
    if mode not in {"fixed", "decay"}:
        raise ValueError("online mode must be 'fixed' or 'decay'")
    if not isinstance(n_episodes, int) or n_episodes < 1:
        raise ValueError("n_episodes must be a positive integer")
    agent = QLearningAgent(STATES, ACTIONS, seed=seed)
    returns, failures, epsilon, lengths = [], [], [], []
    for episode in range(n_episodes):
        # Separate environment RNG and action RNG; no internal env RNG access.
        env = GlucoseEnv(seed=100000 + seed * 10000 + episode)
        state = env.reset()
        total, steps, done = 0.0, 0, False
        epsilon.append(agent.epsilon)
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total += reward
            steps += 1
        returns.append(total)
        failures.append(int(state == "B1"))
        lengths.append(steps)
        if mode == "decay":
            agent.decay_exploration()
    # Additional greedy evaluations separate exploration losses from policy quality.
    greedy_eval = evaluate(agent, seed_base=70000)
    return {"returns": np.asarray(returns), "failures": np.asarray(failures),
            "lengths": np.asarray(lengths), "epsilon": np.asarray(epsilon),
            "greedy_eval": greedy_eval}


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                       "| " + " | ".join(["---"] * len(headers)) + " |"] +
                      ["| " + " | ".join(str(value) for value in row) + " |" for row in rows])


def metric_row(label, result):
    return [label, f"{result['mean_return']:.3f}", f"{100*result['target_fraction']:.2f}%",
            f"{100*result['failure_rate']:.2f}% ({result['failures']}/{result['n_episodes']})",
            f"{result['mean_length']:.2f}"]


def write_report(output, episodes, digest, models, q_agent, evaluations, ablation, online, audits, secondary):
    model = models[2000]
    nonterminal = STATES[1:]
    disagreements = [s for s in nonterminal if model.get_policy(s) != q_agent.get_policy(s)]
    agreement = 1 - len(disagreements) / len(nonterminal)
    focus_model, focus_q = model, q_agent
    focus_differences = disagreements
    focus_context = "主实验（数据种子 2026）"
    if not disagreements:
        focus_model, focus_q = secondary["model"], secondary["q_agent"]
        focus_differences = [s for s in nonterminal if focus_model.get_policy(s) != focus_q.get_policy(s)]
        focus_context = "补充实验（数据种子 1）"
    focus = "B8" if "B8" in focus_differences else (focus_differences[0] if focus_differences else "B4")
    model_values = sorted([(a, focus_model.get_action_value(focus, a)) for a in ACTIONS],
                          key=lambda item: item[1], reverse=True)
    q_values = sorted([(a, focus_q.get_q_value(focus, a)) for a in ACTIONS],
                      key=lambda item: item[1], reverse=True)
    total_steps = sum(len(ep) for ep in episodes)
    lengths = np.array([len(ep) for ep in episodes])
    unseen = sum(count == 0 for count in model.counts.values())
    b1_resets = sum(bool(ep) and ep[0][0] == "B1" for ep in episodes)
    mb, ql = evaluations["Model-based"], evaluations["Q-Learning"]
    headers = ["方法 / 数据量", "平均回报", "B3 时间比例", "B1 终止率", "平均步数"]
    policy_table = table(["状态", "Part A 策略", "Part A V", "Part B 策略", "一致"], [
        [s, model.get_policy(s), f"{model.get_value(s):.5f}", q_agent.get_policy(s),
         "是" if model.get_policy(s) == q_agent.get_policy(s) else "否"] for s in STATES])
    count_table = table(["状态"] + ACTIONS, [[s] + [model.counts[(s, a)] for a in ACTIONS] for s in STATES])
    q_table = table(["状态"] + ACTIONS + ["贪心策略"], [
        [s] + [f"{q_agent.get_q_value(s, a):.5f}" for a in ACTIONS] + [q_agent.get_policy(s)] for s in STATES])
    ci_rows = []
    for label, result in evaluations.items():
        ci_rows.append([label, f"[{result['return_ci'][0]:.3f}, {result['return_ci'][1]:.3f}]",
                        f"[{100*result['target_ci'][0]:.2f}%, {100*result['target_ci'][1]:.2f}%]",
                        f"[{100*result['failure_ci'][0]:.2f}%, {100*result['failure_ci'][1]:.2f}%]"])
    online_summaries, seed_rows, final_rows = {}, [], []
    for mode, runs in online.items():
        last_returns = np.array([run["returns"][-50:].mean() for run in runs])
        last_failures = np.array([run["failures"][-50:].mean() for run in runs])
        greedy_returns = np.array([run["greedy_eval"]["mean_return"] for run in runs])
        online_summaries[mode] = {
            "last_return_mean": float(last_returns.mean()),
            "last_return_sd": float(last_returns.std(ddof=1)),
            "last_failure_mean": float(last_failures.mean()),
            "greedy_mean": float(greedy_returns.mean()),
        }
        for seed, run, last_return, last_failure in zip(ONLINE_SEEDS, runs, last_returns, last_failures):
            seed_rows.append([mode, seed, int(run["lengths"].sum()), f"{last_return:.3f}",
                              f"{last_failure*100:.1f}%", f"{run['epsilon'][-1]:.5f}"])
            result = run["greedy_eval"]
            final_rows.append([mode, seed, f"{result['mean_return']:.3f}",
                               f"{result['target_fraction']*100:.2f}%",
                               f"{result['failure_rate']*100:.2f}%"])
    fixed, decay = online_summaries["fixed"], online_summaries["decay"]
    n_online = len(online["fixed"][0]["returns"])
    shared_policy = all(model.get_policy(s) == q_agent.get_policy(s) for s in STATES)
    performance_sentence = (
        "两种方法在初始 B1 也选择相同动作。给定相同的评估种子，500 条轨迹逐步重合，三项指标因此完全一致。"
        if shared_policy else
        f"在相同的评估种子下，Part A 和 Part B 的平均回报分别为 {mb['mean_return']:.3f} 和 {ql['mean_return']:.3f}。"
    )
    focus_sentence = (
        f"在{focus_context}的 {focus}，Part A 选择 {focus_model.get_policy(focus)}，Part B 选择 {focus_q.get_policy(focus)}。"
        if focus_differences else "主实验及补充实验两个方法在 B2–B9 上全部一致，不能虚构不一致状态。"
    )
    main_metrics = table(headers, [metric_row(label, result) for label, result in evaluations.items()])
    main_intervals = table(["方法", "平均回报 95% 区间", "B3 时间比例 95% 区间", "B1 终止率 95% 区间"], ci_rows)
    budget_metrics = table(headers, [metric_row(str(budget), ablation[budget]) for budget in ablation])
    budget_diagnostics = table(["轨迹数", "未访问对", "VI 扫描轮数", "Bellman 残差"], [
        [budget, sum(v == 0 for v in models[budget].counts.values()), models[budget].iterations,
         f"{models[budget].bellman_residual:.8g}"] for budget in models
    ])
    secondary_policy = table(["状态", "补充 Part A", "补充 Part B", "一致"], [
        [s, secondary["model"].get_policy(s), secondary["q_agent"].get_policy(s),
         "是" if secondary["model"].get_policy(s) == secondary["q_agent"].get_policy(s) else "否"]
        for s in nonterminal
    ])
    secondary_metrics = table(headers, [
        metric_row(label, result) for label, result in secondary["evaluations"].items()
    ])
    focus_table = table(
        [f"{focus} 的动作", "估计即时奖励", "规划未来项", "Part A 动作价值", "Part B Q 值", "访问次数"],
        [[a, f"{focus_model.get_reward(focus, a):.5f}",
          f"{focus_model.get_action_value(focus, a)-focus_model.get_reward(focus, a):.5f}",
          f"{focus_model.get_action_value(focus, a):.5f}", f"{focus_q.get_q_value(focus, a):.5f}",
          focus_model.counts[(focus, a)]] for a in ACTIONS],
    )
    online_training = table(
        ["模式", "种子", "训练转移数", "最后 50 回合平均回报", "最后 50 回合 B1 率", "末回合 ε"],
        seed_rows,
    )
    online_greedy = table(
        ["训练模式", "训练种子", "最终贪心平均回报", "B3 时间比例", "B1 终止率"], final_rows
    )
    secondary_mb, secondary_ql = secondary["evaluations"].values()
    best, runner_up = (action for action, _ in model_values[:2])
    reward_gap = focus_model.get_reward(focus, best) - focus_model.get_reward(focus, runner_up)
    planning_gap = model_values[0][1] - model_values[1][1]
    report = f"""# 模拟血糖控制中两种强化学习方法的策略比较

## 摘要

给两种学习方法同一批经验，它们会选出相同的动作吗？我们在课程血糖模拟器中比较了基于经验模型的价值迭代与表格 Q-Learning。两种方法共享 2000 条离线轨迹，在主训练集的 {len(nonterminal)} 个非终止状态中有 {len(nonterminal)-len(disagreements)} 个状态的动作选择一致。补充对照使用另一批等量轨迹，在 B6 上观察到动作分歧。两组结果把策略一致的结论限定在具体训练集与学习设置下。

## 引言

在课程模拟器里，一个动作的后果可能到几步之后才显现。策略既要让血糖多停留在目标区间 B3，也要减少进入严重低血糖区间 B1 的回合。课程提供了两条从交互经验学习的路线[1]。Part A 先根据样本估计转移与奖励，再用价值迭代规划。Part B 用 Q-Learning 按数据顺序直接更新动作价值。

我们固定训练数据与评估种子，逐状态比较两种方法的贪心动作，再检查回报、B3 时间比例与 B1 终止率。用同一训练集的不同长度前缀，可以观察 Part A 的策略是否随样本量改变。另设在线实验，用固定与衰减的探索率比较训练时的回报，并在训练后单独评估冻结的贪心策略。

## 结果

### 主训练集上的两种策略一致

主训练集包含 {total_steps} 条转移，覆盖了 {len(model.counts)-unseen} 个状态与动作组合。B1 的四个动作各出现 {min(model.counts[("B1", a)] for a in ACTIONS)} 至 {max(model.counts[("B1", a)] for a in ACTIONS)} 次，B3 的 `i2` 则出现 {model.counts[("B3", "i2")]} 次。同一份数据里，不同状态可以相差数十倍的访问量（图 1，附表 1）。

![状态与动作的访问频次](figures/01_visitation.png)

**图 1. 离线训练数据的覆盖情况。** 左图按状态列出四个动作的访问次数。右图汇总全部 36 个组合的访问频次。

两种策略在 B2 至 B9 的一致率为 {agreement*100:.1f}%（附表 2）。{performance_sentence} 主实验中，Part A 的平均回报为 {mb['mean_return']:.3f}，B3 时间比例为 {mb['target_fraction']*100:.2f}%，500 个评估回合中有 {mb['failures']} 个因进入 B1 而终止（{mb['failure_rate']*100:.2f}%）。Part B 的对应结果和两种方法的 95% 区间列在图 2 与附表 4 至 5。

![两种贪心策略的评估结果](figures/02_evaluation.png)

**图 2. 两种贪心策略在同一组评估种子上的表现。** 每种方法评估 500 个回合。点与横线分别为估计值和 95% 区间。平均回报和 B3 使用各自标出的细节尺度，B1 的横轴从 0% 起。

### 增加样本量未改变 Part A 的贪心动作

前 500 条轨迹已经覆盖全部 36 个组合。用前 500、1000 和 2000 条轨迹分别拟合模型后，三个预算下的首选动作相同。由于评估种子也相同，三组指标完全重合（图 3，附表 6 至 7）。随着样本增加，经验模型继续更新。在这批数据上，更新后的估计仍将同一动作排在首位。

![不同数据预算下的策略表现](figures/03_data_ablation.png)

**图 3. Part A 的数据量消融。** 每行对应同一批训练数据的一个前缀。三个策略各用同一组 500 个种子评估，横线表示 95% 区间。

### 补充训练集上的动作分歧

主训练集上的贪心动作一致，动作价值本身却有差异（图 4，附表 2 至 3）。例如在 B3，两种方法都选择 `w`。Part A 对该动作的估计为 {model.get_action_value("B3", "w"):.5f}，Q-Learning 的估计为 {q_agent.get_q_value("B3", "w"):.5f}。贪心策略取决于同一状态内动作的排序，数值差异可以在排序中消失。

![规划与直接学习得到的动作价值](figures/04_action_values.png)

**图 4. 主训练集上的动作价值。** 两幅图使用同一色标。左图来自经验模型上的规划，右图来自一次顺序遍历得到的 Q 表。

在观察到主训练集的策略一致之后，我们用数据种子 1 另采集了一批等量轨迹作补充对照。{focus_sentence} 在该状态，Part A 的首选动作 `{best}` 比次选动作 `{runner_up}` 的估计即时奖励高 {reward_gap:.5f}，折扣后的未来价值还多 {planning_gap-reward_gap:.5f}，两项合计相差 {planning_gap:.5f}。Q 表的前两名相差 {q_values[0][1]-q_values[1][1]:.5f}，排序恰好反过来（附表 8 至 10）。

在补充对照中，Part A 和 Part B 分别有 {secondary_mb['failures']} 和 {secondary_ql['failures']} 个评估回合因进入 B1 而终止，平均回报分别为 {secondary_mb['mean_return']:.3f} 和 {secondary_ql['mean_return']:.3f}。这给出了一个训练集改变后策略分歧伴随评估差异的实例。两条路线对样本的汇总方式不同，此处的数据不足以区分经验模型估计误差与 Q 表的顺序更新各自贡献了多少。

### 训练中的探索代价与最终策略表现

独立的在线实验比较固定与衰减探索率。最后 50 个训练回合，固定组的平均回报为 {fixed['last_return_mean']:.3f}，衰减组为 {decay['last_return_mean']:.3f}，种子间标准差分别为 {fixed['last_return_sd']:.3f} 和 {decay['last_return_sd']:.3f}。对应的 B1 终止率为 {fixed['last_failure_mean']*100:.1f}% 和 {decay['last_failure_mean']*100:.1f}%。这些回合包含探索动作。随机动作一旦使轨迹进入 B1，也会减少继续获得奖励的机会（图 5，附表 11）。

![固定与衰减探索率的在线学习曲线](figures/05_online_exploration.png)

**图 5. 在线 Q-Learning 的训练回报、B1 终止率及探索率。** 每条曲线为 5 个种子各自作 50 回合向后滑动平均后的均值。回报和终止率的阴影表示种子间均值上下各一个样本标准差。终止率阴影限制在 0% 至 100%，探索率由预设日程给定。

只执行最终贪心动作时，两组五个种子的平均回报分别为 {fixed['greedy_mean']:.3f} 和 {decay['greedy_mean']:.3f}（附表 12）。组间回报差从训练末期的 {abs(decay['last_return_mean']-fixed['last_return_mean']):.3f} 变为贪心评估的 {abs(decay['greedy_mean']-fixed['greedy_mean']):.3f}。这里用训练回报与终止率描述课程第 9 章所说的探索代价。计算严格的 regret 还需要指定参照策略及其累计回报。两组训练回合数相等，实际交互步数见附表 11。

## 讨论

策略一致只要求两种方法选中同一个首选动作。Part A 对每个状态与动作的组合先汇总样本，再在经验模型上反复规划。只要覆盖足以稳定动作排序，这种做法就能多次利用同一批样本。覆盖较薄的状态也会把转移估计误差带入后续规划。Q-Learning 直接用转移更新动作价值，省去估计完整转移分布的成本。在本作业的单遍设置中，固定学习率让较晚出现的样本有更大权重，可能在两个动作价值接近时改变排序。

**充分访问。** 访问计数说明每个组合获得了多少更新机会。主训练集虽覆盖全部组合，但有限样本无法达到经典收敛结果要求的反复充分访问。在线探索率的下限使已到达状态的各个动作都有机会被选中，状态能否反复到达还取决于轨迹。

**学习率。** 表格 Q-Learning 的经典条件要求各组合的学习率之和发散，平方和收敛。这里用固定的 α = 0.5，平方和条件在无限更新下不成立。实验结果描述的是一次有限训练后冻结下来的策略。

**折扣与奖励。** γ = 0.9，单步奖励范围为 [-10.5, 1]。经验模型中每个状态与动作的非终止转移概率之和至多为 1，故 Bellman 算子的压缩系数至多为 γ。对 Q-Learning 的收敛推断还依赖平稳的马尔可夫状态表示。九个血糖区间省去了区间内位置与进餐历史，也未编码剩余步数，因此这里把它们作为模拟器的近似状态。

实现中最需要分清的是 B1 的两种出现方式。回合在 B1 重置后，智能体仍要选择一个动作。执行动作进入 B1 后，更新应保留这一步的奖励，并将后续价值置零。这一细节同时影响价值迭代、Q 表更新和终止率的计数。

如果继续比较两条路线，可以用多批独立采集的训练集重复配对评估，检验动作分歧出现在哪些状态，并把训练集之间的差异与同一策略的评估波动分开。在线实验则可按相同交互步数比较固定与衰减探索率，以区分探索安排与回合长度带来的影响。

## 方法

### 模拟环境与训练数据

模拟器每步对应 15 分钟，提供 B1 至 B9 和动作 `w, g, i1, i2`[1,2]。两个智能体从交互记录 `(state, action, reward, next_state, done)` 学习。折扣因子为 γ = 0.9，动作价值相同时按上述动作顺序选择。回合以 `done=True` 结束，单个回合最多 200 步。

主训练集由课程函数 `collect_random_episodes(n_episodes=2000, seed=2026)` 按均匀随机策略生成。轨迹平均长度为 {lengths.mean():.2f} 步，中位数为 {np.median(lengths):.1f} 步，范围为 {lengths.min()} 至 {lengths.max()} 步。其中 {b1_resets} 条从 B1 重置，{int((lengths==200).sum())} 条达到步数上限。数据消融依次使用原序列的前 500、1000 和 2000 条。补充对照调用 `collect_random_episodes(2000, seed=1)`，共得到 {secondary['steps']} 条转移，采集种子与主训练集分开。

### Part A 的经验模型与价值迭代

对每个状态与动作组合 `(s,a)`，从样本频次估计下一状态分布，并对实际收到的奖励取均值。奖励已经计入动作成本。未访问的组合使用均匀转移和零奖励，使缺样本时的概率分布仍然归一化，并避免在默认值中偏向任一下一状态。

```text
P_hat(s' | s,a) = N(s,a,s') / N(s,a)
R_hat(s,a) = sum(reward at s,a) / N(s,a)
C_hat(s' | s,a) = N(s,a,s', done=False) / N(s,a)
```

规划用 `C_hat` 计算未来价值。它只把未终止的转移计入未来项，分母仍为该组合的总访问次数。`get_transition()` 返回包含终止转移的完整 `P_hat`。未访问组合在规划时将转入 B1 的未来项设为零，其他下一状态沿用均匀分布的概率。表中的 `V(B1)` 表示初始观测为 B1 且仍需决策时的价值。

```text
Q_hat(s,a) = R_hat(s,a) + gamma * sum_s' C_hat(s' | s,a) * V_old(s')
V_new(s) = max_a Q_hat(s,a)
pi(s) = first argmax_a Q_hat(s,a)
```

每轮都使用上一轮的价值表，全部状态更新完后再替换。最大变化小于 1e-4 或达到 1000 轮时停止，最后用收敛检查后的价值表提取策略。主模型执行了 {model.iterations} 轮，最后一轮最大变化为 {model.last_delta:.8g}，Bellman 残差为 {model.bellman_residual:.8g}。

### Part B 的离线更新与在线探索

离线 Q 表从零开始，按训练集的原始顺序为每条转移更新一次，学习率为 α = 0.5。主实验更新 {q_agent.update_count} 次。离线 `learn()` 使用给定动作，探索率只用于另设的在线实验。

```text
target = reward                                    if done
target = reward + gamma * max_a' Q(next_state, a')  otherwise
Q(s,a) = (1 - alpha) * Q(s,a) + alpha * target
```

在线实验为每个条件从零初始化 Q 表，在 11、22、33、44 和 55 五个种子下各训练 {n_online} 个回合。固定组取 ε = 0.3，衰减组在第 `e` 个回合取 `max(0.05, 0.3 × 0.995^e)`，其中 `e` 从零开始。探索时从四个动作中均匀抽取，利用时选择当前贪心动作。第 `e` 个回合的环境种子为 `100000 + 10000*seed + e`，探索动作使用独立随机数发生器。

### 贪心评估与区间估计

离线比较、数据量消融和补充对照共用评估种子 50000 至 50499。在线训练结束后，用种子 70000 至 70499 评估冻结的贪心策略。评估前提取各状态的固定动作表。回报先在各回合内累加实际奖励，再在 500 个回合间取均值。B3 时间比例按动作后的状态统计，分母为总执行步数。B1 终止率用进入 B1 结束的回合数除以评估回合数，单独达到步数上限的回合归入正常截断。

平均回报与 B3 时间比例的 95% 区间基于完整回合的 1000 次自助重采样，重采样种子为 991。每次重采样后重新以总步数为分母计算 B3 比例。B1 终止率使用 Wilson 95% 区间。区间反映固定策略下评估轨迹的波动，训练集之间的波动留待独立训练重复估计。

### 代码与复现

`model_based.py` 和 `q_learning.py` 分别实现两种智能体，`main.py` 运行实验并生成报告与图表。智能体仅依赖 Python 标准库。实验环境为 Python {platform.python_version()}、NumPy {np.__version__} 和 Matplotlib {matplotlib.__version__}。

将课程原版 `glucose_env.py` 放在与 `assignment3/` 同级的仓库根目录，运行以下命令。

```bash
python -m pip install -r assignment3/requirements.txt
python assignment3/main.py
```

默认命令生成本报告、简答和 {len(audits)} 张图。主训练数据可用相同种子重建。`sha256(repr(episodes).encode('utf-8'))` 的校验值为 `{digest}`。OpenAI Codex 辅助了实现与报告编辑，图表和数值取自本地运行。

## 附表

**附表 1. 主训练集的访问次数。**

{count_table}

**附表 2. 主训练集的贪心动作与 Part A 状态价值。** 一致率以 B2 至 B9 为分母。

{policy_table}

**附表 3. 主训练集的离线 Q 表。**

{q_table}

**附表 4. 主实验的贪心评估。** 两种方法各评估 500 条轨迹。

{main_metrics}

**附表 5. 主实验指标的 95% 区间。**

{main_intervals}

**附表 6. Part A 在各训练数据预算下的贪心评估。**

{budget_metrics}

**附表 7. Part A 的样本覆盖与价值迭代诊断。**

{budget_diagnostics}

**附表 8. 补充训练集上各非终止状态的动作选择。**

{secondary_policy}

**附表 9. 补充训练集上的贪心评估。**

{secondary_metrics}

**附表 10. {focus_context}中 {focus} 的动作价值。** 规划未来项已经乘以 γ。

{focus_table}

**附表 11. 在线训练的逐种子结果。**

{online_training}

**附表 12. 在线训练结束后的逐种子贪心评估。**

{online_greedy}

## 资料来源

1. 课程讲义《血糖调控智能体》（Assignment 3），第 2 至 7 页。算法与收敛条件对应课程第 8、9 章。
2. 课程发放的 `glucose_env.py` 与 `sanity_check.py`。数据采集、交互和接口验证均使用课程提供的实现。
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    answer1 = (
        "两条路线都会受稀疏访问影响，但在本作业固定学习率、单遍更新的设定下，直接学 Q 对更新次数和样本顺序尤其敏感。"
        "某个动作只有少量样本时，Q 值既可能没有充分传播，也可能被最后一次随机惩罚大幅改变。"
        "Part A 能在汇总经验后反复规划，但稀疏转移与奖励的估计误差也会被 Bellman 更新传播，因此不能认为它对稀疏数据免疫。"
        f"本次非终止状态策略一致率为 {agreement*100:.1f}%，这些有限样本结果不足以证明一种路线在所有任务中都更敏感。"
    )
    answer2 = (
        focus_sentence +
        f"该状态下 Part A 前两名动作价值相差 {model_values[0][1]-model_values[1][1]:.5f}，Part B 前两名相差 {q_values[0][1]-q_values[1][1]:.5f}。"
        "一个可能原因是 Part A 对全部样本估计的模型反复规划，而 Part B 用 α=0.5 按顺序只更新一遍，价值传播路径和对近期样本的权重不同。"
        "采样不足与模型估计误差也可能贡献差异，当前对比不能唯一识别原因。"
    )
    (output / "analysis.md").write_text(
        "# 简答\n\n## 1. 哪条路线对稀疏访问更敏感，为什么？\n\n" + answer1 +
        "\n\n## 2. 一个策略不一致的状态及可能原因\n\n" + answer2 + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online-episodes", type=int, default=2000,
                        help="episodes per seed per online condition; default reproduces the report")
    parser.add_argument("--output-dir", type=Path, default=HERE,
                        help="where to write figures, report.md and analysis.md")
    args = parser.parse_args()
    if args.online_episodes < 50:
        parser.error("--online-episodes must be at least 50 (the required smoothing window)")
    output = args.output_dir.resolve()
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    print("[1/5] Collecting shared offline dataset: 2000 episodes, seed=2026", flush=True)
    episodes = collect_random_episodes(n_episodes=2000, seed=2026)
    digest = hashlib.sha256(repr(episodes).encode("utf-8")).hexdigest()
    models, ablation = {}, {}
    print("[2/5] Model learning, synchronous value iteration, and 500-episode evaluations", flush=True)
    for budget in (500, 1000, 2000):
        model = ModelBasedAgent(STATES, ACTIONS)
        model.learn_model(episodes[:budget])
        model.run_value_iteration()
        models[budget] = model
        ablation[budget] = evaluate(model)
    model = models[2000]
    print("[3/5] One-pass offline Q-Learning and 500-episode greedy evaluation", flush=True)
    q_agent = QLearningAgent(STATES, ACTIONS, seed=2026)
    q_agent.learn(episodes)
    evaluations = {"Model-based": ablation[2000], "Q-Learning": evaluate(q_agent)}
    secondary_data = collect_random_episodes(n_episodes=2000, seed=1)
    secondary_model = ModelBasedAgent(STATES, ACTIONS)
    secondary_model.learn_model(secondary_data)
    secondary_model.run_value_iteration()
    secondary_q = QLearningAgent(STATES, ACTIONS, seed=1)
    secondary_q.learn(secondary_data)
    secondary = {"model": secondary_model, "q_agent": secondary_q,
                 "steps": sum(map(len, secondary_data)),
                 "evaluations": {"Part A (seed 1)": evaluate(secondary_model),
                                 "Part B (seed 1)": evaluate(secondary_q)}}
    print("[4/5] Online exploration comparison: 5 seeds x 2 schedules", flush=True)
    online = {}
    for mode in ("fixed", "decay"):
        online[mode] = []
        for seed in ONLINE_SEEDS:
            result = train_online(mode, seed, args.online_episodes)
            online[mode].append(result)
            print(f"      {mode:5s} seed={seed:2d} last50_return={result['returns'][-50:].mean():.3f}", flush=True)
    print("[5/5] Rendering figures and generating the evidence-based report", flush=True)
    audits = make_figures(model, q_agent, evaluations, ablation, online, figures)
    write_report(output, episodes, digest, models, q_agent, evaluations, ablation, online, audits, secondary)
    for label, result in evaluations.items():
        print(f"{label}: return={result['mean_return']:.3f}; B3={100*result['target_fraction']:.2f}%; "
              f"B1={100*result['failure_rate']:.2f}%", flush=True)
    print(f"DONE: {output}", flush=True)


if __name__ == "__main__":
    main()
