"""
Visualization module for training curves, decision distributions,
and call graph structure (bonus NetworkX visualization).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (works on servers/laptops)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# -----------------------------------------------------------------------
# Training reward curve
# -----------------------------------------------------------------------

def plot_training_curve(
    episode_rewards: list[float],
    window: int = 50,
    save_path: str = "plots/training_curve.png",
):
    """
    Plot the per-episode reward curve with a rolling moving average.

    Args:
        episode_rewards: List of total rewards per episode.
        window:          Smoothing window size.
        save_path:       Where to save the figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    rewards = np.array(episode_rewards)
    episodes = np.arange(1, len(rewards) + 1)

    # Compute rolling average
    if len(rewards) >= window:
        rolling_avg = np.convolve(rewards, np.ones(window) / window, mode="valid")
        roll_x = np.arange(window, len(rewards) + 1)
    else:
        rolling_avg = None
        roll_x = None

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1a1d27")

    ax.plot(episodes, rewards, color="#6c8ebf", alpha=0.35, linewidth=0.8, label="Episode Reward")
    if rolling_avg is not None:
        ax.plot(roll_x, rolling_avg, color="#00d4aa", linewidth=2.5,
                label=f"Moving Avg ({window} eps)")

    ax.set_xlabel("Episode", color="white", fontsize=12)
    ax.set_ylabel("Total Reward", color="white", fontsize=12)
    ax.set_title("🤖 RL Compiler Training — Reward Curve", color="white", fontsize=14, pad=12)
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#444")
    ax.legend(facecolor="#1a1d27", labelcolor="white", fontsize=10)
    ax.grid(True, color="#333", linestyle="--", linewidth=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"[Viz] Training curve saved → {save_path}")


# -----------------------------------------------------------------------
# Decision distribution bar chart
# -----------------------------------------------------------------------

def plot_decision_distribution(
    rl_metrics: dict,
    heur_metrics: dict,
    save_path: str = "plots/decision_distribution.png",
):
    """
    Side-by-side bar charts comparing RL vs Heuristic inline decisions.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    labels   = ["Inline", "No-Inline"]
    rl_vals  = [rl_metrics["inline_count"],   rl_metrics["no_inline_count"]]
    h_vals   = [heur_metrics["inline_count"], heur_metrics["no_inline_count"]]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1a1d27")

    bars1 = ax.bar(x - width/2, rl_vals,  width, label="RL (PPO)",   color="#00d4aa", alpha=0.88)
    bars2 = ax.bar(x + width/2, h_vals,   width, label="Heuristic",  color="#6c8ebf", alpha=0.88)

    # Annotate bars
    for bar in bars1 + bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{int(bar.get_height())}", ha="center", va="bottom",
                color="white", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="white", fontsize=12)
    ax.set_ylabel("Decision Count", color="white", fontsize=12)
    ax.set_title("⚡ Inlining Decision Distribution: RL vs Heuristic", color="white", fontsize=13, pad=12)
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#444")
    ax.legend(facecolor="#1a1d27", labelcolor="white", fontsize=10)
    ax.grid(True, axis="y", color="#333", linestyle="--", linewidth=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"[Viz] Decision distribution saved → {save_path}")


# -----------------------------------------------------------------------
# Reward comparison bar chart
# -----------------------------------------------------------------------

def plot_reward_comparison(
    rl_metrics: dict,
    heur_metrics: dict,
    save_path: str = "plots/reward_comparison.png",
):
    """Grouped bar chart comparing mean rewards."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    policies = ["RL (PPO)", "Heuristic"]
    rewards  = [rl_metrics["mean_reward"], heur_metrics["mean_reward"]]
    stds     = [rl_metrics["std_reward"],  heur_metrics["std_reward"]]
    colors   = ["#00d4aa", "#6c8ebf"]

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1a1d27")

    bars = ax.bar(policies, rewards, color=colors, width=0.45, yerr=stds,
                  capsize=5, error_kw={"ecolor": "white", "linewidth": 1.5}, alpha=0.9)

    for bar, val in zip(bars, rewards):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + (0.5 if val >= 0 else -1.5),
                f"{val:.2f}", ha="center", va="bottom", color="white", fontsize=11)

    ax.set_ylabel("Mean Episode Reward", color="white", fontsize=12)
    ax.set_title("🏆 Mean Reward Comparison", color="white", fontsize=14, pad=12)
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#444")
    ax.grid(True, axis="y", color="#333", linestyle="--", linewidth=0.5)
    ax.axhline(0, color="#888", linewidth=0.8, linestyle="--")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"[Viz] Reward comparison saved → {save_path}")


# -----------------------------------------------------------------------
# BONUS: Call graph visualization with NetworkX
# -----------------------------------------------------------------------

def plot_call_graph(
    program: list[dict],
    inline_decisions: list[int] | None = None,
    save_path: str = "plots/call_graph.png",
):
    """
    Visualize a program's call graph using NetworkX.

    Nodes are colored by inlining decision (green=inlined, red=not-inlined).
    Node size reflects function_size.

    Args:
        program:          List of function feature dicts.
        inline_decisions: Optional list of actions (0 or 1) per function.
        save_path:        Where to save the plot.
    """
    try:
        import networkx as nx
    except ImportError:
        print("[Viz] NetworkX not installed — skipping call graph. Run: pip install networkx")
        return

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    G = nx.DiGraph()
    n = len(program)

    # Build nodes
    for i, func in enumerate(program):
        G.add_node(i, label=f"f{i}", size=func["function_size"])

    # Build edges based on call_graph_depth (simulate call chain)
    for i in range(1, n):
        depth_i = program[i]["call_graph_depth"]
        # Connect to a parent approximated by depth
        parent = max(0, i - max(1, int(depth_i)))
        G.add_edge(parent, i)

    # Layout
    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
    except Exception:
        pos = nx.spring_layout(G, seed=42)

    # Node colors
    if inline_decisions is not None:
        node_colors = ["#00d4aa" if inline_decisions[i] == 1 else "#e05252" for i in range(n)]
    else:
        node_colors = ["#6c8ebf"] * n

    node_sizes = [max(200, int(program[i]["function_size"]) * 3) for i in range(n)]
    labels     = {i: f"f{i}" for i in range(n)}

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, ax=ax, alpha=0.9)
    nx.draw_networkx_edges(G, pos, edge_color="#555", arrows=True, arrowsize=15,
                           ax=ax, alpha=0.7)
    nx.draw_networkx_labels(G, pos, labels=labels, font_color="white", font_size=8, ax=ax)

    from matplotlib.patches import Patch
    legend = [
        Patch(facecolor="#00d4aa", label="Inlined"),
        Patch(facecolor="#e05252", label="Not Inlined"),
    ] if inline_decisions else []
    if legend:
        ax.legend(handles=legend, facecolor="#1a1d27", labelcolor="white", fontsize=10)

    ax.set_title(f"📊 Call Graph — {n} Functions", color="white", fontsize=13, pad=10)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"[Viz] Call graph saved → {save_path}")
