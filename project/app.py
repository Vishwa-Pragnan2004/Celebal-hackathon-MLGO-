"""
Streamlit Interactive Dashboard for RL-Based Compiler Optimization (MLGO Inspired)

Features:
  - Train a new PPO agent with custom hyperparameters
  - Visualize training reward curve in real-time
  - Compare RL vs Heuristic on any sized evaluation set
  - Explore call graph of sample programs
  - Download trained model checkpoint

Run:
    streamlit run app.py
"""

import os
import sys
import json
import tempfile
import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure project root on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.program_generator import generate_dataset
from env.compiler_env import CompilerEnv
from models.ppo_agent import PPOAgent
from training.trainer import Trainer
from evaluation.baseline import HeuristicBaseline, Evaluator
from evaluation.visualizer import (
    plot_training_curve,
    plot_decision_distribution,
    plot_reward_comparison,
    plot_call_graph,
)

# -----------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------

st.set_page_config(
    page_title="RL Compiler Optimizer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------
# Global CSS
# -----------------------------------------------------------------------

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
  
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  
  .hero-title {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #00d4aa, #6c8ebf);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
  }
  .hero-sub {
    font-size: 1.05rem;
    color: #888;
    margin-bottom: 1.5rem;
  }
  .metric-card {
    background: linear-gradient(135deg, #1a1d2e, #151722);
    border: 1px solid #2a2d3e;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
  }
  .metric-val   { font-size: 2rem; font-weight: 700; color: #00d4aa; }
  .metric-label { font-size: 0.8rem; color: #888; margin-top: 4px; }
  .section-header {
    font-size: 1.15rem;
    font-weight: 600;
    color: #00d4aa;
    border-bottom: 1px solid #2a2d3e;
    padding-bottom: 6px;
    margin-bottom: 16px;
  }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------
# Hero Section
# -----------------------------------------------------------------------

st.markdown('<div class="hero-title">⚡ RL Smart Compiler Optimizer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Reinforcement Learning replaces compiler inlining heuristics — inspired by Google MLGO</div>',
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------

with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    st.markdown("**Dataset**")
    train_programs = st.slider("Training Programs",  50, 500, 200, 50)
    eval_programs  = st.slider("Evaluation Programs", 20, 200, 80, 20)

    st.markdown("**PPO Hyperparameters**")
    n_episodes   = st.slider("Training Episodes", 200, 5000, 1500, 100)
    lr           = st.select_slider("Learning Rate", [1e-4, 3e-4, 1e-3], value=3e-4)

    st.markdown("**Heuristic Baseline**")
    threshold = st.slider("Inline if size <", 10, 200, 50, 5)

    st.divider()
    run_btn = st.button("🚀 Train & Evaluate", use_container_width=True, type="primary")
    st.caption("Training may take 30–120s depending on episode count.")

# -----------------------------------------------------------------------
# Session state defaults
# -----------------------------------------------------------------------

if "trained"       not in st.session_state: st.session_state.trained = False
if "ep_rewards"    not in st.session_state: st.session_state.ep_rewards = []
if "rl_metrics"    not in st.session_state: st.session_state.rl_metrics = {}
if "heur_metrics"  not in st.session_state: st.session_state.heur_metrics = {}
if "eval_dataset"  not in st.session_state: st.session_state.eval_dataset = []
if "agent"         not in st.session_state: st.session_state.agent = None

# -----------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------

if run_btn:
    with st.spinner("📦 Generating synthetic programs..."):
        train_ds = generate_dataset(num_programs=train_programs, seed=42)
        eval_ds  = generate_dataset(num_programs=eval_programs, seed=9999)
        st.session_state.eval_dataset = eval_ds

    progress_bar = st.progress(0, text="🔥 Training PPO agent...")
    rewards_placeholder = st.empty()

    # Custom training loop with progress updates
    trainer = Trainer(
        dataset=train_ds,
        n_episodes=n_episodes,
        update_every=256,
        n_epochs=4,
        log_interval=9999,  # Suppress internal prints
        lr=lr,
    )

    # Monkey-patch to collect live rewards
    all_rewards: list[float] = []
    from training.trainer import RolloutBuffer, compute_gae
    import time

    buffer = RolloutBuffer()

    for ep in range(n_episodes):
        prog_idx = ep % len(train_ds)
        program  = train_ds[prog_idx]
        env      = CompilerEnv(program_functions=program)
        obs, _   = env.reset()
        ep_reward = 0.0
        done = False

        while not done:
            action, log_prob, value = trainer.agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            buffer.add(obs, action, reward, value, log_prob, done)
            ep_reward += reward
            obs = next_obs

            if len(buffer) >= 256:
                adv, ret = compute_gae(buffer.rewards, buffer.values, buffer.dones)
                trainer.agent.update(
                    np.array(buffer.obs), np.array(buffer.actions),
                    np.array(buffer.log_probs), ret, adv,
                )
                buffer.clear()

        all_rewards.append(ep_reward)

        if (ep + 1) % max(1, n_episodes // 20) == 0:
            pct = (ep + 1) / n_episodes
            progress_bar.progress(pct, text=f"🔥 Episode {ep+1}/{n_episodes} — Avg Reward: {np.mean(all_rewards[-50:]):.2f}")

    progress_bar.progress(1.0, text="✅ Training complete!")
    st.session_state.ep_rewards  = all_rewards
    st.session_state.agent       = trainer.agent
    st.session_state.trained     = True

    # Evaluate
    with st.spinner("📊 Evaluating both policies..."):
        heuristic = HeuristicBaseline(size_threshold=threshold)
        evaluator = Evaluator(
            agent=trainer.agent,
            heuristic=heuristic,
            dataset=eval_ds,
        )
        rl_m, h_m = evaluator.run()
        st.session_state.rl_metrics   = rl_m
        st.session_state.heur_metrics = h_m


# -----------------------------------------------------------------------
# Results (shown if training done)
# -----------------------------------------------------------------------

if st.session_state.trained:
    rl   = st.session_state.rl_metrics
    heur = st.session_state.heur_metrics

    st.divider()
    st.markdown('<div class="section-header">📈 Key Metrics</div>', unsafe_allow_html=True)

    pct_improvement = 0.0
    if abs(heur["mean_reward"]) > 1e-6:
        pct_improvement = (rl["mean_reward"] - heur["mean_reward"]) / abs(heur["mean_reward"]) * 100

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{rl["mean_reward"]:.2f}</div><div class="metric-label">RL Mean Reward</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{heur["mean_reward"]:.2f}</div><div class="metric-label">Heuristic Mean Reward</div></div>', unsafe_allow_html=True)
    with c3:
        color = "#00d4aa" if pct_improvement >= 0 else "#e05252"
        st.markdown(f'<div class="metric-card"><div class="metric-val" style="color:{color}">{pct_improvement:+.1f}%</div><div class="metric-label">RL vs Heuristic Reward Δ</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{rl["inline_rate"]*100:.0f}%</div><div class="metric-label">RL Inline Rate</div></div>', unsafe_allow_html=True)

    st.divider()

    # --- Tabs ---
    tab1, tab2, tab3, tab4 = st.tabs(["📉 Training Curve", "⚡ Decisions", "🏆 Reward Comparison", "🌐 Call Graph"])

    with tab1:
        st.markdown('<div class="section-header">Training Reward Curve</div>', unsafe_allow_html=True)
        # Render training curve inline
        rewards = np.array(st.session_state.ep_rewards)
        episodes = np.arange(1, len(rewards) + 1)
        window = 50
        rolling_avg = np.convolve(rewards, np.ones(window)/window, mode="valid") if len(rewards) >= window else None
        roll_x = np.arange(window, len(rewards)+1) if rolling_avg is not None else None

        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor("#0f1117")
        ax.set_facecolor("#1a1d27")
        ax.plot(episodes, rewards, color="#6c8ebf", alpha=0.3, linewidth=0.8, label="Episode")
        if rolling_avg is not None:
            ax.plot(roll_x, rolling_avg, color="#00d4aa", linewidth=2.5, label=f"Avg({window})")
        ax.set_xlabel("Episode", color="white"); ax.set_ylabel("Reward", color="white")
        ax.tick_params(colors="white"); ax.spines[:].set_color("#444")
        ax.legend(facecolor="#1a1d27", labelcolor="white"); ax.grid(True, color="#333", linestyle="--", alpha=0.4)
        st.pyplot(fig, use_container_width=True)

    with tab2:
        st.markdown('<div class="section-header">Inlining Decision Distribution</div>', unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        labels  = ["Inline", "No-Inline"]
        rl_vals = [rl["inline_count"],   rl["no_inline_count"]]
        h_vals  = [heur["inline_count"], heur["no_inline_count"]]

        with col_a:
            st.markdown("**RL (PPO)**")
            fig2, ax2 = plt.subplots(figsize=(4, 4))
            fig2.patch.set_facecolor("#0f1117"); ax2.set_facecolor("#1a1d27")
            wedges, texts, autotexts = ax2.pie(rl_vals, labels=labels, colors=["#00d4aa","#e05252"],
                                                autopct="%1.1f%%", textprops={"color":"white"})
            st.pyplot(fig2)

        with col_b:
            st.markdown("**Heuristic**")
            fig3, ax3 = plt.subplots(figsize=(4, 4))
            fig3.patch.set_facecolor("#0f1117"); ax3.set_facecolor("#1a1d27")
            ax3.pie(h_vals, labels=labels, colors=["#6c8ebf","#aaaaaa"],
                    autopct="%1.1f%%", textprops={"color":"white"})
            st.pyplot(fig3)

    with tab3:
        st.markdown('<div class="section-header">Mean Reward Comparison</div>', unsafe_allow_html=True)
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        fig4.patch.set_facecolor("#0f1117"); ax4.set_facecolor("#1a1d27")
        policies = ["RL (PPO)", "Heuristic"]
        vals  = [rl["mean_reward"], heur["mean_reward"]]
        stds  = [rl["std_reward"],  heur["std_reward"]]
        colors= ["#00d4aa", "#6c8ebf"]
        bars  = ax4.bar(policies, vals, color=colors, width=0.45, yerr=stds,
                        capsize=5, error_kw={"ecolor":"white"}, alpha=0.9)
        for bar, v in zip(bars, vals):
            ax4.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{v:.2f}",
                     ha="center", va="bottom", color="white", fontsize=11)
        ax4.tick_params(colors="white"); ax4.spines[:].set_color("#444")
        ax4.grid(True, axis="y", color="#333", linestyle="--", alpha=0.4)
        ax4.axhline(0, color="#888", linewidth=0.8, linestyle="--")
        st.pyplot(fig4, use_container_width=True)

    with tab4:
        st.markdown('<div class="section-header">Call Graph (Sample Program)</div>', unsafe_allow_html=True)
        try:
            import networkx as nx

            sample_program = st.session_state.eval_dataset[0]

            # Collect RL decisions on sample
            sample_env = CompilerEnv(program_functions=sample_program)
            sample_obs, _ = sample_env.reset()
            sample_actions = []
            done = False
            while not done:
                action, _, _ = st.session_state.agent.select_action(sample_obs)
                sample_obs, _, terminated, truncated, _ = sample_env.step(action)
                sample_actions.append(action)
                done = terminated or truncated

            # Build graph
            n = len(sample_program)
            G = nx.DiGraph()
            for i in range(n): G.add_node(i)
            for i in range(1, n):
                depth_i = sample_program[i]["call_graph_depth"]
                parent  = max(0, i - max(1, int(depth_i)))
                G.add_edge(parent, i)

            pos = nx.spring_layout(G, seed=42)
            node_colors  = ["#00d4aa" if sample_actions[i]==1 else "#e05252" for i in range(n)]
            node_sizes   = [max(200, int(sample_program[i]["function_size"])*3) for i in range(n)]

            fig5, ax5 = plt.subplots(figsize=(10, 6))
            fig5.patch.set_facecolor("#0f1117"); ax5.set_facecolor("#0f1117")
            nx.draw_networkx(G, pos, node_color=node_colors, node_size=node_sizes,
                             labels={i:f"f{i}" for i in range(n)},
                             font_color="white", font_size=7,
                             edge_color="#555", arrows=True, ax=ax5)
            from matplotlib.patches import Patch
            ax5.legend(handles=[Patch(facecolor="#00d4aa",label="Inlined"),
                                  Patch(facecolor="#e05252",label="Not Inlined")],
                       facecolor="#1a1d27", labelcolor="white")
            ax5.axis("off")
            st.pyplot(fig5, use_container_width=True)
        except ImportError:
            st.warning("NetworkX not installed. Run: `pip install networkx`")

    # ------------------------------------------------------------------ #
    # Comparison Table
    # ------------------------------------------------------------------ #
    st.divider()
    st.markdown('<div class="section-header">📋 Full Metrics Table</div>', unsafe_allow_html=True)
    import pandas as pd
    table_data = {
        "Metric": [
            "Mean Reward", "Std Reward",
            "Total Exec Improvement", "Total Code Size Added",
            "Inline Rate (%)", "# Inline Decisions", "# No-Inline Decisions",
        ],
        "RL (PPO)": [
            f"{rl['mean_reward']:.3f}", f"{rl['std_reward']:.3f}",
            f"{rl['total_exec_improvement']:.2f}", f"{rl['total_code_size_added']:.2f}",
            f"{rl['inline_rate']*100:.1f}%", rl["inline_count"], rl["no_inline_count"],
        ],
        "Heuristic": [
            f"{heur['mean_reward']:.3f}", f"{heur['std_reward']:.3f}",
            f"{heur['total_exec_improvement']:.2f}", f"{heur['total_code_size_added']:.2f}",
            f"{heur['inline_rate']*100:.1f}%", heur["inline_count"], heur["no_inline_count"],
        ],
    }
    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

else:
    st.info("👈 Configure parameters in the sidebar and click **Train & Evaluate** to begin.")

    st.markdown("---")
    st.markdown("""
    ### 🧪 How It Works
    
    | Component | Description |
    |-----------|-------------|
    | **CompilerEnv** | Gym-style environment simulating function inlining decisions |
    | **State** | 6 features: function size, basic blocks, calls, recursion, loop depth, CG depth |
    | **Action** | Binary: `0` = No-Inline, `1` = Inline |
    | **Reward** | `α × exec_speedup − β × code_size_increase` |
    | **PPO Agent** | Actor-Critic with 64→32 hidden layers, clipped surrogate objective |
    | **Baseline** | Traditional heuristic: inline if `function_size < threshold` |
    
    ### 📚 Inspired By
    > *MLGO: A Machine Learning Guided Compiler Optimizations Framework* — Google, 2022
    """)
