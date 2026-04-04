"""
main.py — Entry point for RL-Based Smart Compiler Optimization (MLGO Inspired)

Run:
    python main.py                          # full training + evaluation
    python main.py --episodes 500           # quick run
    python main.py --skip-training          # evaluation only (needs checkpoint)
"""

import os
import sys
import argparse
import numpy as np

# Ensure project root on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.program_generator import generate_dataset
from training.trainer import Trainer
from evaluation.baseline import HeuristicBaseline, Evaluator
from evaluation.visualizer import (
    plot_training_curve,
    plot_decision_distribution,
    plot_reward_comparison,
    plot_call_graph,
)
from models.ppo_agent import PPOAgent


# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="RL-Based Compiler Optimization — MLGO Inspired"
    )
    parser.add_argument("--episodes",      type=int,   default=2000,       help="Training episodes")
    parser.add_argument("--train-programs",type=int,   default=200,        help="Programs in training set")
    parser.add_argument("--eval-programs", type=int,   default=100,        help="Programs in evaluation set")
    parser.add_argument("--lr",            type=float, default=3e-4,       help="Learning rate")
    parser.add_argument("--threshold",     type=int,   default=50,         help="Heuristic size threshold")
    parser.add_argument("--checkpoint",    type=str,   default="checkpoints/ppo_compiler.pt", help="Model path")
    parser.add_argument("--skip-training", action="store_true",            help="Skip training, load existing model")
    parser.add_argument("--log-interval",  type=int,   default=200,        help="Log every N episodes")
    return parser.parse_args()


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    args = parse_args()

    print("\n" + "=" * 65)
    print("  RL-Based Smart Compiler Optimization (MLGO Inspired)")
    print("  Reinforcement Learning for Inlining Decisions")
    print("=" * 65 + "\n")

    # ------------------------------------------------------------------ #
    # 1. Data Generation
    # ------------------------------------------------------------------ #
    print("[Step 1] Generating synthetic program datasets...")
    train_dataset = generate_dataset(
        num_programs=args.train_programs,
        seed=42,
        save_path="data/train_dataset.json",
    )
    eval_dataset = generate_dataset(
        num_programs=args.eval_programs,
        seed=9999,
        save_path="data/eval_dataset.json",
    )
    print(f"         Train: {len(train_dataset)} programs | Eval: {len(eval_dataset)} programs\n")

    # ------------------------------------------------------------------ #
    # 2. PPO Agent
    # ------------------------------------------------------------------ #
    agent = PPOAgent(obs_dim=6, action_dim=2, lr=args.lr)

    # ------------------------------------------------------------------ #
    # 3. Training (or load checkpoint)
    # ------------------------------------------------------------------ #
    episode_rewards = []

    if args.skip_training and os.path.exists(args.checkpoint):
        print(f"[Step 2] Skipping training -- loading model from {args.checkpoint}")
        agent.load(args.checkpoint)
    else:
        print("[Step 2] Starting PPO Training...\n")
        trainer = Trainer(
            dataset=train_dataset,
            n_episodes=args.episodes,
            update_every=256,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            save_dir="checkpoints",
            log_interval=args.log_interval,
            lr=args.lr,
        )
        episode_rewards = trainer.train()
        agent = trainer.agent  # Use the trained agent

    # ------------------------------------------------------------------ #
    # 4. Evaluation
    # ------------------------------------------------------------------ #
    print("\n[Step 3] Evaluating on held-out test programs...")
    heuristic = HeuristicBaseline(size_threshold=args.threshold)
    evaluator = Evaluator(agent=agent, heuristic=heuristic, dataset=eval_dataset)

    rl_metrics, heur_metrics = evaluator.run()
    Evaluator.print_report(rl_metrics, heur_metrics)

    # ------------------------------------------------------------------ #
    # 5. Visualizations
    # ------------------------------------------------------------------ #
    print("\n[Step 4] Generating visualizations...")
    os.makedirs("plots", exist_ok=True)

    if episode_rewards:
        plot_training_curve(episode_rewards, window=50, save_path="plots/training_curve.png")

    plot_decision_distribution(rl_metrics, heur_metrics, save_path="plots/decision_distribution.png")
    plot_reward_comparison(rl_metrics, heur_metrics, save_path="plots/reward_comparison.png")

    # Call graph for one sample eval program
    sample_program = eval_dataset[0]

    # Collect RL decisions on the sample program for call graph coloring
    from env.compiler_env import CompilerEnv
    sample_env  = CompilerEnv(program_functions=sample_program)
    sample_obs, _ = sample_env.reset()
    sample_actions = []
    done = False
    while not done:
        action, _, _ = agent.select_action(sample_obs)
        sample_obs, _, terminated, truncated, _ = sample_env.step(action)
        sample_actions.append(action)
        done = terminated or truncated

    plot_call_graph(sample_program, inline_decisions=sample_actions, save_path="plots/call_graph.png")

    # ------------------------------------------------------------------ #
    # 6. Summary
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 65)
    print("  Run Complete! Output Files:")
    print("=" * 65)
    outputs = [
        ("Model checkpoint",       args.checkpoint),
        ("Training dataset",       "data/train_dataset.json"),
        ("Eval dataset",           "data/eval_dataset.json"),
        ("Training reward curve",  "plots/training_curve.png"),
        ("Decision distribution",  "plots/decision_distribution.png"),
        ("Reward comparison",      "plots/reward_comparison.png"),
        ("Call graph",             "plots/call_graph.png"),
    ]
    for label, path in outputs:
        exists = "[OK]" if os.path.exists(path) else "[--]"
        print(f"  {exists}  {label:<28} -> {path}")
    print("=" * 65)
    print("\nTip: Run `streamlit run app.py` for the interactive dashboard!\n")


if __name__ == "__main__":
    main()
