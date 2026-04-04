"""
Baseline & Evaluation for the RL Compiler Optimization project.

Implements:
  1. HeuristicBaseline — traditional compiler threshold-based inlining
  2. Evaluator         — compares RL agent vs heuristic on held-out programs
"""

import numpy as np
from env.compiler_env import CompilerEnv
from models.ppo_agent import PPOAgent


# ---------------------------------------------------------------------------
# Heuristic Baseline
# ---------------------------------------------------------------------------

class HeuristicBaseline:
    """
    Traditional compiler heuristic: inline if function_size < threshold.

    Mirrors the approach used by LLVM's default inlining cost model before
    ML-guided optimization was introduced.
    """

    def __init__(self, size_threshold: int = 50):
        """
        Args:
            size_threshold: Inline if function_size < this value.
        """
        self.size_threshold = size_threshold

    def select_action(self, obs: np.ndarray) -> int:
        """
        obs[0] = function_size
        obs[3] = recursion_flag
        """
        function_size  = obs[0]
        recursion_flag = obs[3]

        # Never inline recursive functions
        if recursion_flag:
            return 0

        return 1 if function_size < self.size_threshold else 0

    def evaluate(self, dataset: list[list[dict]]) -> dict:
        """Run heuristic over all programs and return aggregate metrics."""
        return _run_policy(self.select_action, dataset, name="Heuristic")


# ---------------------------------------------------------------------------
# Shared evaluation runner
# ---------------------------------------------------------------------------

def _run_policy(select_fn, dataset: list[list[dict]], name: str) -> dict:
    """
    Roll out a policy over the full dataset and collect metrics.

    Args:
        select_fn  : callable(obs) -> int action
        dataset    : list of programs
        name       : label for logging

    Returns:
        dict with aggregate metrics
    """
    all_rewards    = []
    all_exec_times = []
    all_code_sizes = []
    inline_decisions    = 0
    no_inline_decisions = 0

    for program in dataset:
        env = CompilerEnv(program_functions=program)
        obs, _ = env.reset()
        ep_reward = 0.0
        done = False

        while not done:
            action = select_fn(obs)
            if action == 1:
                inline_decisions += 1
            else:
                no_inline_decisions += 1

            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated

        all_rewards.append(ep_reward)
        all_exec_times.append(info["total_exec_time"])
        all_code_sizes.append(info["total_code_size"])

    total_decisions = inline_decisions + no_inline_decisions
    return {
        "name":           name,
        "mean_reward":    np.mean(all_rewards),
        "std_reward":     np.std(all_rewards),
        "total_exec_improvement": np.sum(all_exec_times),
        "total_code_size_added":  np.sum(all_code_sizes),
        "inline_rate":    inline_decisions / max(total_decisions, 1),
        "inline_count":   inline_decisions,
        "no_inline_count":no_inline_decisions,
        "num_programs":   len(dataset),
    }


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """
    Evaluates and compares the RL agent against the heuristic baseline.
    """

    def __init__(
        self,
        agent: PPOAgent,
        heuristic: HeuristicBaseline,
        dataset: list[list[dict]],
    ):
        self.agent     = agent
        self.heuristic = heuristic
        self.dataset   = dataset

    def run(self) -> tuple[dict, dict]:
        """
        Evaluate both policies on the test dataset.

        Returns:
            (rl_metrics, heuristic_metrics)
        """
        # RL policy selector
        def rl_select(obs: np.ndarray) -> int:
            action, _, _ = self.agent.select_action(obs)
            return action

        rl_metrics  = _run_policy(rl_select,                        self.dataset, name="RL (PPO)")
        heur_metrics = _run_policy(self.heuristic.select_action,    self.dataset, name="Heuristic")

        return rl_metrics, heur_metrics

    @staticmethod
    def print_report(rl: dict, heur: dict):
        """Pretty-print comparison table."""
        print("\n" + "=" * 65)
        print("  EVALUATION REPORT: RL vs Heuristic Baseline")
        print("=" * 65)

        rows = [
            ("Mean Reward",         rl["mean_reward"],           heur["mean_reward"],           "{:.3f}"),
            ("Std  Reward",         rl["std_reward"],            heur["std_reward"],            "{:.3f}"),
            ("Total Exec Improve.", rl["total_exec_improvement"],heur["total_exec_improvement"],"{:.2f}"),
            ("Total Code Size Added",rl["total_code_size_added"],heur["total_code_size_added"],  "{:.2f}"),
            ("Inline Rate (%)",     rl["inline_rate"] * 100,    heur["inline_rate"] * 100,     "{:.1f}"),
        ]

        print(f"  {'Metric':<28}  {'RL (PPO)':>12}  {'Heuristic':>12}")
        print(f"  {'-'*28}  {'-'*12}  {'-'*12}")
        for name, rl_val, heur_val, fmt in rows:
            print(f"  {name:<28}  {fmt.format(rl_val):>12}  {fmt.format(heur_val):>12}")

        # Improvement percentage
        if abs(heur["mean_reward"]) > 1e-6:
            pct = (rl["mean_reward"] - heur["mean_reward"]) / abs(heur["mean_reward"]) * 100
            tag = "📈 RL wins" if pct > 0 else "📉 Heuristic wins"
            print(f"\n  Reward Improvement: {pct:+.1f}%  {tag}")

        print(f"\n  Decision Distribution (RL):")
        print(f"    Inline:    {rl['inline_count']:6d} ({rl['inline_rate']*100:.1f}%)")
        print(f"    No-Inline: {rl['no_inline_count']:6d} ({(1-rl['inline_rate'])*100:.1f}%)")

        print(f"\n  Decision Distribution (Heuristic):")
        print(f"    Inline:    {heur['inline_count']:6d} ({heur['inline_rate']*100:.1f}%)")
        print(f"    No-Inline: {heur['no_inline_count']:6d} ({(1-heur['inline_rate'])*100:.1f}%)")

        print("=" * 65)
