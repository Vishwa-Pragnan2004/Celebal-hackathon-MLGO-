"""
Synthetic program generator for the compiler optimization environment.

Generates datasets of 'programs', where each program is a list of
function-feature dicts simulating LLVM IR-level attributes.

This replaces real LLVM IR parsing for laptop-runnable experiments.
"""

import random
import json
from pathlib import Path
import numpy as np


# Default random seed for reproducibility
_DEFAULT_SEED = 42


def _make_function(rng: random.Random, np_rng: np.random.Generator, call_graph_depth: int = 0) -> dict:
    """Create one synthetic function feature dict."""
    recursive = int(rng.random() < 0.08)
    size = int(np_rng.integers(2, 400))
    return {
        "function_size":      float(size),
        "num_basic_blocks":   float(np_rng.integers(1, max(2, size // 8))),
        "num_function_calls": float(np_rng.integers(0, 15)),
        "recursion_flag":     recursive,
        "loop_depth":         float(np_rng.integers(0, 8)),
        "call_graph_depth":   float(min(call_graph_depth, 15)),
    }


def generate_program(
    min_functions: int = 5,
    max_functions: int = 30,
    seed: int | None = None,
) -> list[dict]:
    """
    Generate one synthetic program (a list of function features).

    Args:
        min_functions: Minimum number of functions in the program.
        max_functions: Maximum number of functions in the program.
        seed:          Optional random seed for reproducibility.

    Returns:
        List of function-feature dicts.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    n = rng.randint(min_functions, max_functions)
    program = []
    for i in range(n):
        # Simulate increasing call graph depth as we go deeper
        depth = int(np_rng.integers(0, min(i + 1, 15)))
        program.append(_make_function(rng, np_rng, call_graph_depth=depth))
    return program


def generate_dataset(
    num_programs: int = 200,
    min_functions: int = 5,
    max_functions: int = 30,
    seed: int = _DEFAULT_SEED,
    save_path: str | None = None,
) -> list[list[dict]]:
    """
    Generate a dataset of synthetic programs.

    Args:
        num_programs:  Number of programs to generate.
        min_functions: Minimum functions per program.
        max_functions: Maximum functions per program.
        seed:          Base seed (each program gets a deterministic unique seed).
        save_path:     Optional path to save dataset as JSON.

    Returns:
        List of programs (each program is a list of function dicts).
    """
    dataset = []
    for i in range(num_programs):
        prog = generate_program(
            min_functions=min_functions,
            max_functions=max_functions,
            seed=seed + i,
        )
        dataset.append(prog)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(dataset, f, indent=2)
        print(f"[DataGen] Saved {num_programs} programs to {out}")

    return dataset


def load_dataset(path: str) -> list[list[dict]]:
    """Load a previously saved dataset from JSON."""
    with open(path, "r") as f:
        return json.load(f)


if __name__ == "__main__":
    # Quick test
    ds = generate_dataset(num_programs=5, save_path="data/sample_dataset.json")
    print(f"Generated {len(ds)} programs")
    print(f"First program has {len(ds[0])} functions")
    print("Sample function:", ds[0][0])
