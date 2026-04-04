# RL-Based Smart Compiler Optimization (MLGO Inspired)

> **Hackathon Project** — Reinforcement Learning replaces traditional compiler heuristics for function inlining decisions, inspired by Google's [MLGO](https://arxiv.org/abs/2202.00942) framework.

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Full Pipeline (Train + Evaluate + Visualize)

```bash
python main.py
```

### 3. Quick Test (500 episodes)

```bash
python main.py --episodes 500 --log-interval 100
```

### 4. Launch Streamlit Dashboard (Bonus UI)

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
project/
├── data/
│   ├── program_generator.py   # Synthetic program dataset generator
│   └── train_dataset.json     # Auto-generated on first run
│
├── env/
│   └── compiler_env.py        # CompilerEnv (OpenAI Gym-style)
│
├── models/
│   └── ppo_agent.py           # PPO Actor-Critic network (PyTorch)
│
├── training/
│   └── trainer.py             # GAE rollout + PPO update loop
│
├── evaluation/
│   ├── baseline.py            # Heuristic baseline + Evaluator
│   └── visualizer.py          # Plots (dark-themed, matplotlib)
│
├── checkpoints/               # Auto-created model saves
├── plots/                     # Auto-created visualization output
│
├── main.py                    # CLI entry point
├── app.py                     # Streamlit interactive dashboard
└── requirements.txt
```

---

## 🧠 System Design

### Environment (`CompilerEnv`)

| Feature | Description |
|---------|-------------|
| `function_size` | IR instruction count |
| `num_basic_blocks` | Structural complexity |
| `num_function_calls` | Number of call sites |
| `recursion_flag` | 1 if recursive |
| `loop_depth` | Max loop nesting depth |
| `call_graph_depth` | Depth from root in CG |

**Action Space**: Binary (`0` = No-Inline, `1` = Inline)

**Reward Function**:
```
reward = α × exec_speed_improvement − β × code_size_increase
```
- `α = 1.0` (weight for performance gain)
- `β = 0.5` (penalty for code size increase)
- Recursive inlining is penalized

### RL Model (PPO)

```
Input (6) → Linear(64) → ReLU → Linear(32) → ReLU
                                               ├── Actor: Linear(2) → Softmax
                                               └── Critic: Linear(1)
```

- **Algorithm**: Proximal Policy Optimization (PPO)
- **Advantage**: Generalized Advantage Estimation (GAE, λ=0.95)
- **Clipping**: ε = 0.2
- **Entropy bonus**: prevents premature convergence

### Heuristic Baseline

```python
# Traditional compiler policy
if function_size < threshold:
    inline()
```

---

## 📊 CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--episodes` | 2000 | Number of training episodes |
| `--train-programs` | 200 | Programs in training dataset |
| `--eval-programs` | 100 | Programs in evaluation set |
| `--lr` | 3e-4 | PPO learning rate |
| `--threshold` | 50 | Heuristic inline size threshold |
| `--checkpoint` | `checkpoints/ppo_compiler.pt` | Model save path |
| `--skip-training` | False | Load existing model, skip training |
| `--log-interval` | 200 | Print stats every N episodes |

---

## 📈 Expected Output

After `python main.py`:

```
✅ Run Complete! Output Files:
  ✓  Model checkpoint        → checkpoints/ppo_compiler.pt
  ✓  Training dataset        → data/train_dataset.json
  ✓  Eval dataset            → data/eval_dataset.json
  ✓  Training reward curve   → plots/training_curve.png
  ✓  Decision distribution   → plots/decision_distribution.png
  ✓  Reward comparison       → plots/reward_comparison.png
  ✓  Call graph              → plots/call_graph.png
```

---

## 🔬 How Simulation Works

Since integrating a real LLVM compiler on a laptop is impractical, we use a **physics-inspired simulation**:

| Decision | Exec Time Δ | Code Size Δ |
|----------|-------------|-------------|
| **Inline** (non-recursive) | `+0.1 × calls × (1 + 0.2 × loop_depth)` | `+0.3 × function_size` |
| **Inline** (recursive) | `−0.05 × size` (penalty!) | `+1.5 × function_size` |
| **No-Inline** | `0` | `0` |

This faithfully captures key trade-offs in real compiler inlining:
- Inlining removes call overhead but bloats code
- Loop depth amplifies the benefit of inlining
- Recursive inlining is almost always harmful

---

## 🎯 Key Results

The RL agent learns to:
1. **Inline small, frequently-called functions** (max benefit/cost ratio)
2. **Skip recursive functions** (avoid exponential code growth)
3. **Prioritize hot loops** (deeper loops = more reward for inlining)
4. **Balance the α/β trade-off** better than fixed thresholds

---

## 💡 MLGO Connection

This project mirrors the key ideas from Google's MLGO paper:

| MLGO | This Project |
|------|-------------|
| Real LLVM IR features | Simulated 6-feature vector |
| Real compile + run | Reward simulation |
| PPO policy | PPO Actor-Critic (identical algorithm) |
| Inlining for size/speed | Same optimization objective |
| Deployed in production | Hackathon demo |

---

## 📦 Requirements

```
torch>=2.0.0
numpy>=1.24.0
gymnasium>=0.29.0
matplotlib>=3.7.0
networkx>=3.1
streamlit>=1.28.0
pandas>=2.0.0
scipy>=1.11.0
tqdm>=4.65.0
```
