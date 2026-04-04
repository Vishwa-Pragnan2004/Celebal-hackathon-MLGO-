"""
FastAPI bridge — exposes the Python RL training as REST + SSE endpoints
so the Next.js frontend can drive training and poll results.

Endpoints:
  POST /api/train           → start training (streams progress via SSE)
  GET  /api/train/stream    → SSE stream of episode rewards
  GET  /api/results         → latest evaluation results (JSON)
  GET  /api/status          → current training status
"""

import asyncio
import json
import sys
import os
import threading
import uuid
import random
from pathlib import Path
from typing import AsyncGenerator

import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent / "project"))

from data.program_generator import generate_dataset
from training.trainer import Trainer, RolloutBuffer, compute_gae
from evaluation.baseline import HeuristicBaseline, Evaluator
from env.compiler_env import CompilerEnv
from models.ppo_agent import PPOAgent

app = FastAPI(title="RL Compiler Optimizer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

class TrainingState:
    def __init__(self):
        self.running      = False
        self.done         = False
        self.episode      = 0
        self.total        = 0
        self.rewards: list[float] = []
        self.rl_metrics: dict = {}
        self.heur_metrics: dict = {}
        self.agent: PPOAgent | None = None
        self.eval_dataset: list = []
        self.lock = threading.Lock()

    def reset(self, total: int):
        with self.lock:
            self.running   = True
            self.done      = False
            self.episode   = 0
            self.total     = total
            self.rewards   = []
            self.rl_metrics  = {}
            self.heur_metrics = {}
            self.agent     = None

state = TrainingState()


# ---------------------------------------------------------------------------
# Request model
# ---------------------------------------------------------------------------

class TrainRequest(BaseModel):
    episodes: int       = 1500
    train_programs: int = 150
    eval_programs: int  = 60
    lr: float           = 3e-4
    threshold: int      = 50


# ---------------------------------------------------------------------------
# Background training thread
# ---------------------------------------------------------------------------

def _run_training(req: TrainRequest):
    """Run PPO training in a background thread, updating shared state."""
    # Use random seeds for variety
    train_seed = random.randint(0, 100000)
    eval_seed = random.randint(100001, 200000)
    
    train_ds = generate_dataset(num_programs=req.train_programs, seed=train_seed)
    eval_ds  = generate_dataset(num_programs=req.eval_programs,  seed=eval_seed)

    with state.lock:
        state.eval_dataset = eval_ds

    agent = PPOAgent(obs_dim=6, action_dim=2, lr=req.lr)
    
    # [Persistence] Load weights if they exist
    checkpoint_path = "project/checkpoints/ppo_compiler.pt"
    if os.path.exists(checkpoint_path):
        try:
            agent.load(checkpoint_path)
            agent.network.train() # Ensure in training mode
            print(f"[API] Resuming training from {checkpoint_path}")
        except Exception as e:
            print(f"[API] Warning: Could not load checkpoint: {e}")

    buffer = RolloutBuffer()

    for ep in range(req.episodes):
        prog_idx = ep % len(train_ds)
        program  = train_ds[prog_idx]
        env      = CompilerEnv(program_functions=program)
        obs, _   = env.reset()
        ep_reward = 0.0
        done = False

        while not done:
            action, log_prob, value = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            buffer.add(obs, action, reward, value, log_prob, done)
            ep_reward += reward
            obs = next_obs

            if len(buffer) >= 256:
                adv, ret = compute_gae(buffer.rewards, buffer.values, buffer.dones)
                agent.update(
                    np.array(buffer.obs), np.array(buffer.actions),
                    np.array(buffer.log_probs), ret, adv,
                )
                buffer.clear()

        with state.lock:
            state.episode = ep + 1
            state.rewards.append(ep_reward)

    # Flush remaining
    if len(buffer) > 0:
        adv, ret = compute_gae(buffer.rewards, buffer.values, buffer.dones)
        agent.update(np.array(buffer.obs), np.array(buffer.actions),
                     np.array(buffer.log_probs), ret, adv)

    # Save
    os.makedirs("project/checkpoints", exist_ok=True)
    agent.save("project/checkpoints/ppo_compiler.pt")

    # Evaluate
    heuristic = HeuristicBaseline(size_threshold=req.threshold)
    evaluator = Evaluator(agent=agent, heuristic=heuristic, dataset=eval_ds)
    rl_m, h_m = evaluator.run()

    with state.lock:
        state.agent       = agent
        state.rl_metrics  = rl_m
        state.heur_metrics = h_m
        state.running     = False
        state.done        = True


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/train")
async def start_training(req: TrainRequest):
    """Kick off training in background and return immediately."""
    if state.running:
        return {"status": "already_running"}
    state.reset(req.episodes)
    t = threading.Thread(target=_run_training, args=(req,), daemon=True)
    t.start()
    return {"status": "started", "episodes": req.episodes}


@app.get("/api/train/stream")
async def stream_progress():
    """
    Server-Sent Events (SSE) stream of training progress.
    Client reads this with EventSource or fetch+ReadableStream.
    """
    async def generator() -> AsyncGenerator[str, None]:
        last_ep = 0
        while True:
            await asyncio.sleep(0.5)
            with state.lock:
                ep       = state.episode
                total    = state.total
                rewards  = list(state.rewards)
                done     = state.done
                running  = state.running

            # Only send new data
            new_rewards = rewards[last_ep:]
            if new_rewards or done:
                payload = {
                    "episode": ep,
                    "total":   total,
                    "new_rewards": new_rewards,
                    "done":    done,
                    "running": running,
                }
                yield f"data: {json.dumps(payload)}\n\n"
                last_ep = ep

            if done and not running:
                break

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/results")
async def get_results():
    """Return evaluation results once training is complete."""
    with state.lock:
        if not state.done:
            return {"ready": False}
        return {
            "ready":        True,
            "rewards":      state.rewards,
            "rl_metrics":   state.rl_metrics,
            "heur_metrics": state.heur_metrics,
        }


@app.get("/api/status")
async def get_status():
    with state.lock:
        return {
            "running": state.running,
            "done":    state.done,
            "episode": state.episode,
            "total":   state.total,
            "pct":     round(state.episode / max(state.total, 1) * 100, 1),
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
