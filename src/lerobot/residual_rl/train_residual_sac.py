"""Train Asymmetric Residual SAC on top of a frozen ACT policy for PotatoArm_Seed.

Training flow:
1. Freeze ACT base (can be either the original BC checkpoint `020000` or a Plan A+ fine-tuned
   checkpoint like `round_3_act_ft`).
2. Warmup phase (`--warmup_episodes`): run base ACT with tiny residual noise to populate the
   replay buffer with realistic trajectories.
3. Online SAC phase: roll out combined policy `a = a_act + scale * delta_a` in MuJoCo, updating
   the Asymmetric Twin-Critic and Zero-Init Residual Actor `utd_ratio` times per step.
4. Periodically run deterministic paired evaluation on fixed seeds, saving `best_residual_sac.pt`
   whenever Cup Success Rate (or Grasp Rate / FinalXY) improves, plus `latest_residual_sac.pt`.

Usage:
    python -m lerobot.residual_rl.train_residual_sac \
        --base_policy_path outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model \
        --output_dir outputs/residual_rl/sac_v1 \
        --total_episodes 400
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from .env_wrapper import PotatoArmResidualEnv, ResidualEnvConfig
from .feature_extractor import FrozenACTFeatureExtractor
from .sac_agent import AsymmetricResidualSAC, ReplayBuffer, ResidualSACConfig


def run_eval_episodes(
    env: PotatoArmResidualEnv,
    agent: AsymmetricResidualSAC | None,
    num_episodes: int = 10,
    seed: int = 1000,
) -> dict[str, float]:
    """Deterministic evaluation over fixed seeds. If `agent is None`, evaluates pure base ACT."""
    grasped_l, success_l, final_xy_l, hit_l, res_l2_l, ret_l = [], [], [], [], [], []
    zero_res = np.zeros(env.action_dim, dtype=np.float32)

    for ep in range(num_episodes):
        actor_obs, _, _ = env.reset(seed=seed + ep)
        ep_ret = 0.0
        ep_res = []
        done = False
        info: dict = {}
        while not done:
            res_act = zero_res if agent is None else agent.select_action(actor_obs, deterministic=True)
            actor_obs, _, rew, terminated, truncated, info = env.step(res_act)
            ep_ret += rew
            ep_res.append(float(np.linalg.norm(res_act)))
            done = terminated or truncated

        grasped_l.append(bool(info.get("grasped", False)))
        success_l.append(bool(info.get("success", False)))
        final_xy_l.append(float(info.get("cube_cup_xy_mm", 999.0)))
        hit_l.append(int(info.get("table_hits", 0)))
        res_l2_l.append(float(np.mean(ep_res)) if ep_res else 0.0)
        ret_l.append(ep_ret)

    return {
        "grasp_rate": float(np.mean(grasped_l)) * 100.0,
        "success_rate": float(np.mean(success_l)) * 100.0,
        "mean_final_xy_mm": float(np.mean(final_xy_l)),
        "mean_table_hits": float(np.mean(hit_l)),
        "mean_res_l2": float(np.mean(res_l2_l)),
        "mean_return": float(np.mean(ret_l)),
    }


def train_residual_sac(
    base_policy_path: str | Path,
    output_dir: str | Path,
    total_episodes: int = 400,
    warmup_episodes: int = 15,
    max_steps: int = 340,
    arm_residual_scale: float = 0.10,
    gripper_residual_scale: float = 0.0045,
    batch_size: int = 256,
    buffer_capacity: int = 100_000,
    utd_ratio: int = 2,
    actor_lr: float = 3e-4,
    critic_lr: float = 3e-4,
    eval_every: int = 25,
    eval_episodes: int = 10,
    n_groups: int = 64,
    n_action_steps_override: int | None = None,
    xml_path: str = "assets/PotatoArm_Seed/scene.xml",
    device: str = "cuda",
    seed: int = 42,
    resume_path: str | Path | None = None,
) -> Path:
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    np.random.seed(seed)
    torch.manual_seed(seed)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"

    act_extractor = FrozenACTFeatureExtractor(
        policy_path=base_policy_path,
        device=device,
        n_groups=n_groups,
        n_action_steps_override=n_action_steps_override,
    )
    env_cfg = ResidualEnvConfig(
        xml_path=xml_path,
        max_steps=max_steps,
        arm_residual_scale=arm_residual_scale,
        gripper_residual_scale=gripper_residual_scale,
        show_viewer=False,
    )
    env = PotatoArmResidualEnv(act_extractor, env_cfg)

    sac_cfg = ResidualSACConfig(
        actor_obs_dim=env.actor_obs_dim,
        critic_state_dim=env.critic_state_dim,
        action_dim=env.action_dim,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
    )

    if resume_path is not None:
        agent, _ = AsymmetricResidualSAC.load(resume_path, device=device)
        print(f"[Residual SAC] Resumed weights from {resume_path}")
    else:
        agent = AsymmetricResidualSAC(sac_cfg, device=device)

    buffer = ReplayBuffer(
        capacity=buffer_capacity,
        actor_obs_dim=env.actor_obs_dim,
        critic_state_dim=env.critic_state_dim,
        action_dim=env.action_dim,
    )

    ckpt_meta = {
        "base_policy_path": str(base_policy_path),
        "n_groups": n_groups,
        "n_action_steps_override": n_action_steps_override,
        "env_config": asdict(env_cfg),
    }

    t0 = time.perf_counter()
    try:
        # Baseline evaluation of pure frozen ACT before any RL updates
        base_eval = run_eval_episodes(env, agent=None, num_episodes=eval_episodes, seed=1000)
        print(
            f"[Baseline ACT] eval ({eval_episodes} eps) | Grasp={base_eval['grasp_rate']:.1f}% | "
            f"Cup={base_eval['success_rate']:.1f}% | FinalXY={base_eval['mean_final_xy_mm']:.1f}mm | "
            f"Ret={base_eval['mean_return']:.2f}"
        )

        best_score = (-1.0, -1.0, -1e9)  # (success_rate, grasp_rate, -mean_final_xy_mm)
        total_env_steps = 0
        total_grad_steps = 0

        for ep in range(1, total_episodes + 1):
            actor_obs, critic_state, _ = env.reset(seed=seed + ep * 13)
            ep_ret = 0.0
            done = False
            info: dict = {}
            last_stats: dict[str, float] = {}

            while not done:
                if ep <= warmup_episodes:
                    if ep <= max(1, warmup_episodes // 3):
                        res_action = np.zeros(env.action_dim, dtype=np.float32)
                    else:
                        res_action = np.clip(
                            np.random.normal(0.0, 0.25, size=env.action_dim), -1.0, 1.0
                        ).astype(np.float32)
                else:
                    res_action = agent.select_action(actor_obs, deterministic=False)

                next_actor_obs, next_critic_state, reward, terminated, truncated, info = env.step(res_action)
                # Only treat true physical termination (cup success) as terminal for Bellman bootstrap
                buffer.add(
                    actor_obs=actor_obs,
                    critic_state=critic_state,
                    action=res_action,
                    reward=reward,
                    next_actor_obs=next_actor_obs,
                    next_critic_state=next_critic_state,
                    done=terminated,
                )

                actor_obs, critic_state = next_actor_obs, next_critic_state
                ep_ret += reward
                total_env_steps += 1
                done = terminated or truncated

                if ep > warmup_episodes and len(buffer) >= batch_size:
                    for _ in range(utd_ratio):
                        batch = buffer.sample(batch_size, agent.device)
                        last_stats = agent.update(batch)
                        total_grad_steps += 1

            phase = "WARMUP" if ep <= warmup_episodes else "TRAIN "
            if ep % 5 == 0 or ep == 1 or ep == total_episodes:
                q_str = f"Q={last_stats['q_mean']:.2f} alpha={last_stats['alpha']:.3f}" if last_stats else "warming up"
                print(
                    f"[{phase}] ep {ep:4d}/{total_episodes} | steps={total_env_steps:6d} | "
                    f"ret={ep_ret:6.2f} | grasp={int(info.get('grasped', False))} | "
                    f"cup={int(info.get('success', False))} | xy={info.get('cube_cup_xy_mm', 0.0):5.1f}mm | "
                    f"{q_str} | {time.perf_counter() - t0:.1f}s"
                )

            if ep % eval_every == 0 or ep == total_episodes:
                ev = run_eval_episodes(env, agent=agent, num_episodes=eval_episodes, seed=1000)
                score = (ev["success_rate"], ev["grasp_rate"], -ev["mean_final_xy_mm"])
                is_best = score > best_score
                if is_best:
                    best_score = score
                    agent.save(output_dir / "best_residual_sac.pt", extra_meta={**ckpt_meta, "eval": ev, "ep": ep})
                agent.save(output_dir / "latest_residual_sac.pt", extra_meta={**ckpt_meta, "eval": ev, "ep": ep})

                row = {"ep": ep, "env_steps": total_env_steps, "grad_steps": total_grad_steps, "is_best": is_best, **ev}
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

                star = " ★ NEW BEST" if is_best else ""
                print(
                    f"  >>> [EVAL ep={ep}] Grasp={ev['grasp_rate']:5.1f}% | Cup={ev['success_rate']:5.1f}% | "
                    f"FinalXY={ev['mean_final_xy_mm']:5.1f}mm | ResL2={ev['mean_res_l2']:.3f} | "
                    f"Ret={ev['mean_return']:6.2f}{star}"
                )
    finally:
        env.close()

    best_path = output_dir / "best_residual_sac.pt"
    if not best_path.exists():
        agent.save(best_path, extra_meta=ckpt_meta)
    print(f"[Residual SAC] Training finished! Best checkpoint: {best_path}")
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Asymmetric Residual SAC over frozen ACT")
    parser.add_argument(
        "--base_policy_path",
        type=str,
        default="outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/residual_rl/sac_v1")
    parser.add_argument("--total_episodes", type=int, default=400)
    parser.add_argument("--warmup_episodes", type=int, default=15)
    parser.add_argument("--max_steps", type=int, default=340)
    parser.add_argument("--arm_residual_scale", type=float, default=0.10)
    parser.add_argument("--gripper_residual_scale", type=float, default=0.0045)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--buffer_capacity", type=int, default=100000)
    parser.add_argument("--utd_ratio", type=int, default=2)
    parser.add_argument("--actor_lr", type=float, default=3e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--eval_every", type=int, default=25)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--n_groups", type=int, default=64)
    parser.add_argument("--n_action_steps", type=int, default=None)
    parser.add_argument("--xml_path", type=str, default="assets/PotatoArm_Seed/scene.xml")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_path", type=str, default=None)
    args = parser.parse_args()

    train_residual_sac(
        base_policy_path=args.base_policy_path,
        output_dir=args.output_dir,
        total_episodes=args.total_episodes,
        warmup_episodes=args.warmup_episodes,
        max_steps=args.max_steps,
        arm_residual_scale=args.arm_residual_scale,
        gripper_residual_scale=args.gripper_residual_scale,
        batch_size=args.batch_size,
        buffer_capacity=args.buffer_capacity,
        utd_ratio=args.utd_ratio,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        n_groups=args.n_groups,
        n_action_steps_override=args.n_action_steps,
        xml_path=args.xml_path,
        device=args.device,
        seed=args.seed,
        resume_path=args.resume_path,
    )


if __name__ == "__main__":
    main()
