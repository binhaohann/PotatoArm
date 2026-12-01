"""Paired same-seed evaluator comparing Base ACT, Plan A+ ACT, and ACT + Residual SAC.

Supports evaluating any combination of:
- `--act_paths`: standard LeRobot `pretrained_model` directories (pure ACT or Plan A+ fine-tuned ACT)
- `--residual_paths`: saved `.pt` checkpoints from `train_residual_sac.py` (automatically loads
  the paired frozen ACT base + residual actor, or overrides it via `--base_policy_override`)

Usage (single-line PowerShell friendly):
    python -m lerobot.residual_rl.eval_residual --act_paths outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model outputs/world_model/round_3_act_ft/pretrained_model --residual_paths outputs/residual_rl/sac_v1/best_residual_sac.pt --num_episodes 20
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from .env_wrapper import PotatoArmResidualEnv, ResidualEnvConfig
from .feature_extractor import FrozenACTFeatureExtractor
from .sac_agent import AsymmetricResidualSAC
from .train_residual_sac import run_eval_episodes


def evaluate_act_only(
    policy_path: str | Path,
    num_episodes: int = 20,
    max_steps: int = 360,
    xml_path: str = "assets/PotatoArm_Seed/scene.xml",
    show_viewer: bool = False,
    device: str = "cuda",
    seed: int = 1000,
    n_action_steps_override: int | None = None,
) -> dict:
    t0 = time.perf_counter()
    extractor = FrozenACTFeatureExtractor(
        policy_path=policy_path,
        device=device,
        n_action_steps_override=n_action_steps_override,
    )
    env_cfg = ResidualEnvConfig(xml_path=xml_path, max_steps=max_steps, show_viewer=show_viewer)
    env = PotatoArmResidualEnv(extractor, env_cfg)
    try:
        res = run_eval_episodes(env, agent=None, num_episodes=num_episodes, seed=seed)
    finally:
        env.close()
    res["label"] = f"ACT: {Path(policy_path).parent.name}/{Path(policy_path).name}"
    res["elapsed_s"] = time.perf_counter() - t0
    return res


def evaluate_residual_ckpt(
    ckpt_path: str | Path,
    num_episodes: int = 20,
    max_steps: int = 360,
    xml_path: str | None = None,
    base_policy_override: str | None = None,
    show_viewer: bool = False,
    device: str = "cuda",
    seed: int = 1000,
) -> dict:
    t0 = time.perf_counter()
    agent, meta = AsymmetricResidualSAC.load(ckpt_path, device=device)
    base_path = base_policy_override or meta.get("base_policy_path")
    if not base_path:
        raise ValueError(f"Checkpoint {ckpt_path} has no base_policy_path; pass --base_policy_override.")

    saved_env_cfg = dict(meta.get("env_config", {}))
    if xml_path is not None:
        saved_env_cfg["xml_path"] = xml_path
    saved_env_cfg["max_steps"] = max_steps
    saved_env_cfg["show_viewer"] = show_viewer
    env_cfg = ResidualEnvConfig(**saved_env_cfg)

    extractor = FrozenACTFeatureExtractor(
        policy_path=base_path,
        device=device,
        n_groups=int(meta.get("n_groups", 64)),
        n_action_steps_override=meta.get("n_action_steps_override"),
    )
    env = PotatoArmResidualEnv(extractor, env_cfg)
    try:
        res = run_eval_episodes(env, agent=agent, num_episodes=num_episodes, seed=seed)
    finally:
        env.close()
    res["label"] = f"ResSAC: {Path(ckpt_path).parent.name}/{Path(ckpt_path).name}"
    res["elapsed_s"] = time.perf_counter() - t0
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired same-seed comparison: ACT vs Plan A+ vs Residual SAC")
    parser.add_argument("--act_paths", nargs="*", default=[])
    parser.add_argument("--residual_paths", nargs="*", default=[])
    parser.add_argument("--base_policy_override", type=str, default=None)
    parser.add_argument("--num_episodes", type=int, default=20)
    parser.add_argument("--max_steps", type=int, default=360)
    parser.add_argument("--xml_path", type=str, default="assets/PotatoArm_Seed/scene.xml")
    parser.add_argument("--show_viewer", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--n_action_steps", type=int, default=None)
    args = parser.parse_args()

    if not args.act_paths and not args.residual_paths:
        args.act_paths = ["outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model"]

    results = []
    for p in args.act_paths:
        print(f"\n[Eval] Running {args.num_episodes} episodes (seed={args.seed}) for ACT: {p}")
        results.append(
            evaluate_act_only(
                policy_path=p,
                num_episodes=args.num_episodes,
                max_steps=args.max_steps,
                xml_path=args.xml_path,
                show_viewer=args.show_viewer,
                device=args.device,
                seed=args.seed,
                n_action_steps_override=args.n_action_steps,
            )
        )

    for p in args.residual_paths:
        print(f"\n[Eval] Running {args.num_episodes} episodes (seed={args.seed}) for Residual SAC: {p}")
        results.append(
            evaluate_residual_ckpt(
                ckpt_path=p,
                num_episodes=args.num_episodes,
                max_steps=args.max_steps,
                xml_path=args.xml_path,
                base_policy_override=args.base_policy_override,
                show_viewer=args.show_viewer,
                device=args.device,
                seed=args.seed,
            )
        )

    print("\n" + "=" * 106)
    print(f"{'Policy':<46s} | {'Grasp%':>6s} | {'Cup%':>6s} | {'FinalXY':>8s} | {'HitTbl':>6s} | {'ResL2':>6s} | {'Ret':>6s}")
    print("-" * 106)
    for r in results:
        label = r["label"]
        if len(label) > 46:
            label = "..." + label[-43:]
        print(
            f"{label:<46s} | {r['grasp_rate']:5.1f}% | {r['success_rate']:5.1f}% | "
            f"{r['mean_final_xy_mm']:6.1f}mm | {r['mean_table_hits']:6.1f} | "
            f"{r['mean_res_l2']:6.3f} | {r['mean_return']:6.2f}"
        )
    print("=" * 106)


if __name__ == "__main__":
    main()
