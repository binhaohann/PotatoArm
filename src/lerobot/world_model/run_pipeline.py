"""End-to-end Plan A+ v2 Dyna pipeline: Collect -> Train Residual WM -> Diagnose WM -> Fine-tune ACT -> Paired Eval.

Supports multi-round Dyna iterations (`--rounds 1` or `--rounds 2`), with P0 + P1 guarantees:
- Cumulative rollout buffer across rounds (no catastrophic forgetting of earlier state regions).
- Mode-stratified WM train/val split & episode-level bootstrap ensemble training.
- Aligned horizons (`wm_horizon >= ft_horizon >= n_action_steps`, default 20).
- Offline per-phase WM error & MuJoCo finite-difference gradient diagnostics after each round.
- Pessimistic ensemble FT anchored to the ORIGINAL base ACT + expert BC regularization + real
  MuJoCo validation checkpoint selection (separate validation seed 5000 vs test seed 1000).
- Paired final evaluation (default 100 episodes, max_steps=1000) with 95% Wilson CIs, cup-wall
  contacts, action jerk, grasp hesitation, and paired win/loss.

Usage:
    python -m lerobot.world_model.run_pipeline \
        --base_policy_path outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model \
        --work_dir outputs/world_model/plan_a_plus_v2 \
        --rounds 2 \
        --collect_episodes 60 \
        --wm_epochs 60 \
        --ft_steps 800 \
        --eval_episodes 100
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .check_wm_grad import diagnose_world_model
from .collect_wm_data import collect_episodes
from .eval_pick import evaluate_policy, print_eval_table
from .finetune_act_wm import finetune_act_with_wm
from .train_wm import train_world_model


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end Plan A+ v2 (DiffFK + Residual WM + ACT FT) pipeline")
    parser.add_argument(
        "--base_policy_path",
        type=str,
        default="outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model",
    )
    parser.add_argument("--work_dir", type=str, default="outputs/world_model/plan_a_plus_v2")
    parser.add_argument("--xml_path", type=str, default="assets/PotatoArm_Seed/scene.xml")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--collect_episodes", type=int, default=60)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--n_action_steps", type=int, default=20)
    parser.add_argument("--wm_epochs", type=int, default=60)
    parser.add_argument("--wm_horizon", type=int, default=20)
    parser.add_argument("--wm_batch_size", type=int, default=2048)
    parser.add_argument("--ensemble_size", type=int, default=4)
    parser.add_argument("--ft_steps", type=int, default=800)
    parser.add_argument("--ft_batch_size", type=int, default=128)
    parser.add_argument("--ft_horizon", type=int, default=20)
    parser.add_argument("--ft_lr", type=float, default=1e-5)
    parser.add_argument("--w_bc", type=float, default=1.0)
    parser.add_argument("--pessimism", type=float, default=0.5)
    parser.add_argument("--expert_dataset_root", type=str, default="datasets/PotatoArm_Seed_pick")
    parser.add_argument("--ft_eval_every", type=int, default=200)
    parser.add_argument("--ft_eval_episodes", type=int, default=24)
    parser.add_argument("--ft_eval_seed", type=int, default=5000)
    parser.add_argument("--wm_grad_windows", type=int, default=25)
    parser.add_argument("--eval_episodes", type=int, default=100)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.wm_horizon < args.ft_horizon:
        print(
            f"[Pipeline WARNING] wm_horizon={args.wm_horizon} < ft_horizon={args.ft_horizon}; "
            f"raising wm_horizon to {args.ft_horizon} so fine-tuning stays in-horizon."
        )
        args.wm_horizon = args.ft_horizon

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    current_policy = Path(args.base_policy_path)
    eval_paths: list[Path] = [current_policy]
    all_rollout_dirs: list[Path] = []

    for r in range(1, args.rounds + 1):
        print(f"\n================ Plan A+ v2 Round {r}/{args.rounds} ================")
        rollout_dir = work_dir / f"round_{r}_rollouts"
        wm_path = work_dir / f"round_{r}_wm_ensemble.pt"
        ft_dir = work_dir / f"round_{r}_act_ft" / "pretrained_model"

        collect_episodes(
            policy_path=current_policy,
            output_dir=rollout_dir,
            num_episodes=args.collect_episodes,
            max_steps=args.max_steps,
            xml_path=args.xml_path,
            device=args.device,
            seed=args.seed + r * 100,
            n_action_steps_override=args.n_action_steps,
            num_workers=args.num_workers,
        )
        all_rollout_dirs.append(rollout_dir)

        train_world_model(
            data_dir=all_rollout_dirs,
            output_path=wm_path,
            xml_path=args.xml_path,
            horizon=args.wm_horizon,
            ensemble_size=args.ensemble_size,
            epochs=args.wm_epochs,
            batch_size=args.wm_batch_size,
            device=args.device,
            seed=args.seed + r * 100,
        )

        if args.wm_grad_windows > 0:
            diagnose_world_model(
                wm_path=wm_path,
                data_dir=rollout_dir,
                xml_path=args.xml_path,
                horizon=args.wm_horizon,
                grad_horizon=min(5, args.wm_horizon),
                num_grad_windows=args.wm_grad_windows,
                device=args.device,
                seed=args.seed + r * 100,
            )

        current_policy = finetune_act_with_wm(
            base_policy_path=current_policy,
            wm_path=wm_path,
            rollout_dir=all_rollout_dirs,
            output_dir=ft_dir,
            steps=args.ft_steps,
            batch_size=args.ft_batch_size,
            rollout_horizon=args.ft_horizon,
            lr=args.ft_lr,
            w_bc=args.w_bc,
            pessimism=args.pessimism,
            device=args.device,
            seed=args.seed + r * 100,
            # Always anchor to the original expert ACT so the trust region does not drift per round
            anchor_policy_path=args.base_policy_path,
            n_action_steps=args.n_action_steps,
            expert_dataset_root=args.expert_dataset_root,
            eval_every=args.ft_eval_every,
            eval_episodes=args.ft_eval_episodes,
            eval_seed=args.ft_eval_seed,
            eval_max_steps=args.max_steps,
            eval_num_workers=min(2, args.num_workers),
            xml_path=args.xml_path,
        )
        eval_paths.append(current_policy)

    if args.eval_episodes > 0:
        print("\n================ Paired Final Evaluation ================")
        results = []
        for p in eval_paths:
            res = evaluate_policy(
                policy_path=p,
                num_episodes=args.eval_episodes,
                max_steps=args.max_steps,
                xml_path=args.xml_path,
                device=args.device,
                seed=1000,
                n_action_steps_override=args.n_action_steps,
                num_workers=args.num_workers,
            )
            results.append(res)

        print_eval_table(results)


if __name__ == "__main__":
    main()
