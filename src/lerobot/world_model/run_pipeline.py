"""End-to-end Plan A+ Dyna pipeline: Collect -> Train Residual WM -> Fine-tune ACT -> Paired Eval.

Supports multi-round Dyna iterations (`--rounds 1` or `--rounds 2`), where each round collects
fresh MuJoCo rollouts from the latest policy, retrains the Plan A+ Residual World Model Ensemble,
fine-tunes ACT via Short-Horizon BPTT, and compares Base ACT vs Fine-tuned ACT on identical seeds.

Usage:
    python -m lerobot.world_model.run_pipeline \
        --base_policy_path outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model \
        --work_dir outputs/world_model/plan_a_plus_run1 \
        --collect_episodes 60 \
        --wm_epochs 60 \
        --ft_steps 800 \
        --eval_episodes 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .collect_wm_data import collect_episodes
from .eval_pick import evaluate_policy
from .finetune_act_wm import finetune_act_with_wm
from .train_wm import train_world_model


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end Plan A+ (DiffFK + Residual WM + ACT FT) pipeline")
    parser.add_argument(
        "--base_policy_path",
        type=str,
        default="outputs/train/act_PotatoArm_Seed_pick/checkpoints/020000/pretrained_model",
    )
    parser.add_argument("--work_dir", type=str, default="outputs/world_model/plan_a_plus")
    parser.add_argument("--xml_path", type=str, default="assets/PotatoArm_Seed/scene.xml")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--collect_episodes", type=int, default=60)
    parser.add_argument("--max_steps", type=int, default=700)
    parser.add_argument("--n_action_steps", type=int, default=20)
    parser.add_argument("--wm_epochs", type=int, default=60)
    parser.add_argument("--wm_horizon", type=int, default=12)
    parser.add_argument("--wm_batch_size", type=int, default=2048)
    parser.add_argument("--ensemble_size", type=int, default=4)
    parser.add_argument("--ft_steps", type=int, default=800)
    parser.add_argument("--ft_batch_size", type=int, default=128)
    parser.add_argument("--ft_horizon", type=int, default=16)
    parser.add_argument("--ft_lr", type=float, default=1e-5)
    parser.add_argument("--eval_episodes", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    current_policy = Path(args.base_policy_path)
    eval_paths: list[Path] = [current_policy]

    for r in range(1, args.rounds + 1):
        print(f"\n================ Plan A+ Round {r}/{args.rounds} ================")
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

        train_world_model(
            data_dir=rollout_dir,
            output_path=wm_path,
            xml_path=args.xml_path,
            horizon=args.wm_horizon,
            ensemble_size=args.ensemble_size,
            epochs=args.wm_epochs,
            batch_size=args.wm_batch_size,
            device=args.device,
            seed=args.seed + r * 100,
        )

        current_policy = finetune_act_with_wm(
            base_policy_path=current_policy,
            wm_path=wm_path,
            rollout_dir=rollout_dir,
            output_dir=ft_dir,
            steps=args.ft_steps,
            batch_size=args.ft_batch_size,
            rollout_horizon=args.ft_horizon,
            lr=args.ft_lr,
            device=args.device,
            seed=args.seed + r * 100,
        )
        eval_paths.append(current_policy)

    if args.eval_episodes > 0:
        print("\n================ Paired Evaluation ================")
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

        print("\n" + "=" * 96)
        print(f"{'Policy':<48s} | {'Grasp%':>6s} | {'Cup%':>6s} | {'FinalXY':>8s} | {'HitTbl':>6s}")
        print("-" * 96)
        for r in results:
            label = str(Path(r["policy_path"]).parent.name + "/" + Path(r["policy_path"]).name)
            if len(label) > 48:
                label = "..." + label[-45:]
            print(
                f"{label:<48s} | {r['grasp_rate']:5.1f}% | {r['success_rate']:5.1f}% | "
                f"{r['mean_final_xy_mm']:6.1f}mm | {r['mean_table_hits']:6.1f}"
            )
        print("=" * 96)


if __name__ == "__main__":
    main()
