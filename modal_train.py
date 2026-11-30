"""Train ACT on PotatoArm_Seed_pick using Modal cloud GPU (L4).

Usage:
    # 1. Start training (runs on Modal L4 GPU, uploads local datasets/PotatoArm_Seed_pick)
    modal run modal_train.py

    # Optional: customize steps / batch_size / job_name
    modal run modal_train.py --steps 40000 --batch-size 32 --job-name act_PotatoArm_Seed_pick_v2

    # 2. Download the trained model back to local machine
    modal volume get potatoarm-outputs act_PotatoArm_Seed_pick/checkpoints/last/pretrained_model ./outputs/train/act_PotatoArm_Seed_pick/checkpoints/last/pretrained_model
"""

import shutil
import subprocess
from pathlib import Path

import modal

APP_NAME = "potatoarm-train"
VOLUME_NAME = "potatoarm-outputs"
LOCAL_REPO_DIR = Path(__file__).parent
LOCAL_DATASET_DIR = LOCAL_REPO_DIR / "datasets" / "PotatoArm_Seed_pick"

app = modal.App(APP_NAME)
outputs_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libavcodec-dev", "libavformat-dev", "libavutil-dev")
    .add_local_file(str(LOCAL_REPO_DIR / "pyproject.toml"), remote_path="/workspace/lerobot/pyproject.toml", copy=True)
    .add_local_file(str(LOCAL_REPO_DIR / "setup.py"), remote_path="/workspace/lerobot/setup.py", copy=True)
    .add_local_file(str(LOCAL_REPO_DIR / "MANIFEST.in"), remote_path="/workspace/lerobot/MANIFEST.in", copy=True)
    .add_local_file(str(LOCAL_REPO_DIR / "README.md"), remote_path="/workspace/lerobot/README.md", copy=True)
    .add_local_dir(str(LOCAL_REPO_DIR / "src"), remote_path="/workspace/lerobot/src", copy=True)
    .run_commands("pip install --no-cache-dir -e /workspace/lerobot")
    .add_local_dir(
        str(LOCAL_DATASET_DIR),
        remote_path="/workspace/datasets/PotatoArm_Seed_pick",
    )
)


@app.function(
    image=image,
    gpu="L4",
    volumes={"/outputs": outputs_vol},
    timeout=60 * 60 * 4,  # 4 hours max
)
def train_act(
    steps: int = 30000,
    batch_size: int = 32,
    chunk_size: int = 40,
    n_action_steps: int = 20,
    save_freq: int = 10000,
    job_name: str = "act_PotatoArm_Seed_pick",
):
    output_dir = Path("/outputs") / job_name
    if output_dir.exists():
        shutil.rmtree(output_dir)

    cmd = [
        "lerobot-train",
        "--dataset.repo_id=local/PotatoArm_Seed_pick",
        "--dataset.root=/workspace/datasets/PotatoArm_Seed_pick",
        "--dataset.video_backend=pyav",
        "--policy.type=act",
        f"--policy.chunk_size={chunk_size}",
        f"--policy.n_action_steps={n_action_steps}",
        "--policy.push_to_hub=false",
        f"--batch_size={batch_size}",
        f"--steps={steps}",
        f"--save_freq={save_freq}",
        "--log_freq=200",
        "--num_workers=4",
        f"--output_dir={output_dir}",
        f"--job_name={job_name}",
    ]
    print("Running command:\n  " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    outputs_vol.commit()
    print(f"\nTraining finished! Checkpoints saved to Modal volume '{VOLUME_NAME}' at: {job_name}/checkpoints/last/pretrained_model")


@app.local_entrypoint()
def main(
    steps: int = 30000,
    batch_size: int = 32,
    chunk_size: int = 40,
    n_action_steps: int = 20,
    save_freq: int = 10000,
    job_name: str = "act_PotatoArm_Seed_pick",
):
    train_act.remote(
        steps=steps,
        batch_size=batch_size,
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        save_freq=save_freq,
        job_name=job_name,
    )
