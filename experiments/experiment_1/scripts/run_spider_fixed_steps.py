"""Prepare and run one Qwen2.5-0.5B LoRA data-volume control."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SHA = "e73377bf3140867131efe475ede4ab7b2d0d001b61b0ab494752da5f6072cb2d"
BASE_MODEL = "Qwen/Qwen2.5-0.5B"
BASE_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
SEED = 42
MICROBATCH = 2
ACCUMULATION = 8
FULL_STEPS = 500
FP16_INITIAL_LOSS_SCALE = 1024


def prepare(archive, size, steps, out):
    archive_hash = sha256(archive.read_bytes()).hexdigest()
    if archive_hash != ARCHIVE_SHA:
        raise ValueError(f"Unexpected restored archive SHA-256: {archive_hash}")
    with ZipFile(archive) as bundle:
        train = bundle.read("train.jsonl").splitlines()
        val_bytes = bundle.read("val_used_300.jsonl")
    if len(train) != 8222 or len(val_bytes.splitlines()) != 300:
        raise ValueError("Unexpected train or validation row count")

    # Dataset.shuffle(seed=42) uses numpy.default_rng(seed).permutation.
    subset = np.random.default_rng(SEED).permutation(len(train))[:size].tolist()
    if len({json.loads(train[i])["id"] for i in subset}) != size:
        raise ValueError("Training subset contains duplicate row IDs")

    slots = steps * MICROBATCH * ACCUMULATION
    rng = np.random.default_rng(SEED)
    exposure_indices = []
    while len(exposure_indices) < slots:
        cycle = rng.permutation(subset).tolist()
        exposure_indices.extend(cycle[:slots - len(exposure_indices)])
    exposures = b"\n".join(train[i] for i in exposure_indices) + b"\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_bytes(exposures)
    (out / "val.jsonl").write_bytes(val_bytes)
    (out / "subset_ids.txt").write_text(
        "".join(json.loads(train[index])["id"] + "\n" for index in subset),
        encoding="utf-8",
    )
    manifest = {
        "subset_size": size,
        "distinct_rows_in_schedule": len(set(exposure_indices)),
        "scheduled_train_rows": slots,
        "target_optimizer_steps": steps,
        "effective_batch_size": MICROBATCH * ACCUMULATION,
        "validation_rows_used": 8 if steps != FULL_STEPS else 300,
        "dataset_sha256": archive_hash,
        "train_sha256": sha256(exposures).hexdigest(),
        "source_val_sha256": sha256(val_bytes).hexdigest(),
        "seed": SEED,
        "model": BASE_MODEL,
        "revision": BASE_REVISION,
        "numpy_version": np.__version__,
    }
    (out / "control_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def train_and_package(size, steps, out, manifest):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    import torch
    from huggingface_hub import snapshot_download

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Enable a GPU in Kaggle before running training")

    run_name = f"spider_control_n{size}_s{steps}"
    run_dir = ROOT / "outputs" / run_name
    if run_dir.exists():
        raise FileExistsError(f"Previous training output exists: {run_dir}")
    model = snapshot_download(
        BASE_MODEL, revision=BASE_REVISION,
        allow_patterns=["*.json", "*.safetensors", "vocab.*", "merges.*", "*.jinja"],
    )
    smoke = steps != FULL_STEPS
    overrides = {
        "run_name": run_name,
        "model": model,
        "method": "lora",
        "seed": SEED,
        "data.train": out / "train.jsonl",
        "data.val": out / "val.jsonl",
        "train_size": "null",
        "val_size": 8 if smoke else "null",
        "report_to": "none",
        "training.per_device_train_batch_size": MICROBATCH,
        "training.gradient_accumulation_steps": ACCUMULATION,
        "training.max_steps": steps,
        "training.warmup_steps": 0 if smoke else 25,
        "training.eval_steps": 2 if smoke else 100,
        "training.fp16_initial_loss_scale": FP16_INITIAL_LOSS_SCALE,
    }
    command = [sys.executable, "-u", "-m", "src.train",
               "--config", "configs/sft_0.5b.yaml"]
    for key, value in overrides.items():
        command.extend(["--set", f"{key}={value}"])
    subprocess.run(command, cwd=ROOT, check=True)

    checkpoint = run_dir / f"checkpoint-{steps}"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if state["global_step"] != steps:
        raise ValueError("Trainer checkpoint does not match requested step")

    # Adam's state counts updates that actually ran, including with FP16 scaling.
    optimizer = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
    optimizer_steps = {int(values["step"]) for values in optimizer["state"].values()}
    if optimizer_steps != {steps}:
        raise ValueError(f"Adam update counts {sorted(optimizer_steps)} differ from target {steps}")

    train_summary = ROOT / "results" / f"{run_name}_train.json"
    summary = json.loads(train_summary.read_text())
    if (summary["train_size"], summary["val_size"]) != (
        manifest["scheduled_train_rows"], manifest["validation_rows_used"]
    ):
        raise ValueError("Loaded dataset size differs from the control manifest")

    manifest.update(
        global_step=state["global_step"],
        actual_optimizer_steps=steps,
        checkpoint=checkpoint.name,
        validation_at_checkpoint=next(
            entry for entry in state["log_history"]
            if entry.get("step") == steps and "eval_loss" in entry
        ),
        device=torch.cuda.get_device_name(0),
        mixed_precision="bf16" if summary["env"]["bf16"] else "fp16",
        versions={name: version(name) for name in ("torch", "transformers", "trl", "peft", "datasets", "accelerate")},
    )
    export = out / "export"
    adapter = export / "adapter"
    adapter.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(checkpoint / name, adapter / name)
    name = "subset_ids.txt"
    shutil.copyfile(out / name, export / name)
    for suffix in ("train", "log_history"):
        name = f"{run_name}_{suffix}.json"
        shutil.copyfile(ROOT / "results" / name, export / name)
    (export / "control_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )
    result = out.parent / f"{run_name}.zip"
    temporary = shutil.make_archive(str(out / run_name), "zip", root_dir=export)
    Path(temporary).replace(result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(500, 2000, 6563), required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--smoke", action="store_true", help="Two steps on the real data without replacing the inputs")
    args = parser.parse_args()

    steps = 2 if args.smoke else FULL_STEPS
    out = args.out.resolve() / f"spider_control_n{args.size}_s{steps}_work"
    manifest = prepare(args.archive, args.size, steps, out)
    if not args.prepare_only:
        train_and_package(args.size, steps, out, manifest)


if __name__ == "__main__":
    main()
