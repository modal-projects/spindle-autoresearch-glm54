"""Optional CPU launcher for an experiment against a remote Tinker backend."""

from __future__ import annotations

import os
import shlex

import modal

from train import main

app = modal.App("lora-capacity-and-reasoning")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_pyproject("pyproject.toml")
    .add_local_python_source("train", "benchmark", "probes")
)
secret_name = os.getenv("TRACK1_MODAL_SECRET")
volume_name = os.getenv("TRACK1_MODAL_VOLUME")
volume = modal.Volume.from_name(volume_name) if volume_name else None


@app.function(
    image=image,
    timeout=24 * 3600,
    secrets=[modal.Secret.from_name(secret_name, required_keys=["TINKER_API_KEY"])]
    if secret_name
    else [],
    volumes={"/runs": volume} if volume is not None else {},
)
def run_experiment(argv: list[str]) -> None:
    os.chdir("/runs")
    main(argv)


@app.local_entrypoint()
def launch(args: str) -> None:
    if not secret_name or volume is None:
        raise ValueError(
            "set TRACK1_MODAL_SECRET and TRACK1_MODAL_VOLUME before launching"
        )
    print(run_experiment.spawn(shlex.split(args)).object_id, flush=True)
