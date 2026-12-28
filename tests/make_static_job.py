# SPDX-FileCopyrightText: 2026 IllusionFpv
"""A static job for ParaNAM Trainer's native worker (and for bolt), from a pair of WAVs, with the app's recipe for
static models: packed A2, output at -18 dBFS, MSE + MRSTFT, Adam 0.004, learning rate x0.994 per epoch, seed 0.

With the trainer's Python: python make_static_job.py INPUT.wav OUTPUT.wav FOLDER [--epochs 100]
Last 9 s = validation, the rest = training.
"""

import argparse
import json
from pathlib import Path

from nam.train.core import _get_packed_model_config
from paranam.fast_cpu_prepare import build_template


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("job", type=Path)
    ap.add_argument("--epochs", type=int, default=100)
    a = ap.parse_args()

    model = _get_packed_model_config()
    model["net"]["config"]["sample_rate"] = 48000
    name = a.output.stem
    template = build_template(model, {"name": name}, 48000, seed=0)
    template["native_recipe_version"] = 2
    template["capture_paths"] = {"c": [str(a.output.resolve())]}
    row = dict(x_path=str(a.input.resolve()), y_path=str(a.output.resolve()), delay=0, params={})
    train = dict(row, start_seconds=None, stop_seconds=-9.0, ny=8192)
    validation = dict(row, start_seconds=-9.0, stop_seconds=None, ny=None)
    job = a.job.resolve()
    job.mkdir(parents=True, exist_ok=True)
    spec = dict(project=str(job), models_directory=str(job / "export"), model=model,
                learning=dict(seed=0, trainer={}, rms_loss_normalization=False),
                data=dict(train=[train], validation=[validation], train_evaluation=[validation]),
                preferences=dict(device="vulkan", batch_size=16, epochs=a.epochs,
                                 advanced_training=dict(ny=8192, learning_rate=0.004, fast_cpu_vulkan=True)),
                static_captures=[dict(id="c", name=name, metadata={})])
    (job / "spec.json").write_text(json.dumps(spec), "utf-8")
    (job / "fast-cpu-template.json").write_text(json.dumps(template), "utf-8")


if __name__ == "__main__":
    main()
