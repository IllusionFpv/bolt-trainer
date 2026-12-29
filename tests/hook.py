# SPDX-FileCopyrightText: 2026 IllusionFpv
# SPDX-License-Identifier: GPL-3.0-only
"""A module in place of the waveform loss: tests/modules/window_mse computes the MSE of Bolt through the hook, so every training must be
the same as without it, to the last bit. Needs Vulkan (not with --cpu) and a Bolt built with that folder:

  build.cmd BUILD tests\\modules        (or cmake -DBOLT_MODULES_DIR=tests/modules)
  python hook.py BUILD/bolt.exe [--cpu]    --cpu: on the processor"""

import os
import sys
from pathlib import Path

import regression
from regression import CASES

MSE = {"loss": {"waveform": "mse", "spectral_weight": 0.0005}}

EPOCHS = 2    # enough for two trainings to part; the software Vulkan of the CI is slow


def train(exe, recipe):
    return regression.train(exe, recipe, EPOCHS)


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    exe, failed, cpu = str(Path(sys.argv[1]).resolve()), 0, "--cpu" in sys.argv[2:]

    def say(good, name, detail=""):
        nonlocal failed
        failed += not good
        print(f"{'ok  ' if good else 'FAIL'}  {name}" + ("" if good else f"\n{detail}"))

    def through(recipe, scale=1):
        return dict(recipe, modules={**recipe.get("modules", {}), "window_mse": {"scale": scale}})

    weighed = {"loss": dict(MSE["loss"], mute_weight=3)}
    level = {"loss": dict(MSE["loss"], level_exponent=1)}
    for name, recipe, gpus in (("Lite and Full", MSE, "1"), ("silent captures weighed 3", weighed, "1"), ("weight for the level", level, "1"), ("16-bit", dict(MSE, half_precision=True), "1"),
                               ("with another module", dict(MSE, modules={"rms_level": {"weight": 0.1}}), "1"), ("batch split on two", MSE, "test")):
        if cpu and (recipe.get("half_precision") or gpus == "test"):
            continue    # there is neither on the processor
        os.environ["PNAM_GPU"] = "cpu" if cpu else gpus
        (usual, before, _), (hooked, after, output) = train(exe, recipe), train(exe, through(recipe))
        say(bool(usual and hooked) and usual["esr_history"] == hooked["esr_history"] and before == after
            and ("Batch split" in output) == (gpus == "test"), f"{name}: the same training", output[-600:])
    os.environ["PNAM_GPU"] = "cpu" if cpu else "1"
    say(train(exe, through(MSE, 2))[1] != train(exe, through(MSE))[1], "another scale: another training")
    dual = next(c["loss"] for c in CASES.values() if c["loss"]["waveform"] == "dual_file_esr")
    progress, _, output = train(exe, through({"loss": dual}))
    say(progress is None and "must ask for mse" in output, "not with dual_file_esr", output[-600:])
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
