# SPDX-FileCopyrightText: 2026 IllusionFpv
# SPDX-License-Identifier: GPL-3.0-only
"""The modules in place of something of Bolt. tests/modules/window_mse computes the MSE of Bolt through the hook of the loss, and
tests/modules/same_hypernet its hypernetwork through the hook of the conditioner: every training must be the same as without them, to the last bit. Needs Vulkan (not with --cpu) and a Bolt built with that folder:

  build.cmd BUILD tests\\modules        (or cmake -DBOLT_MODULES_DIR=tests/modules)
  python hook.py BUILD/bolt.exe [--cpu]    --cpu: on the processor"""

import json
import os
import sys
import tempfile
from pathlib import Path

import regression
from regression import CASES

MSE = {"loss": {"waveform": "mse", "spectral_weight": 0.0005}}

EPOCHS = 2    # enough for two trainings to part; the software Vulkan of the CI is slow


def train(exe, recipe):
    return regression.train(exe, recipe, EPOCHS)


def conditioner(exe, say, cpu) -> None:
    """The widths have the epoch of the Full, so only what does not depend on that is compared with the usual training."""
    def run(folder, recipe, widths, *epochs):
        folder.mkdir()
        job = regression.pedal(folder)
        job["training"].update(recipe)
        job["model"]["widths"] = widths
        (folder / "job.json").write_text(json.dumps(job), "utf-8")
        regression.write_order(folder / "order.txt", job)
        for n in epochs:
            r = regression.run(exe, "train", folder, "--epochs", n, *(["--order", folder / "order.txt"] if len(epochs) == 1 else []), timeout=600)
            if r.returncode:
                return None, {}, r.stdout[-600:] + r.stderr[-600:]
        e = regression.run(exe, "eval", folder / "model.pnam", folder, "--csv", folder / "e.csv", timeout=600)
        table = (folder / "e.csv").read_text("utf-8") if e.returncode == 0 else e.stderr
        return json.loads((folder / "progress.json").read_text("utf-8")), json.loads((folder / "model.pnam").read_text("utf-8")), table

    def weights(model):
        sub = model["config"].get("submodels", [{"weight_offset": 0}])[-1]    # the Full, or the only one
        return model["weights"][sub["weight_offset"]:]

    cases = [("Lite and Full", MSE, ["lite", "full"], "1"), ("only Full", MSE, ["full"], "1"), ("only Lite", MSE, ["lite"], "1"),
             ("16-bit", dict(MSE, half_precision=True), ["lite", "full"], "1"), ("batch split on two", MSE, ["lite", "full"], "test")]
    for name, recipe, widths, gpus in cases:
        if cpu and (recipe.get("half_precision") or gpus == "test"):
            continue
        os.environ["PNAM_GPU"] = "cpu" if cpu else gpus
        with tempfile.TemporaryDirectory() as tmp:
            hooked = dict(recipe, modules={"same_hypernet": {}})
            usual, model, table = run(Path(tmp) / "usual", recipe, widths, EPOCHS)
            module, other, again = run(Path(tmp) / "module", hooked, widths, EPOCHS)
            say(bool(usual and module) and usual["esr_history"] == module["esr_history"] and weights(model) == weights(other)
                and table == again and other["metadata"]["training"]["modules"] == {"same_hypernet": {}}, f"conditioner, {name}: the same training", again)
            if name == "Lite and Full":
                told = other["metadata"]["training"] if module else {}
                say(bool(module) and told["epoch_lite"] == told["epoch_full"], "conditioner: both widths from the same epoch", told)
                # without --order: a resumed training would read it from the start
                whole, one, error = run(Path(tmp) / "whole", hooked, widths, EPOCHS, EPOCHS)
                parts, two, error = run(Path(tmp) / "parts", hooked, widths, 1, EPOCHS)
                say(bool(whole and parts) and whole["esr_history"] == parts["esr_history"] and one["weights"] == two["weights"], "conditioner: stopped and resumed", error)
                file = Path(tmp) / "usual" / "job.json"
                job = json.loads(file.read_text("utf-8"))
                job["training"]["modules"] = {"same_hypernet": {}}
                file.write_text(json.dumps(job), "utf-8")
                r = regression.run(exe, "train", file.parent, "--epochs", EPOCHS + 1, timeout=600)
                say(r.returncode == 3 and "another network" in r.stderr, "conditioner: not on the checkpoint of the hypernetwork", r.stdout[-300:] + r.stderr)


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
    conditioner(exe, say, cpu)
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
