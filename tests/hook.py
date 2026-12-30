# SPDX-FileCopyrightText: 2026 IllusionFpv
# SPDX-License-Identifier: GPL-3.0-only
"""The modules in place of something of Bolt. tests/modules/window_mse computes the MSE of Bolt through the hook of the loss, and
tests/modules/same_hypernet its hypernetwork through the hook of the conditioner: every training must be the same as without them, to the last bit.
tests/modules/echo is a filter after the network: it must find the echo that is in the capture. Needs Vulkan (not with --cpu) and a Bolt built with that folder:

  build.cmd BUILD tests\\modules        (or cmake -DBOLT_MODULES_DIR=tests/modules)
  python hook.py BUILD/bolt.exe [--cpu] [--only loss|conditioner|filter]    --cpu: on the processor"""

import csv
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path

import regression
from check_job import RATE, paranam_job, write_wav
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
                and table == again and other["metadata"]["training"]["modules"] == {"same_hypernet": {"mark": 0}}, f"conditioner, {name}: the same training", again)
            if name == "Lite and Full":
                told = other["metadata"]["training"] if module else {}
                say(bool(module) and told["epoch_lite"] == told["epoch_full"], "conditioner: both widths from the same epoch", told)
                # without --order: a resumed training would read it from the start
                whole, one, error = run(Path(tmp) / "whole", hooked, widths, EPOCHS, EPOCHS)
                parts, two, error = run(Path(tmp) / "parts", hooked, widths, 1, EPOCHS)
                say(bool(whole and parts) and whole["esr_history"] == parts["esr_history"] and one["weights"] == two["weights"], "conditioner: stopped and resumed", error)
                for before, options, what in (("usual", {}, "the hypernetwork"), ("whole", {"mark": 1}, "another option")):
                    file = Path(tmp) / before / "job.json"
                    job = json.loads(file.read_text("utf-8"))
                    job["training"]["modules"] = {"same_hypernet": options}
                    file.write_text(json.dumps(job), "utf-8")
                    r = regression.run(exe, "train", file.parent, "--epochs", EPOCHS + 1, timeout=600)
                    say(r.returncode == 3 and "another network" in r.stderr, f"conditioner: not on the checkpoint of {what}", r.stdout[-300:] + r.stderr)
    # the job of ParaNAM Trainer, that has its own reader
    os.environ["PNAM_GPU"] = "cpu" if cpu else "1"
    with tempfile.TemporaryDirectory() as tmp:
        spec, file = paranam_job(exe, Path(tmp))
        trained = []
        for modules in ({}, {"same_hypernet": {}}):
            spec["learning"]["bolt_modules"] = modules
            file.write_text(json.dumps(spec), "utf-8")
            r = regression.run(exe, "train", file.parent, "--epochs", 1, timeout=600)
            written = sorted(file.parent.rglob("model_parametric.pnam"))
            trained.append(weights(json.loads(written[0].read_text("utf-8"))) if r.returncode == 0 and written else None)
            for old in [*written, *file.parent.rglob("pnam-resume.bin")]:
                old.unlink()
        say(trained[0] is not None and trained[0] == trained[1], "conditioner, job of ParaNAM Trainer: the same training", (r.returncode, r.stdout[-300:] + r.stderr[-300:]))


def after_network(exe, say, cpu) -> None:
    """A static capture with an echo longer than the network can see: only the filter can learn it."""
    delay, amount, epochs = 7000, 0.5, 6
    noise = random.Random(7)
    x = [0.0]
    for _ in range(2 * RATE - 1):
        x.append(0.97 * x[-1] + 0.06 * noise.gauss(0, 1))
    dry = [0.5 * math.tanh(3 * v) for v in x]
    wet = [v + (amount * dry[t - delay] if t >= delay else 0) for t, v in enumerate(dry)]

    def run(folder, modules, *runs, widths=("lite", "full"), half=False, device=None):
        if not folder.exists():
            folder.mkdir()
            write_wav(folder / "x.wav", x)
            write_wav(folder / "y.wav", wet)
            job = {"format": "bolt-job", "version": 1, "model": {"type": "a2", "widths": list(widths), "head_scale": 0.02},
                   "data": {"folder": ".", "input": "x.wav", "train": [{"file": "y.wav"}], "validation": [{"file": "y.wav", "range": [0, 1]}]    # from the start: bolt eval has silence before it
                   },
                   "training": {"epochs": epochs, "seed": 3, "batch": 4, "window": 2048, "half_precision": half, "network_rate": {"start": 0.01},
                                "loss": {"waveform": "mse", "spectral_weight": 0.0005}, "modules": modules}}
            (folder / "job.json").write_text(json.dumps(job), "utf-8")
        kept = os.environ["PNAM_GPU"]
        os.environ["PNAM_GPU"] = device or kept
        for n in runs:
            r = regression.run(exe, "train", folder, "--epochs", n, timeout=600)
        os.environ["PNAM_GPU"] = kept
        if r.returncode:
            return None, {}, r.stdout[-600:] + r.stderr[-600:]
        return json.loads((folder / "progress.json").read_text("utf-8")), json.loads((folder / "model.nam").read_text("utf-8")), r.stdout

    def parts(model):    # of the Full, or of the only one
        model = model["config"]["submodels"][-1]["model"] if "submodels" in model["config"] else model
        return model["weights"][0] if model["architecture"] == "EchoExample" else None, model

    def last(progress):
        return progress["esr_history"][-1]["full"]

    echo = {"echo": {"delay": delay}}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        usual, _, _ = run(tmp / "usual", {}, epochs)
        found, model, output = run(tmp / "echo", echo, epochs)
        if not found or not usual:
            return say(False, "filter: trained", output)
        weight, full = parts(model)
        say(weight is not None and 0 < weight < 2 * amount and last(found) < 0.8 * last(usual), "filter: it learns the echo", (weight, last(found), last(usual)))
        say(full["config"]["network"]["architecture"] == "WaveNet" and full["config"]["delay"] == delay
            and model["metadata"]["training"]["modules"] == {"echo": {"delay": delay}}, "filter: in the model", full["architecture"])
        r = regression.run(exe, "eval", tmp / "echo" / "model.nam", tmp / "echo", "--csv", tmp / "e.csv", timeout=600)
        rows = list(csv.DictReader((tmp / "e.csv").open(encoding="utf-8"))) if r.returncode == 0 else []
        best = model["metadata"]["training"]["validation_esr_full"]
        # eval measures from the first sample, the training after the context
        say(bool(rows) and abs(float(rows[0]["esr"]) / best - 1) < 0.1, "filter: bolt eval plays it", (r.stderr, rows, best))
        for command in ("stability", "loudness"):
            r = regression.run(exe, command, tmp / "echo" / "model.nam", timeout=600)
            say(r.returncode == 0, f"filter: bolt {command}", r.stdout[-300:] + r.stderr)
        parted, other, output = run(tmp / "parts", echo, 2, epochs)
        say(bool(parted) and parted["esr_history"] == found["esr_history"] and parts(other)[1]["config"] == full["config"], "filter: stopped and resumed", output)
        alone, one, output = run(tmp / "full", echo, epochs, widths=["full"])
        say(bool(alone) and one["architecture"] == "EchoExample" and abs(parts(one)[0] - weight) < 0.02, "filter: only Full", output)
        file = tmp / "echo" / "job.json"
        job = json.loads(file.read_text("utf-8"))
        job["training"]["modules"] = {"echo": {"delay": delay - 1}}
        file.write_text(json.dumps(job), "utf-8")
        r = regression.run(exe, "train", tmp / "echo", "--epochs", epochs + 1, timeout=600)
        say(r.returncode == 3 and "another network" in r.stderr, "filter: not on the checkpoint of another one", r.stdout[-300:] + r.stderr)
        parametric = tmp / "parametric"
        parametric.mkdir()
        job = regression.pedal(parametric)
        job["training"].update(MSE, modules=echo)
        (parametric / "job.json").write_text(json.dumps(job), "utf-8")
        r = regression.run(exe, "check", parametric)
        say(r.returncode != 0 and "only for static models" in r.stdout + r.stderr, "filter: not on parametric models", r.stdout + r.stderr)
        if cpu:
            return
        # After an epoch: the longer the training, the more the rounding counts
        for name, settings in (("the processor", {"device": "cpu"}), ("16-bit", {"half": True}), ("a batch split on two", {"device": "test"})):
            same, _, output = run(tmp / name, echo, 1, **settings)
            say(bool(same) and abs(last(same) / found["esr_history"][0]["full"] - 1) < 0.02, f"filter: {name} trains it like the card",
                (same and last(same), found["esr_history"][0]["full"], output[-300:]))


def waveform(exe, say, cpu) -> None:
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

def main() -> int:
    options = sys.argv[2:]
    parts = {"loss": waveform, "conditioner": conditioner, "filter": after_network}
    only = options[options.index("--only") + 1:][:1] if "--only" in options else list(parts)
    if len(sys.argv) < 2 or not only or only[0] not in parts:
        raise SystemExit(__doc__)
    exe, failed, cpu = str(Path(sys.argv[1]).resolve()), 0, "--cpu" in options

    def say(good, name, detail=""):
        nonlocal failed
        failed += not good
        print(f"{'ok  ' if good else 'FAIL'}  {name}" + ("" if good else f"\n{detail}"), flush=True)

    for name in only:
        os.environ["PNAM_GPU"] = "cpu" if cpu else "1"
        parts[name](exe, say, cpu)
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
