# SPDX-FileCopyrightText: 2026 IllusionFpv
"""Bolt's job (job.json, docs/job.md): model, initial weights and checks. No GPU, standard library only.

  python check_job.py PATH/bolt.exe [TEMPLATE.json ...]
  python check_job.py PATH/bolt.exe --new         bolt new: folders of WAVs, ParaNAM datasets and projects
  python check_job.py PATH/bolt.exe --train       a tiny training on the GPU (a few seconds): finish, resume, changed
                                                  validations, changed network, error; two at once, commands; bolt bench.
                                                  Each check is written as it is done, with the seconds since the start
  python check_job.py PATH/bolt.exe --train --short        only the first of those trainings: does it train at all here?
TEMPLATE.json = {"model": model.json, "template": fast-cpu-template.json} from ParaNAM Trainer: the model written by Bolt for
the same controls and the same network must be equal, apart from the weights.
"""

import array
import copy
import csv
import io
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RATE = 48000
RF = 6346


def write_wav(path: Path, samples, rate=RATE, channels=1, times=1) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(array.array("h", [int(max(-1, min(1, v)) * 32000) for v in samples]).tobytes() * times)


def write_float(path: Path, samples) -> None:
    body = struct.pack(f"<{len(samples)}f", *samples)
    path.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(body)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 1, RATE, RATE * 4, 4, 32)
                     + b"data" + struct.pack("<I", len(body)) + body)


def make_job(folder: Path) -> dict:
    """A small, complete job: two controls (one is a switch), three captures of 1.5 s."""
    data = folder / "data"
    data.mkdir(parents=True)
    rng = random.Random(1)
    x = [0.0]
    for _ in range(RATE * 3 // 2 - 1):
        x.append(0.97 * x[-1] + 0.06 * rng.gauss(0, 1))
    write_wav(data / "input.wav", x)
    for name, gain in (("a", 1.0), ("b", 3.0), ("v", 2.0), ("w", 2.5)):
        write_wav(data / f"{name}.wav", [0.5 * math.tanh(gain * v) for v in x])
    write_wav(data / "zero.wav", [0.0] * len(x))
    write_wav(data / "short.wav", x[:5000])
    write_wav(data / "stereo.wav", x, channels=2)
    write_wav(data / "44.wav", x, rate=44100)
    rate = {"start": 0.004, "factor": 0.994, "every": 20.5}
    return {
        "format": "bolt-job", "version": 1,
        "model": {"type": "hyper-a2", "widths": ["lite", "full"], "hypernetwork": {"hidden": [8], "rank": 2}},
        "controls": [{"name": "Gain", "type": "knob", "min": 0, "max": 10, "default": 5},
                     {"name": "Mode", "type": "switch", "positions": ["one", "two", "three"], "default": "two"}],
        "metadata": {"name": "Test"},
        "data": {"folder": "data", "input": "input.wav",
                 "train": [{"file": "a.wav", "controls": {"Gain": 1, "Mode": "one"}},
                           {"file": "b.wav", "controls": {"Gain": 9, "Mode": 2}},
                           {"file": "zero.wav", "controls": {"Gain": 0, "Mode": "one"}, "mute": True}],
                 "validation": [{"file": "v.wav", "controls": {"Gain": 5, "Mode": "two"}, "range": [-0.5, None]}]},
        "training": {"epochs": 2, "batch": 4, "window": 2048, "network_rate": rate, "hypernetwork_rate": dict(rate, start=0.001),
                     "weight_decay": 4e-5, "clip": 1.0,
                     "loss": {"waveform": "dual_file_esr", "pre_emphasis": 0, "raw_weight": 1, "floor_db": 80, "scale": 1,
                              "spectral_weight": 0.0005}}}


def run(exe, *args, timeout=None, env=None):
    """Training on a software driver is slow: with the Mesa of Ubuntu 22.04, minutes instead of seconds."""
    timeout = timeout or (600 if args[:1] == ("train",) else 120)
    try:
        return subprocess.run([exe, *map(str, args)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                              env=dict(os.environ, **(env or {})))
    except subprocess.TimeoutExpired as error:
        progress = Path(args[1], "progress.json") if len(args) > 1 else Path()
        raise SystemExit(f"{' '.join(map(str, args))}: not finished after {timeout} s\n{(error.stdout or b'')[-1000:]!r}\n"
                         + (progress.read_text("utf-8")[-1000:] if progress.is_file() else "no progress.json"))


def watch(exe, folder, view=0, until=b"it/s", size="", images="0", info="0") -> str:
    """The start of what bolt watch draws (it runs until it is closed). The keys are shown only if the input is a terminal: on
    Windows NUL is enough, elsewhere it takes a pseudo-terminal."""
    ends = () if os.name == "nt" else os.openpty()
    p = subprocess.Popen([exe, "watch", str(folder)], stdin=ends[1] if ends else subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env={**os.environ, "PNAM_SCREEN": "1", "PNAM_SIXEL": images, "PNAM_VIEW": str(view), "PNAM_SIZE": size, "PNAM_INFO": info})
    late = []
    timer = threading.Timer(20, lambda: (late.append(True), p.kill()))
    timer.start()
    text = b""
    while until not in text and (more := p.stdout.read1(4096)):
        text += more
    timer.cancel()
    p.kill()
    p.wait()
    for end in ends:
        os.close(end)
    if late and until not in text:
        raise SystemExit(f"bolt watch never showed {until!r} (view {view}, window {size or 'default'}): {text[-300:]!r}")
    return text.decode("utf-8", "replace")


# name, change to the job, words the problem must contain
# What ParaNAM Trainer writes for a volume measured apart from the network
CURVE = {"schema_version": 1, "name": "Volume", "min": 0.0, "max": 10.0, "default": 5.0, "index": 0, "reference": 10.0, "interpolation": "pchip",
         "points": [[0.0, 0.0], [5.0, 0.2], [10.0, 1.0]], "smoothing_ms": 5.0,
         "segments": [{"left": 0.0, "right": 5.0, "coefficients": [0.0, 0.0, 0.04, 0.0]}, {"left": 5.0, "right": 10.0, "coefficients": [0.0, 0.0, 0.16, 0.2]}]}

BROKEN = [
    ("volume: also a control", lambda j: j.update(linear_volume=dict(CURVE, name="Gain")), ["linear_volume", "Gain"]),
    ("volume: unknown key", lambda j: j.update(linear_volume=dict(CURVE, curve=1)), ["linear_volume", "curve"]),
    ("volume: other version", lambda j: j.update(linear_volume=dict(CURVE, schema_version=2)), ["schema_version"]),
    ("volume: points not up to the maximum", lambda j: j.update(linear_volume=dict(CURVE, max=11.0)), ["linear_volume.points"]),
    ("volume: points not growing", lambda j: j.update(linear_volume=dict(CURVE, points=[[0, 0], [0, 0.2], [10, 1]])), ["linear_volume.points"]),
    ("volume: missing segment", lambda j: j.update(linear_volume=dict(CURVE, segments=CURVE["segments"][:1])), ["linear_volume.segments"]),
    ("unknown key", lambda j: j["training"].update(snr_weight=1), ["training", "snr_weight"]),
    ("unknown key in the network", lambda j: j["model"]["hypernetwork"].update(mode="full"), ["mode"]),
    ("version", lambda j: j.update(version=2), ["version"]),
    ("format", lambda j: j.update(format="other"), ["format"]),
    ("missing entry", lambda j: j["training"].pop("epochs"), ["missing", "epochs"]),
    ("zero epochs", lambda j: j["training"].update(epochs=0), ["epochs"]),
    ("batch not an integer", lambda j: j["training"].update(batch=4.5), ["batch", "integer"]),
    ("number as text", lambda j: j["training"].update(batch="4"), ["batch"]),
    ("unknown loss", lambda j: j["training"].update(loss={"waveform": "esr", "spectral_weight": 0}), ["esr"]),
    ("weight of the silent captures", lambda j: j["training"]["loss"].update(mute_weight=101), ["mute_weight", "between 0 and 100"]),
    ("module, value too high", lambda j: j["training"].update(modules={"rms_level": {"weight": 2}}), ["modules.rms_level.weight", "between 0 and 1"]),
    ("module, value not a number", lambda j: j["training"].update(modules={"rms_level": {"minimum": "-58"}}), ["modules.rms_level.minimum"]),
    ("module, unknown option", lambda j: j["training"].update(modules={"rms_level": {"wait": 0.1}}), ["modules.rms_level", "wait"]),
    ("module that is not there", lambda j: j["training"].update(modules={"rms_levels": {}}), ["no module", "rms_levels", "it has: "]),
    ("module, not an object", lambda j: j["training"].update(modules={"rms_level": 0.1}), ["modules.rms_level", "object"]),
    ("modules, not an object", lambda j: j["training"].update(modules=["rms_level"]), ["training.modules", "object"]),
    ("mse with dual_file_esr parameters", lambda j: j["training"]["loss"].update(waveform="mse"), ["pre_emphasis"]),
    ("short window with the spectral loss", lambda j: j["training"].update(window=1024), ["window"]),
    ("activation", lambda j: j["model"].update(activation="Tanh"), ["model.activation", "Fasttanh"]),
    ("width", lambda j: j["model"].update(widths=["nano"]), ["widths"]),
    ("empty widths", lambda j: j["model"].update(widths=[]), ["widths"]),
    ("min and max", lambda j: j["controls"][0].update(min=10), ["Gain", "min"]),
    ("default out of range", lambda j: j["controls"][0].update(default=11), ["Gain", "default"]),
    ("switch default", lambda j: j["controls"][1].update(default="six"), ["Mode", "six"]),
    ("duplicate name", lambda j: j["controls"][1].update(name="Gain"), ["duplicate"]),
    ("control type", lambda j: j["controls"][0].update(type="slider"), ["slider"]),
    ("missing control", lambda j: j["data"]["train"][0]["controls"].pop("Gain"), ["train[0]", "Gain"]),
    ("extra control", lambda j: j["data"]["train"][1]["controls"].update(Tone=1), ["train[1]", "Tone"]),
    ("control out of range", lambda j: j["data"]["train"][0]["controls"].update(Gain=12), ["train[0]", "Gain"]),
    ("unknown position", lambda j: j["data"]["train"][0]["controls"].update(Mode=3), ["Mode", "3"]),
    ("mute in the validations", lambda j: j["data"]["validation"][0].update(mute=True), ["validation[0]", "mute"]),
    ("no validations", lambda j: j["data"].update(validation=[]), ["validation"]),
    ("all validations silent", lambda j: j["data"]["validation"][0].update(file="zero.wav"), ["validation", "silent"]),
    ("short validation", lambda j: j["data"]["validation"][0].update(range=[-0.1, None]), ["validation[0]", "receptive field"]),
    ("short capture", lambda j: j["data"].update(train_range=[0, 0.25]), ["train[0]", "short"]),
    ("different lengths", lambda j: j["data"]["train"][0].update(file="short.wav"), ["train[0]", "length"]),
    ("stereo", lambda j: j["data"]["train"][0].update(file="stereo.wav"), ["mono"]),
    ("sample rate", lambda j: j["data"]["train"][0].update(file="44.wav"), ["44100"]),
    ("missing file", lambda j: j["data"]["train"][0].update(file="nowhere.wav"), ["nowhere.wav"]),
    ("missing folder", lambda j: j["data"].update(folder="elsewhere"), ["elsewhere"]),
    ("missing initial weights", lambda j: j["training"].update(initial_weights="weights.f32"), ["weights.f32"]),
    ("data not an object", lambda j: j.update(data=[]), ["data"]),
    ("training not an object", lambda j: j.update(training=3), ["training"]),
    ("controls not a list", lambda j: j.update(controls={}), ["controls"]),
]


class Tests:
    def __init__(self, live=False):
        self.failed = 0
        self.count = 0
        self.start = time.monotonic() if live else None

    def __call__(self, name, good, detail=""):
        self.count += 1
        if not good:
            self.failed += 1
            print(f"FAIL  {name} {detail}")
        if self.start is not None:
            print(f"{time.monotonic() - self.start:6.0f} s  {name}", flush=True)
        return good


def differences(a, b, where=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in sorted({*a, *b}) for x in ([f"{where}.{k}"] if (k in a) != (k in b) else differences(a[k], b[k], f"{where}.{k}"))]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in differences(u, v, f"{where}[{i}]")]
    return [] if a == b else [f"{where}: {str(a)[:50]} / {str(b)[:50]}"]


def from_paranam(model: dict, base: dict) -> dict:
    """Bolt's job with the network and the controls of a model.json."""
    job, config = copy.deepcopy(base), model["net"]["config"]
    hyper = config["hypernet"]
    controls = []
    for p in config["params"]:
        c = {"name": p["name"], "default": p["default"]}
        if p.get("type") == "switch":
            c.update(type="switch", positions=p["enum_names"])
        else:
            c.update(type="knob", min=p["min"], max=p["max"], **({"step": p["step"]} if p.get("step") is not None else {}))
        if p.get("index") is not None:
            c["index"] = p["index"]
        controls.append(c)
    job["model"] = {"type": "hyper-a2", "widths": ["lite", "full"], "head_scale": config.get("head_scale", 0.01),
                    "hypernetwork": {"hidden": hyper["hidden_sizes"], "rank": hyper["rank"], "activation": hyper["activation"],
                                     "dilated_convolutions": not hyper.get("selector")}}
    job["controls"], job["metadata"] = controls, model.get("metadata", {})
    values = {c["name"]: c["default"] for c in controls}
    for split in ("train", "validation"):
        for row in job["data"][split]:
            row["controls"] = values
    return job


def check_weights(test, name, template):
    """Initial weights: bounds and spread of each group of base network tensors, last layer at zero, anchor."""
    weights = template["model"]["weights"]
    for sub, shapes in zip(template["model"]["config"]["submodels"], template["shapes"]):
        layer = sub["config"]["layers"][0]
        c, at = layer["channels"], sub["weight_offset"]
        groups = {}

        def take(group, count, fan):
            nonlocal at
            groups.setdefault(group, []).extend(v * math.sqrt(fan) for v in weights[at:at + count])
            at += count

        take("input", c, 1)
        for k in layer["kernel_sizes"]:
            for group, count, fan in (("conv", c * c * k, c * k), ("bias", c, c * k), ("mixer", c, 1), ("1x1", c * c, c), ("bias", c, c)):
                take(group, count, fan)
        take("head", 16 * c, 16 * c)
        take("bias", 1, 16 * c)
        for group, values in groups.items():
            spread = math.sqrt(3 * sum(v * v for v in values) / len(values))
            test(f"{name} {sub['name']} {group}", max(map(abs, values)) <= 1.000001 and abs(spread - 1) < 4 / math.sqrt(len(values)), spread)
        test(f"{name} {sub['name']} scale", abs(weights[at] - 0.01) < 1e-8)
        at += 1
        for i, shape in enumerate(shapes):
            count = math.prod(shape)
            values = weights[at:at + count]
            at += count
            if i >= len(shapes) - 2:
                test(f"{name} {sub['name']} last layer", not any(values))
            else:
                test(f"{name} {sub['name']} layer {i}", 0 < max(map(abs, values)) <= 1.000001 / math.sqrt(shapes[i - i % 2][1]))
        pos = at
        for t in sub["config"]["hypernet"]["delta_map"]:
            if t["mode"] == "full":
                test(f"{name} full anchor", not any(weights[pos:pos + t["numel"]]))
                pos += t["numel"]
                continue
            r, out, rest = t["rank"], t["out_features"], t["rest_features"]
            u, v = weights[pos:pos + out * r], weights[pos + out * r:pos + r * (out + rest)]
            pos += r * (out + rest)
            good = all(any(u[k::r]) == (k % 2 == 0) and any(v[k * rest:(k + 1) * rest]) == (k % 2 == 1) for k in range(r))
            test(f"{name} alternating anchor {t['name']}", good)
        anchor = [v for v in weights[at:pos] if v]
        spread = math.sqrt(sum(v * v for v in anchor) / len(anchor))
        test(f"{name} anchor spread", abs(spread / 0.01 - 1) < 4 / math.sqrt(2 * len(anchor)), spread)
        test(f"{name} weight count", pos == sub["weight_offset"] + sub["weight_count"])


# What ParaNAM Trainer (PyTorch) finds for the model and the captures of evaluating(): out, target, ESR, difference in level, ESR by band
EXPECTED = {
    "full": [
        [28.91, -18.85, 59812.5, 47.76, 281211, 38.2509, 50.9712, 68.026],
        [29.36, -11.58, 12438, 40.94, 60020.4, 24.8268, 10.8727, 15.4293],
        [29.06, -240, None, None, None, None, None, None],
        [29.7, -13.61, 21426.4, 43.31, 95413.2, 14.1592, 15.8066, 21.6103],
        [28.93, -18.47, 54978.5, 47.4, 254657, 72.1942, 30.1111, 45.098]],
    "lite": [
        [-5.64, -18.85, 22.3384, 13.21, 99.4708, 1.41316, 2.40464, 1.69874],
        [2.62, -11.58, 27.6098, 14.2, 128.879, 1.11772, 1.28206, 1.00301],
        [-5.25, -240, None, None, None, None, None, None],
        [2.59, -13.61, 42.7977, 16.2, 185.5, 1.3404, 1.34663, 1.07184],
        [1.4, -18.47, 98.5867, 19.87, 451.788, 1.29037, 1.81632, 1.69712]]}


def evaluating(exe, test, folder: Path, keep=None) -> None:
    """bolt eval: the numbers of PyTorch, from Bolt's job and from ParaNAM's data.json."""
    job = make_job(folder)
    job["data"]["train_range"] = [0.2, -0.3]
    job["data"]["validation"].append({"file": "w.wav", "controls": {"Gain": 7.5, "Mode": "three"}, "delay": 3, "input_gain_db": -2, "output_scale": 0.5})
    file = folder / "job.json"
    file.write_text(json.dumps(job), "utf-8")
    run(exe, "train", file, "--model", folder / "model.json")
    rng = random.Random(3)
    count = len(json.loads((folder / "model.json").read_text("utf-8"))["model"]["weights"])
    (folder / "weights.f32").write_bytes(array.array("f", [rng.uniform(-0.3, 0.3) for _ in range(count)]).tobytes())
    job["training"]["initial_weights"] = "weights.f32"
    file.write_text(json.dumps(job), "utf-8")
    run(exe, "train", file, "--model", folder / "model.json")
    payload = json.loads((folder / "model.json").read_text("utf-8"))["model"]
    model = folder / "test.pnam"
    model.write_text(json.dumps(payload), "utf-8")

    def row(item, split):
        start, stop = item.get("range", job["data"].get(split + "_range", [None, None]))
        return {"y_path": item["file"], "params": item["controls"], "start_seconds": start, "stop_seconds": stop, "ny": None, "delay": item.get("delay", 0),
                "input_gain": item.get("input_gain_db", 0), "y_scale": item.get("output_scale", 1)}

    data = folder / "data"
    (data / "data.json").write_text(json.dumps({"type": "parametric", "allow_variable_validation_lengths": True, "common": {"x_path": "input.wav", "delay": 0, "require_input_pre_silence": None},
                                                **{s: [row(i, s) for i in job["data"][s]] for s in ("train", "validation")}}), "utf-8")
    (data / "learning.json").write_text(json.dumps({"synthetic_mute_train_indices": [2]}), "utf-8")

    def table(size, source, *options):
        r = run(exe, "eval", model, source, "--csv", folder / "eval.csv", "--size", size, *options)
        return r, (folder / "eval.csv").read_bytes() if r.returncode == 0 else r.stderr.encode()

    for size in ("full", "lite"):
        r, text = table(size, folder, "--all")
        test(f"eval {size}", r.returncode == 0, r.stderr)
        test(f"eval {size}: same from data.json", table(size, data, "--all")[1] == text)
        test(f"eval {size}: same with one thread", table(size, folder, "--all", "--threads", 1)[1] == text)
        rows = list(csv.DictReader(io.StringIO(text.decode("utf-8"), newline="")))
        test(f"eval {size}: captures", [(x["split"], x["i"], x["file"], x["Mode"], x["mute"]) for x in rows] == [
            ("train", "0", "a.wav", "one", "False"), ("train", "1", "b.wav", "2", "False"), ("train", "2", "zero.wav", "one", "True"),
            ("validation", "0", "v.wav", "two", "False"), ("validation", "1", "w.wav", "three", "False")], rows)
        test(f"eval {size}: progress", len(re.findall(r"^(?:train|validation) +\d+ esr=", r.stdout, re.M)) == 5, r.stdout)
        for x, expected in zip(rows, EXPECTED.get(size, [])):
            values = [float(v) if v else None for v in list(x.values())[6:]]
            close = [a == b if a is None or b is None else abs(a - b) <= (0.011 if i in (0, 1, 3) else 1e-3 * abs(b))
                     for i, (a, b) in enumerate(zip(values, expected))]
            test(f"eval {size}: {x['file']} like PyTorch", len(values) == len(expected) and all(close), (values, expected))
    r, text = table("full", folder)
    test("eval: only the validations", text.count(b"\r\n") == 3 and b"train" not in text, text)
    r = subprocess.run([str(Path(exe).resolve()), "eval", str(model.resolve()), str(folder.resolve()), "--csv", "bare.csv", "--size", "full"],
                       cwd=folder, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    test("eval: --csv without a folder", r.returncode == 0 and (folder / "bare.csv").is_file() and (folder / "bare.csv").read_bytes() == text, r.stderr)
    one = copy.deepcopy(payload)
    one["config"]["submodels"] = one["config"]["submodels"][:1]
    model.write_text(json.dumps(one), "utf-8")
    r, text = table("full", folder)
    test("eval: network not in the model", r.returncode == 1 and b"no full network" in text, text)
    test("eval: not a .pnam", run(exe, "eval", data / "a.wav", folder).returncode == 1)
    test("eval: wrong command", run(exe, "eval", model).returncode == 2 and run(exe, "eval", model, folder, "--size", "half").returncode == 2)
    model.write_text(json.dumps(payload), "utf-8")
    stability(exe, test, folder, payload)
    inspecting(exe, test, folder, payload)


# Highest output of the Full and of the Lite of evaluating() on each input of bolt stability, over all its positions, from PyTorch
PEAKS = {"full": [47.2534, 53.1667, 44.2255, 46.1962, 50.7152, 56.447, 46.3767, 58.1304, 50.7954],
         "lite": [2.38522, 3.06941, 2.11308, 2.3131, 2.96782, 3.92675, 2.34183, 3.61972, 3.24741]}


def stability(exe, test, folder: Path, payload: dict) -> None:
    """bolt stability: the peaks of PyTorch, and the verdict."""
    report = folder / "stability.json"

    def check(model: dict, *options):
        (folder / "s.pnam").write_text(json.dumps(model), "utf-8")
        r = run(exe, "stability", folder / "s.pnam", "--input", folder / "data" / "input.wav", "--json", report, *options)
        return r, json.loads(report.read_text("utf-8")) if r.returncode == 0 else {}

    lite = copy.deepcopy(payload)
    lite["config"]["submodels"] = lite["config"]["submodels"][:1]
    for size, model in (("full", payload), ("lite", lite)):
        r, answer = check(model)
        test(f"stability {size}", r.returncode == 0 and "UNSTABLE" in r.stdout and answer["stable"] is False, r.stderr or r.stdout[-300:])
        rows = [list(p["controls"].values()) for p in answer.get("positions", [])]
        test(f"stability {size}: positions", len(rows) == 1 + 2 * 3 + 40 == answer["tested"] and rows[0] == [5, 1]
             and all([g, m] in rows[1:7] for g in (0, 10) for m in (0, 1, 2)), rows[:8])
        found = [x["peak"] for x in answer.get("inputs", [])]
        test(f"stability {size}: peaks like PyTorch", len(found) == len(PEAKS[size])
             and all(abs(a - b) <= 1e-3 * b for a, b in zip(found, PEAKS[size])), found)
        test(f"stability {size}: summary", answer.get("peak") == max(found) and answer["unstable"] == sum(max(p["peaks"]) > 2 for p in answer["positions"]))
    test("stability: same with two threads", check(lite, "--threads", 2)[1] == answer)
    quiet = copy.deepcopy(lite)
    quiet["weights"] = [v / 100 for v in lite["weights"]]
    r, answer = check(quiet)
    test("stability: a stable model", answer.get("stable") is True and answer["unstable"] == 0 and "\nstable: peak" in r.stdout, r.stdout[-300:])
    huge = copy.deepcopy(lite)
    huge["weights"] = [v * 1e6 for v in lite["weights"]]
    r, answer = check(huge)
    test("stability: output not finite", answer.get("stable") is False and answer["peak"] is None and "not finite" in r.stdout, r.stdout[-300:])
    test("stability: wrong command", run(exe, "stability").returncode == 2 and run(exe, "stability", folder / "s.pnam", "--what", "1").returncode == 2)
    test("stability: not a .pnam", run(exe, "stability", folder / "data" / "a.wav").returncode == 1)


# The Full of evaluating() in PyTorch, on the same positions: 99% and 99.9% directions, still neurons and first share of the hidden
# layer; the same of the changes of the weights; polynomials; size against the base; smoothness of Gain. And loudness and gain, Lite and Full
HYPERNETWORK = [4, 5, 1, 0.6581, 4, 6, 0.66786, 0.211257, 0.218361, 0.219266, 0.16747, 0.72298, 1.03, 3]
LOUDNESS = [-32.737663, 0.007452, -14.484394, 0.04293]


def inspecting(exe, test, folder: Path, payload: dict) -> None:
    """bolt hypernetwork and bolt loudness: the numbers of PyTorch."""
    def close(found, expected, tolerance):
        return expected is None or len(found) == len(expected) and all(abs(a - b) <= tolerance for a, b in zip(found, expected))

    report = folder / "hypernetwork.json"
    r = run(exe, "hypernetwork", folder / "test.pnam", folder, "--json", report)
    answer = json.loads(report.read_text("utf-8")) if r.returncode == 0 else {}
    test("hypernetwork", r.returncode == 0 and answer["controls"] == ["Gain", "Mode"] and answer["points"] == 256
         and answer["hypernetwork"]["hidden"] == [8] and answer["hypernetwork"]["rank"] == 2, r.stderr)
    layer, all_, gain = answer["layers"][0], answer["corrections"], answer["smoothness"]["Gain"]
    numbers = [layer["c99"], layer["c999"], layer["still_neurons"], layer["shares"][0], all_["c99"], all_["c999"], all_["shares"][0],
               *answer["explained"].values(), *answer["size"].values(), gain["ratio"], gain["stretches"]]
    test("hypernetwork: like PyTorch", close(numbers, HYPERNETWORK, 2e-3), (numbers, HYPERNETWORK))
    run(exe, "hypernetwork", folder / "test.pnam", folder / "data", "--json", report)
    test("hypernetwork: same from data.json", json.loads(report.read_text("utf-8")) == answer)
    test("hypernetwork: wrong command", run(exe, "hypernetwork", folder / "test.pnam").returncode == 2
         and run(exe, "hypernetwork", folder / "test.pnam", folder, "--points", "x").returncode == 2)

    out = folder / "loudness"
    r = run(exe, "loudness", folder / "test.pnam", "--out", out)
    test("loudness", r.returncode == 0, r.stderr)
    written = json.loads((out / "test.pnam").read_text("utf-8"))
    levels = [s["metadata"] for s in written["config"]["submodels"]]
    numbers = [x for m in levels for x in (m["loudness"], m["gain"])]
    test("loudness: like PyTorch", close(numbers, LOUDNESS, 2e-3), (numbers, LOUDNESS))
    test("loudness: the Full's in the file", {k: written["metadata"][k] for k in ("loudness", "gain")} == levels[1], written["metadata"])
    for model in (written, before := copy.deepcopy(payload)):
        for place in (model["metadata"], *(s.setdefault("metadata", {}) for s in model["config"]["submodels"])):
            place.pop("loudness", None)
            place.pop("gain", None)
    test("loudness: nothing else changes", written == before, differences(before, written)[:5])
    r = run(exe, "loudness", folder / "test.pnam", "--out", folder)
    test("loudness: never on the original", r.returncode == 1 and json.loads((folder / "test.pnam").read_text("utf-8")) == payload, r.stderr)
    test("loudness: wrong command", run(exe, "loudness").returncode == 2)


def make_static(folder: Path) -> dict:
    """The same captures, one of them as a static job."""
    job = make_job(folder)
    del job["controls"]
    job["model"] = {"type": "a2", "widths": ["lite", "full"], "head_scale": 0.02}
    job["data"].update(train=[{"file": "a.wav"}], validation=[{"file": "a.wav", "range": [-0.5, None]}])
    job["training"].pop("hypernetwork_rate")
    job["training"].update(weight_decay=3.17e-7, clip=None, loss={"waveform": "mse", "spectral_weight": 0.0005})
    return job


BROKEN_STATIC = [
    ("two captures", lambda j: j["data"]["train"].append({"file": "b.wav"}), ["data.train", "one capture"]),
    ("controls", lambda j: j.update(controls=[]), ["unknown key", "controls"]),
    ("settings of a capture", lambda j: j["data"]["train"][0].update(controls={}), ["train[0]", "controls"]),
    ("hypernetwork", lambda j: j["model"].update(hypernetwork={"hidden": [8], "rank": 2}), ["hypernetwork"]),
    ("rate of the hypernetwork", lambda j: j["training"].update(hypernetwork_rate={"start": 0.001}), ["hypernetwork_rate"]),
    ("other loss", lambda j: j["training"]["loss"].update(waveform="dual_file_esr"), ["training.loss", "dual_file_esr"]),
    ("weighed by level", lambda j: j["training"]["loss"].update(level_exponent=1), ["level_exponent"]),
    ("module for parametric models", lambda j: j["training"].update(modules={"rms_level": {}}), ["rms_level", "parametric"]),
    ("Linear Volume", lambda j: j.update(linear_volume=CURVE), ["linear_volume"]),
    ("silent validation", lambda j: j["data"]["validation"][0].update(file="zero.wav"), ["silent"]),
    ("short window with the spectral loss", lambda j: j["training"].update(window=1024), ["window"]),
    ("initial weights of another size", lambda j: j["training"].update(initial_weights="job.json"), ["14017"]),
    ("unknown type", lambda j: j["model"].update(type="a3"), ["a3"]),
]


def static(exe, test, folder: Path) -> None:
    """Static models (.nam): the job, the structure, and the commands that read a finished one."""
    good, file = make_static(folder), folder / "job.json"

    def model(job, *args):
        file.write_text(json.dumps(job), "utf-8")
        r = run(exe, "train", file, "--model", folder / "written.json", *args)
        return json.loads((folder / "written.json").read_text("utf-8"))["model"] if r.returncode == 0 else {"error": r.stderr}

    file.write_text(json.dumps(good), "utf-8")
    r = run(exe, "check", folder)
    test("static: good job", r.returncode == 0, r.stdout + r.stderr)
    for name, change, words in BROKEN_STATIC:
        job = copy.deepcopy(good)
        change(job)
        file.write_text(json.dumps(job), "utf-8")
        r = run(exe, "check", folder, "--json")
        test(f"static: {name}", r.returncode == 3 and all(w in " ".join(json.loads(r.stdout)["problems"]) for w in words), r.stdout + r.stderr)
    file.write_text(json.dumps(good), "utf-8")
    test("static: watch", "it/s" in watch(exe, folder))
    for view, words in ((1, "WEIGHTS Full"), (2, "WEIGHTS Full"), (3, "distortion"), (4, "distortion")):    # 4: there is no net view
        text = watch(exe, folder, view, words.encode())
        test(f"static: watch, view {view}", words in text and " sound " in text and " net " not in text, text[-600:])
    test("static: watch, volume not known yet", "volume" not in watch(exe, folder, 3, b"distortion"))

    first = model(good)
    children = [s["model"] for s in first["config"]["submodels"]] if "config" in first else []
    test("static: structure", first.get("architecture") == "SlimmableContainer" and [s["max_value"] for s in first["config"]["submodels"]] == [0.5, 1]
         and [(m["architecture"], len(m["weights"]), m["config"]["head_scale"]) for m in children] == [("WaveNet", 1871, 0.02), ("WaveNet", 12146, 0.02)], first.get("error"))
    test("static: same seed, same weights", model(good) == first)
    test("static: spread of the weights", all(0.9 < math.sqrt(3 * 16 * c * sum(v * v for v in m["weights"][-16 * c - 2:-2]) / (16 * c)) < 1.1
                                             for c, m in zip((3, 8), children)) or children == [])
    values = array.array("f", [i / 14017 for i in range(14017)])
    (folder / "weights.f32").write_bytes(values.tobytes())
    given = model(dict(good, training=dict(good["training"], initial_weights="weights.f32")))
    test("static: initial weights from a file", [v for s in given["config"]["submodels"] for v in s["model"]["weights"]] == list(values))

    # A new .pnam still has corrections at zero: a .nam with its base weights must sound the same
    other = folder / "parametric"
    file, folder = other / "job.json", other
    pnam = model(make_job(other))
    nam = copy.deepcopy(first)
    for i, (sub, own) in enumerate(zip(pnam["config"]["submodels"], nam["config"]["submodels"])):
        own["model"]["weights"] = pnam["weights"][sub["weight_offset"]:sub["weight_offset"] + sub["base_weight_count"]]
    (other / "m.pnam").write_text(json.dumps(pnam), "utf-8")
    (other / "m.nam").write_text(json.dumps(nam), "utf-8")
    (other / "lite.nam").write_text(json.dumps(nam["config"]["submodels"][0]["model"]), "utf-8")

    def measured(name, *args):
        r = run(exe, "eval", other / name, other, "--all", "--csv", other / "e.csv", *args)
        return (other / "e.csv").read_text("utf-8") if r.returncode == 0 else r.stderr

    for size in ("full", "lite"):
        test(f"static: eval {size}", measured("m.nam", "--size", size) == measured("m.pnam", "--size", size))
    test("static: eval of a single network", measured("lite.nam") == measured("m.pnam", "--size", "lite"))

    def levels(name):
        r = run(exe, "loudness", other / name, "--out", other / "out")
        found = json.loads((other / "out" / name).read_text("utf-8")) if r.returncode == 0 else {"error": r.stderr}
        places = [found["metadata"], *(s.get("model", s)["metadata"] for s in found["config"].get("submodels", []))] if "config" in found else [r.stderr]
        return [(p["loudness"], p["gain"]) for p in places]

    ours = levels("m.nam")
    test("static: loudness", ours == levels("m.pnam") and len(ours) == 3 and ours[0] == ours[2], ours)
    test("static: loudness of a single network", levels("lite.nam") == ours[1:2])
    r = run(exe, "stability", other / "m.nam", "--json", other / "s.json")
    test("static: stability", r.returncode == 0 and json.loads((other / "s.json").read_text("utf-8"))["tested"] == 1, r.stderr)
    r = run(exe, "hypernetwork", other / "m.nam", other)
    test("static: no hypernetwork", r.returncode == 1 and "static" in r.stderr, r.stderr)
    (other / "lstm.nam").write_text(json.dumps({"architecture": "LSTM", "config": {}, "weights": []}), "utf-8")
    (other / "old.nam").write_text(json.dumps({"architecture": "WaveNet", "config": {"layers": [{"channels": 16}, {"channels": 8}]}, "weights": []}), "utf-8")
    for name in ("lstm.nam", "old.nam"):
        r = run(exe, "eval", other / name, other)
        test(f"static: {name} refused", r.returncode == 1 and "A2" in r.stderr, r.stderr)


# Settings of a ParaNAM Trainer job that Bolt must refuse: where they are written, the value, the word in the message
REFUSED = [
    ("preferences.advanced_training.a2_activation", "Fasttanh", "a2_activation"),
    ("model.net.config.activation", "Fasttanh", "a2_activation"),
    ("template.config.submodels", [{"model": {"config": {"layers": [{"activation": [{"type": "Fasttanh"}]}]}}}], "a2_activation"),
    ("preferences.advanced_training.trainable_ir_taps", 512, "trainable_ir_taps"),
    ("model.net.config.trainable_ir_taps", 512, "trainable_ir_taps"),
    ("learning.synthetic_mute_loss_weight", 101, "synthetic_mute_loss_weight"),
    ("preferences.advanced_training.optimizer", "SGD", "only Adam"),
    ("model.optimizer", {"class": "RMSprop"}, "only Adam"),
    ("preferences.advanced_training.checkpoint_method", "newest", "checkpoint_method"),
    ("preferences.advanced_training.checkpoint_alpha", 1.5, "checkpoint_alpha"),
    ("preferences.advanced_training.train_esr_every", 0, "train_esr_every"),
    ("learning.snr_weighted_loss_normalization", True, "snr_weighted_loss_normalization"),
    ("learning.bolt_modules", {"nothing": {}}, "no module"),
    ("learning.bolt_modules", {"rms_level": {"weight": 9}}, "bolt_modules.rms_level.weight"),
]


def refusing(exe, test, folder: Path) -> None:
    """Nothing is left out in silence. The job has no network: what matters is what check says first."""
    folder.mkdir()
    good = {"learning": {"trainer": {"deterministic": False}, "waveform_loss": "mse"},
            "model": {"loss": {"mrstft_weight": 0.0005, "training_recipe": "a2"}, "check_nonfinite_gradients": False,
                      "net": {"config": {"activation": "LeakyReLU", "hypernet": {"activation": "ReLU"}}}},
            "preferences": {"advanced_training": {"a2_activation": "LeakyReLU", "trainable_ir_taps": 0, "branch_loss_reduction": "sum",
                                                  "check_nonfinite_gradients": False, "deterministic_training": False,
                                                  "mrstft_floor_dbfs": -300.0, "mrstft_spectral_convergence": True}},
            "template": {"architecture": "ParametricSlimmableContainer", "config": {"submodels": [
                {"model": {"config": {"layers": [{"activation": [{"type": "LeakyReLU", "negative_slope": 0.01}, "LeakyReLU"]}]}}}]}}}

    def said(changes):
        job = copy.deepcopy(good)
        for path, value in changes:
            *parents, last = path.split(".")
            at = job
            for key in parents:
                at = at[key]
            at[last] = value
        (folder / "fast-cpu-template.json").write_text(json.dumps({"model": job.pop("template"), "layout": [], "shapes": []}), "utf-8")
        (folder / "spec.json").write_text(json.dumps(job), "utf-8")
        r = run(exe, "check", folder)
        return r.returncode, r.stdout + r.stderr

    words = {word for _, _, word in REFUSED}
    code, text = said([])
    test("ParaNAM job: the defaults are not refused", code != 0 and not any(w in text for w in words), text)
    for path, value, word in REFUSED:
        code, text = said([(path, value)])
        test(f"ParaNAM job: {path} = {value} refused", code == 3 and "not supported" in text and word in text, text)
    everywhere = [(path, json.loads(json.dumps(value))) for path, value, word in REFUSED if word == "a2_activation"]    # one alone disagrees with the others
    code, text = said(everywhere)
    test("ParaNAM job: Fasttanh in the whole job", len(everywhere) == 3 and "a2_activation" not in text, text)
    code, text = said([(path, json.loads(json.dumps(value).replace("Fasttanh", "Tanh"))) for path, value in everywhere])
    test("ParaNAM job: another activation refused", code == 3 and "a2_activation" in text, text)
    code, text = said([("model.check_nonfinite_gradients", True)])
    test("ParaNAM job: the gradient check is always there", "nonfinite" not in text, text)
    code, text = said([("learning.waveform_loss", "dual_file_esr_level"), ("learning.rms_level_weight", 9)])
    test("ParaNAM job: dual_file_esr_level is the module rms_level", code == 3 and "rms_level.weight" in text, text)
    code, text = said([REFUSED[0][:2], next(r[:2] for r in REFUSED if r[0].endswith("trainable_ir_taps"))])
    test("ParaNAM job: all of them in one go", "a2_activation" in text and "trainable_ir_taps" in text, text)


def reading(exe, templates) -> Tests:
    test = Tests()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "jòb"
        good = make_job(folder)
        file = folder / "job.json"

        def check(job):
            file.write_text(json.dumps(job), "utf-8")
            r = run(exe, "check", folder, "--json")
            return r, json.loads(r.stdout) if r.stdout.startswith("{") else {"ok": None, "problems": [r.stderr]}

        def model(job, name="written.json"):
            file.write_text(json.dumps(job), "utf-8")
            r = run(exe, "train", file, "--model", folder / name)
            return json.loads((folder / name).read_text("utf-8")) if r.returncode == 0 else {"error": r.stderr}

        r, answer = check(good)
        test("good job", r.returncode == 0 and answer["ok"], answer)
        test("data folder from the command", run(exe, "check", folder, "--data", folder / "data").returncode == 0)
        for name, change, words in BROKEN:
            job = copy.deepcopy(good)
            change(job)
            r, answer = check(job)
            text = " ".join(answer["problems"])
            test(name, r.returncode == 3 and answer["ok"] is False and all(w in text for w in words), answer)
        both = copy.deepcopy(good)
        both["training"]["batch"], both["controls"][0]["min"], both["model"]["widths"] = 0, 10, []
        test("all problems collected", len(check(both)[1]["problems"]) >= 3)
        file.write_text("{ not json", "utf-8")
        test("broken json", run(exe, "check", folder).returncode == 3)
        for args in ((), ("train",), ("check", folder, "--epochs", "3"), ("train", folder, "--epochs", "x"), ("train", folder, "--what", "1"),
                     ("train", folder, "--gpus", "5"), ("train", folder, "--epochs"), ("train", folder, "--device", "tpu"), ("bench", "--device")):
            test(f"wrong command {args[:1]}{args[2:]}", run(exe, *args).returncode == 2)
        r = run(exe, "bench", env={"VK_DRIVER_FILES": "none.json", "VK_ICD_FILENAMES": "none.json", "PNAM_GPU": "1"})    # as without a card
        test("no graphics card", r.returncode == 4 and "--device cpu" in r.stderr, (r.returncode, r.stderr[-300:]))
        file.write_text(json.dumps(dict(good, data=dict(good["data"], folder="gone"))), "utf-8")
        shown = watch(exe, folder)
        test("watch without the WAVs", "opening the job" in shown and "it/s" in shown, shown[-300:])
        # the screen follows the window: boxes at the top if there is space, never wider than the window (74 columns at least)
        for size, boxes in (("120x40", True), ("76x33", True), ("80x24", False), ("400x200", True), ("20x5", False)):
            for view in range(5):
                for images in ("0", "1"):
                    shown = watch(exe, folder, view, b"[i] info", size, images)    # the first drawing
                    shown = re.sub(r"\x1b7.*?(\x1b8|$)", "", shown[shown.find("\x1b[2J"):], flags=re.S)
                    rows = [re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b[78]", "", re.sub(r"\x1b\[(\d+)C", lambda m: " " * int(m[1]), row)) for row in shown.replace("\r", "").split("\n")]
                    width = max(int(size.split("x")[0]) - 1, 74)
                    test(f"watch, window {size}, view {view}, images {images}", ("╭─ speed" in shown) == boxes
                         and max(map(len, rows)) <= width, (max(map(len, rows)), ascii(max(rows, key=len))))
        test("version", re.match(r"Bolt \d+\.\d+\.\d+, job version \d+", run(exe, "--version").stdout) is not None)

        first, again = model(good), model(good, "other.json")
        test("same seed, same weights", first == again and "model" in first, first.get("error"))
        other = copy.deepcopy(good)
        other["training"]["seed"] = 1
        test("other seed, other weights", model(other)["model"]["weights"] != first["model"]["weights"])
        check_weights(test, "test", first)

        count = len(first["model"]["weights"])
        values = array.array("f", [i / count for i in range(count)])
        (folder / "weights.f32").write_bytes(values.tobytes())
        given = copy.deepcopy(good)
        given["training"]["initial_weights"] = "weights.f32"
        test("initial weights from a file", model(given)["model"]["weights"] == list(values))

        evaluating(exe, test, Path(tmp) / "eval")
        static(exe, test, Path(tmp) / "static")
        refusing(exe, test, Path(tmp) / "refused")

        for path in templates:
            source = json.loads(Path(path).read_text("utf-8"))
            ours, theirs = model(from_paranam(source["model"], good)), source["template"]
            name = Path(path).stem
            if "model" not in ours:
                test(name, False, ours)
                continue
            test(f"{name}: number of weights", len(ours["model"]["weights"]) == len(theirs["model"]["weights"]))
            check_weights(test, name, ours)
            for t in (ours, theirs):
                t["model"].pop("weights")
            found = differences(theirs["model"], ours["model"]) + differences(theirs["shapes"], ours["shapes"])
            test(f"{name}: model like ParaNAM", not found, found[:5])
    return test


def making(exe) -> Tests:
    """bolt new: from the names of the WAVs, from a ParaNAM dataset and from a ParaNAM project."""
    test = Tests()
    rng = random.Random(2)
    piece = [0.2 * rng.gauss(0, 1) for _ in range(RATE)]

    def wav(path, gain, seconds=24, rate=RATE):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_wav(path, [gain * v for v in piece], rate, times=seconds)

    def new(folder, *args):
        r = run(exe, "new", folder, *args)
        made = (folder if folder.is_dir() else folder.parent) / "job.json"
        return r, json.loads(made.read_text("utf-8")) if r.returncode == 0 else {}

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "nèw"
        named = root / "My pedal"
        wav(named / "input.wav", 1)
        for name, gain in (("t1_gain-0_mode-fat_mid-cut--3_volts-9", 0), ("t2_gain-2.5_mode-thin_mid-cut-3_volts-9", 0.3),
                           ("t3c_gain-10_mode-fat_mid-cut-0_volts-9", 0.5), ("v1_gain-5_mode-thin_mid-cut-1.5_volts-9", 0.4),
                           ("v2_gain-0_mode-thin_mid-cut-0_volts-9", 0)):
            wav(named / f"{name}.wav", gain)
        r, job = new(named, "--epochs", "7", "--delay", "-5")
        test("new: from the names", r.returncode == 0, r.stderr)
        if job:
            controls = {c["name"]: c for c in job["controls"]}
            test("new: controls", list(controls) == ["Gain", "Mode", "Mid-cut"] and [controls["Gain"][k] for k in ("min", "max", "default")] == [0, 10, 5]
                 and [controls["Mid-cut"][k] for k in ("min", "max")] == [-3, 3] and controls["Mode"]["positions"] == ["fat", "thin"], controls)
            rows = job["data"]["train"]
            test("new: settings", [q["controls"] for q in rows] == [{"Gain": 0, "Mode": "fat", "Mid-cut": -3}, {"Gain": 2.5, "Mode": "thin", "Mid-cut": 3},
                                                                     {"Gain": 10, "Mode": "fat", "Mid-cut": 0}], rows)
            test("new: only the silent one is mute", [q.get("mute", False) for q in rows] == [True, False, False] and "silent capture" in r.stdout, r.stdout)
            test("new: silent validation left out", [q["file"][:2] for q in job["data"]["validation"]] == ["v1"])
            test("new: delay, epochs, name", all(q["delay"] == -5 for q in rows) and job["training"]["epochs"] == 7 and job["metadata"]["name"] == "My pedal", job["metadata"])
            steps = 3 * ((24 * RATE - 19 * RATE - 5 - RF + 1) // 8192 // 16)
            test("new: learning rate", abs(job["training"]["network_rate"]["every"] - 62 * math.sqrt(steps / 62)) < 1e-9, job["training"])
        test("new: the check agrees", run(exe, "check", named).returncode == 0)
        before = (named / "job.json").read_bytes()
        test("new: does not overwrite", new(named)[0].returncode == 3 and (named / "job.json").read_bytes() == before)
        r, job = new(named, "--force")
        test("new: 32-bit, and it says so", bool(job) and not job["training"].get("half_precision") and "add --16bit" in r.stdout, r.stdout + r.stderr)
        r, job = new(named, "--force", "--full-only", "--16bit", "--name", "Other")
        test("new: 16-bit, no hint", "add --16bit" not in r.stdout, r.stdout)
        test("new: options", bool(job) and job["model"]["widths"] == ["full"] and job["training"]["half_precision"] and job["metadata"]["name"] == "Other", r.stderr)

        plain = root / "plain"
        wav(plain / "input.wav", 1)
        for i in range(17):
            wav(plain / f"drive-{i * 0.625:g}.wav", 0.1 + i / 50)
        r, job = new(plain)
        if test("new: without validations", bool(job), r.stderr):
            held = [q["controls"]["Drive"] for q in job["data"]["validation"]]
            test("new: some set aside, not at the ends", len(held) == 2 and all(0 < v < 10 for v in held) and len(job["data"]["train"]) == 15
                 and not {q["file"] for q in job["data"]["train"]} & {q["file"] for q in job["data"]["validation"]}, held)

        one = root / "one"
        wav(one / "input.wav", 1)
        wav(one / "My amp_gain-7.wav", 0.4)
        r, job = new(one, "--epochs", "3", "--delay", "4")
        if test("new: a single capture", bool(job) and "static" in r.stdout, r.stdout + r.stderr):
            row = {"file": "My amp_gain-7.wav", "delay": 4}
            test("new: static, job", job["model"] == {"type": "a2", "widths": ["lite", "full"], "head_scale": 0.01} and "controls" not in job
                 and job["metadata"] == {"name": "My amp_gain-7"} and job["data"]["train_range"] == [10, -9]
                 and job["data"]["validation_range"] == [-9, None] and job["data"]["train"] == job["data"]["validation"] == [row], job)
            steps = (5 * RATE - 4 - RF + 1) // 8192 // 16
            test("new: static, recipe", job["training"]["network_rate"] == {"start": 0.004, "factor": 0.994, "every": steps}
                 and job["training"]["loss"] == {"waveform": "mse", "spectral_weight": 0.0005} and job["training"]["epochs"] == 3, job["training"])
            test("new: static, the check agrees", run(exe, "check", one).returncode == 0)
            test("new: static, not trained on the validation", "same signal as the validation" in r.stdout, r.stdout)
        # an input that does not begin as it ends is used from the start; so is one too short to leave 10 seconds out
        for name, samples, times in (("fresh", [0.5 * v for v in piece] + [v for v in piece] * 23, 1), ("short", piece, 20)):
            wav(root / name / "amp.wav", 0.4, times * len(samples) // RATE)
            write_wav(root / name / "input.wav", samples, RATE, times=times)
            r, job = new(root / name)
            test(f"new: static, {name} input, from the start", bool(job) and job["data"]["train_range"] == [None, -9] and "same signal" not in r.stdout,
                 r.stdout + r.stderr)

        # --set: the recipe from the command line
        r, usual = new(plain, "--force")
        r, job = new(plain, "--force", "--set", "seed=1", "--set", "loss.spectral_weight=0.001", "--set", "clip=null", "--set", "network_rate.start=2e-3")
        wanted = copy.deepcopy(usual.get("training"))
        if test("set: written", bool(job) and bool(usual), r.stderr):
            wanted["seed"], wanted["clip"], wanted["loss"]["spectral_weight"], wanted["network_rate"]["start"] = 1, None, 0.001, 0.002
            test("set: only those values change", job["training"] == wanted and {**job, "training": 0} == {**usual, "training": 0}, job["training"])
            test("set: it says so", "recipe: loss.spectral_weight = 0.001" in r.stdout, r.stdout)
        for folder in plain, one:
            r, job = new(folder, "--force", "--set", "loss.spectral_convergence=false")
            test(f"set: no spectral convergence, {folder.name}", bool(job) and job["training"]["loss"]["spectral_convergence"] is False
                 and run(exe, "check", folder).returncode == 0, r.stderr)
            r, _ = new(folder, "--force", "--set", "loss.spectral_convergence=0")
            test(f"set: spectral convergence is true or false, {folder.name}", r.returncode == 3 and "spectral_convergence" in r.stderr, r.stderr)
        r, job = new(plain, "--force", "--set", "loss.waveform=mse")
        test("set: another loss, without what belonged to the first", bool(job) and job["training"]["loss"] == {"waveform": "mse", "spectral_weight": 0.0005}, r.stderr)
        r, job = new(one, "--force", "--set", "batch=4", "--set", "window=4096")
        test("set: every follows the batch", bool(job) and job["training"]["network_rate"]["every"] == (5 * RATE - RF + 1) // 4096 // 4, r.stderr)
        r, job = new(one, "--force", "--set", "batch=4", "--set", "network_rate.every=10")
        test("set: every, if given, stays", bool(job) and job["training"]["network_rate"]["every"] == 10, r.stderr)
        # --skip-start: the start of the input left out of the training
        r, job = new(one, "--force", "--skip-start", "2.5")
        test("skip start: static", bool(job) and job["data"]["train_range"] == [2.5, -9] and job["data"]["validation_range"] == [-9, None]
             and job["training"]["network_rate"]["every"] == (12.5 * RATE - RF + 1) // 8192 // 16 and "from second 2.5" in r.stdout, r.stdout + r.stderr)
        r, job = new(plain, "--force", "--skip-start", "0")
        test("skip start: parametric, everything", bool(job) and job["data"]["train_range"] == [None, -9]
             and not any("range" in q for q in job["data"]["train"]) and job["data"]["validation"] == usual["data"]["validation"], r.stderr)
        r = run(exe, "new", one, "--force", "--skip-start", "14")
        test("skip start: nothing left to train on", r.returncode == 3, r.stdout + r.stderr)
        for value in ("-1", "ten", "3s", "1e9", "nan", "inf"):
            r = run(exe, "new", one, "--force", "--skip-start", value)
            test(f"skip start: wrong command, {value}", r.returncode == 2 and "--skip-start" in r.stderr, r.stderr)
        r, _ = new(one, "--force")
        before = (one / "job.json").read_bytes()
        for value, words in (("sed=1", ["sed"]), ("los.spectral_weight=1", ["los"]), ("batch=0", ["batch"]), ("batch=four", ["batch"]), ("batch=-4", ["batch"]),
                             ("seed.x=1", ["seed"]), ("hypernetwork_rate.start=1", ["hypernetwork_rate"]), ("loss.waveform=dual_file_esr", ["waveform"])):
            r, _ = new(one, "--force", "--set", value)
            test(f"set: refused, {value}", r.returncode == 3 and all(w in r.stderr for w in words) and (one / "job.json").read_bytes() == before, r.stderr)
        for value, word in (("seed", "name=value"), ("seed=", "name=value"), ("=1", "name=value"), ("loss..x=1", "name=value"), ("epochs=3", "--epochs"),
                            ("half_precision=true", "--16bit")):
            r = run(exe, "new", one, "--force", "--set", value)
            test(f"set: wrong command, {value}", r.returncode == 2 and word in r.stderr, r.stderr)
        # bolt help recipe: the names, defaults and limits it prints are those of the program
        r = run(exe, "help", "recipe")
        rows = re.findall(r"^([a-z_]+(?:\.[a-z_]+)?) {2,}(\S.*?) {2,}(\S.*)$", r.stdout, re.M)
        flat = lambda values, name="": {k: v for key, value in values.items() for k, v in
                                       (flat(value, f"{name}{key}.") if isinstance(value, dict) else {name + key: value}).items()}
        recipe, static = flat(usual["training"]), flat(new(one, "--force")[1]["training"])
        test("help recipe: every value of a job", r.returncode == 0 and set(recipe) - {"epochs", "half_precision"} == {n for n, _, _ in rows} - {"loss.level_exponent", "loss.spectral_convergence"},
             set(recipe) ^ {n for n, _, _ in rows})
        for name, values, default in rows:
            if name.endswith(".every"):
                continue
            said = dict(re.findall(r"(static|parametric): ([^;]+)", default)) or {"static": default, "parametric": default}
            read = lambda text: json.loads(text) if re.match(r"[-\d]|null|true", text) else text
            test(f"help recipe: default of {name}", read(said["parametric"]) == recipe.get(name, name == "loss.spectral_convergence" or 0) and (name not in static or r.stdout.index("\n" + name) > r.stdout.index("Only for parametric") or read(said["static"]) == static[name]),
                 (default, recipe.get(name), static.get(name)))
            limits = re.match(r"([\d.]+) to ([\d.]+)", values)
            if limits:
                accepted = [new(plain, "--force", "--set", f"{name}={v}", *(("--set", "loss.spectral_weight=0") if name == "window" else ()))[0] for v in limits.groups()]
                refused = [new(plain, "--force", "--set", f"{name}={v}")[0] for v in (float(limits[1]) - 1, float(limits[2]) + 1)]
                said_so = lambda r: name.split(".")[-1] + ": must be" in r.stderr
                test(f"help recipe: limits of {name}", not any(map(said_so, accepted)) and all(map(said_so, refused)), [q.stderr for q in accepted + refused])
        # bolt help modules: the same for what the modules declare
        r = run(exe, "help", "modules")
        rows = re.findall(r"^  (modules\.\S+) +([-\d.e]+) to ([-\d.e]+)(?: \S+)? +default (\S+)", r.stdout, re.M)
        test("help modules: there are some", r.returncode == 0 and "modules.rms_level.weight" in [row[0] for row in rows], r.stdout + r.stderr)
        j = run(exe, "help", "modules", "--json")
        listed = json.loads(j.stdout) if j.returncode == 0 else {"modules": []}
        test("help modules --json: the same list", listed.get("version") == 1 and [(f"modules.{m['name']}.{o['name']}", o["min"], o["max"], o["default"])
             for m in listed["modules"] for o in m["options"]] == [(name, *map(float, numbers)) for name, *numbers in rows], j.stdout + j.stderr)
        instead = re.findall(r"^(\w+): .*\(in place of the waveform loss\)", r.stdout, re.M)    # these need a job with the MSE
        after = [m["name"] for m in listed["modules"] if m["after_network"]]    # and these a static one
        for name, low, high, default in rows:
            mse = ("--set", "loss.waveform=mse") if name.split(".")[1] in instead else ()
            pedal = one if name.split(".")[1] in after else plain
            good = [new(pedal, "--force", *mse, "--set", f"{name}={v}")[0] for v in (low, high, default)]
            bad = [new(pedal, "--force", *mse, "--set", f"{name}={v}")[0] for v in (float(low) - 1, float(high) + 1)]
            test(f"help modules: limits of {name}", all(q.returncode == 0 for q in good) and all(q.returncode == 3 and f"{name}: must be" in q.stderr for q in bad),
                 [q.stderr for q in good + bad])
        test("help", run(exe, "help").returncode == 0 and run(exe, "help", "what").returncode == 2 and run(exe, "help", "modules", "--jason").returncode == 2)
        r = run(exe, "train", one, "--set", "seed=1")
        test("set: not on a job that is there", r.returncode == 2 and "job.json" in r.stderr, r.stderr)
        r = run(exe, "train", one, "--skip-start", "1")
        test("skip start: not on a job that is there", r.returncode == 2 and "train_range" in r.stderr, r.stderr)

        # two WAVs in one go: here only what is refused, before the GPU is needed
        pair = root / "pair"
        wav(pair / "input.wav", 1)
        wav(pair / "amp.wav", 0.4)
        wav(pair / "quiet.wav", 0)
        (pair / "taken").mkdir()
        (pair / "taken" / "mine.txt").write_text("x", "utf-8")
        wav(pair / "taken.wav", 0.4)
        for name, words, code, args in (
                ("missing capture", ["not found", "none.wav"], 3, ("input.wav", "none.wav")), ("not a WAV", ["two WAVs"], 3, ("input.wav", "taken")),
                ("the same file", ["same file"], 3, ("input.wav", "input.wav")), ("silent", ["silent"], 3, ("input.wav", "quiet.wav")),
                ("folder of someone else", ["not a Bolt job"], 3, ("input.wav", "taken.wav")),
                ("wrong option", ["--data"], 2, ("input.wav", "amp.wav", "--data", ".")), ("no --force", ["--force"], 2, ("input.wav", "amp.wav", "--force")),
                ("missing value", ["--epochs"], 2, ("input.wav", "amp.wav", "--epochs")), ("three files", ["unknown option"], 2, ("input.wav", "amp.wav", "quiet.wav"))):
            r = run(exe, "train", *(pair / a if a.endswith(".wav") or a == "taken" else a for a in args))
            test(f"two WAVs: {name}", r.returncode == code and all(w in r.stderr for w in words), r.stdout + r.stderr)
        test("two WAVs: nothing left behind", sorted(f.name for f in pair.iterdir()) == ["amp.wav", "input.wav", "quiet.wav", "taken", "taken.wav"]
             and [f.name for f in (pair / "taken").iterdir()] == ["mine.txt"], list(pair.iterdir()))

        def broken(name, words, files, *args):
            folder = root / name
            for file, seconds in files.items():
                wav(folder / file, 0.3, seconds)
            r, _ = new(folder, *args)
            test(f"new: {name}", r.returncode == 3 and all(w in r.stderr for w in words) and not list(folder.glob("job.json*")), r.stderr)

        broken("no input", ["input.wav"], {"gain-1.wav": 24, "gain-2.wav": 24})
        broken("no captures", ["no captures"], {"input.wav": 24})
        broken("name without settings", ["take three.wav"], {"input.wav": 24, "gain-1.wav": 24, "take three.wav": 24})
        broken("other controls", ["gain-2_tone-3.wav"], {"input.wav": 24, "gain-1.wav": 24, "gain-2_tone-3.wav": 24})
        broken("nothing changes", ["ever changes"], {"input.wav": 24, "a_gain-1.wav": 24, "b_gain-1.wav": 24})
        broken("too short", ["too short"], {"input.wav": 20, "gain-1.wav": 20, "gain-2.wav": 20})
        broken("other length", ["different lengths"], {"input.wav": 24, "gain-1.wav": 24, "gain-2.wav": 23})
        silent = root / "silent"
        wav(silent / "input.wav", 1)
        wav(silent / "amp.wav", 0)
        r, _ = new(silent)
        test("new: a silent capture alone", r.returncode == 3 and "silent" in r.stderr and not (silent / "job.json").exists(), r.stderr)
        for args in ((), ("--epochs",), ("--epochs", "0"), ("--delay", "x"), ("--what", "1"), ("--json",)):
            test(f"new: wrong command {args}", run(exe, "new", *([plain] if args else []), *args).returncode == 2)

        # ParaNAM's dataset: validations on their own, shorter input; then the same captures as a project
        audio = root / "paranam" / "audio"
        wav(audio.parent / "input-trunc-with-validation.wav", 1)
        wav(audio.parent / "validation.wav", 1, 7)
        for name, gain, seconds in (("a", 0.2, 24), ("b", 0.5, 24), ("v", 0.3, 7)):
            wav(audio / f"{name}.wav", gain, seconds)
        dataset = {"format": "paranam.capture-dataset", "version": 1, "name": "Amp", "input_signal": "trunc", "output_level_dbu": 38, "metadata": {"modeled_by": "me"},
                   "controls": [{"type": "knob", "name": "Gain", "min": 0, "max": 12, "is_gain": True}, {"type": "switch", "name": "Bright", "positions": ["Off", "On"]}],
                   "captures": [{"split": "train", "params": {"Gain": 1, "Bright": "Off"}, "path": "audio/a.wav", "delay": 9},
                                {"split": "train", "params": {"Gain": 11, "Bright": 1}, "path": "audio/b.wav"},
                                {"split": "validation", "params": {"Gain": 6, "Bright": "On"}, "path": "audio/v.wav"}]}
        file = audio.parent / "amp.json"

        def imported(change=lambda d: None):
            data = copy.deepcopy(dataset)
            change(data)
            file.write_text(json.dumps(data), "utf-8")
            return new(audio.parent, "--force")

        r, job = imported()
        if test("new: dataset", bool(job), r.stderr):
            data = job["data"]
            test("new: dataset, captures", data["input"] == "input-trunc-with-validation.wav" and data["train_range"] == [10, -9]
                 and data["validation_range"] == [None, None] and data["validation"][0]["input"] == "validation.wav"
                 and [q.get("delay") for q in data["train"]] == [9, None], data)
            test("new: dataset, metadata", job["metadata"] == {"name": "Amp", "modeled_by": "me", "output_level_dbu": 38}, job["metadata"])
        for name, change, words in (
                ("version", lambda d: d.update(version=2), ["version 2"]),
                ("unknown key", lambda d: d["captures"][0].update(gain=2), ["captures[0]", "gain"]),
                ("value out of range", lambda d: d["captures"][0]["params"].update(Gain=13), ["Gain"]),
                ("signal not there", lambda d: d.update(input_signal="tts"), ["tts-input-v11.wav"])):
            r, _ = imported(change)
            test(f"new: dataset, {name}", r.returncode == 3 and all(w in r.stderr for w in words), r.stderr)

        project = {"version": 1, "capture_type": "parametric", "name": "Rig", "user_metadata": {"gear_make": "me"}, "input_level_dbu": 12.5,
                   "knobs": [{"type": "knob", "name": "Gain", "min": 0, "max": 12, "step": 0.5, "default": None, "clean_volume": False},
                             {"type": "switch", "name": "Bright", "enum_names": ["Off", "On"], "default": 1}]}
        row = {"ny": 8192, "start_seconds": 0.0, "stop_seconds": None}
        captures = {"type": "parametric", "common": {"delay": 0},
                    "train": [dict(row, x_path="input-trunc-with-validation.wav", y_path="audio/a.wav", delay=9, params={"Gain": 1, "Bright": "Off"}),
                              dict(row, x_path="input-trunc-with-validation.wav", y_path="audio/b.wav", delay=0, y_scale=0.5, params={"Gain": 11, "Bright": "On"},
                                   stop_seconds=-9.4)],
                    "validation": [dict(row, x_path="validation.wav", y_path="audio/v.wav", delay=3, params={"Gain": 6, "Bright": "On"})]}
        (audio.parent / "data.json").write_text(json.dumps(captures), "utf-8")

        def opened(**change):
            (audio.parent / "capture_project.json").write_text(json.dumps({**project, **change}), "utf-8")
            return new(audio.parent, "--force")

        r, job = opened()
        if test("new: project before dataset", bool(job) and "project" in r.stdout, r.stdout + r.stderr):
            a, b = job["data"]["train"]
            test("new: project, captures", a["delay"] == 9 and "range" not in a and b["range"] == [10, -9.4] and b["output_scale"] == 0.5
                 and job["data"]["validation"][0]["delay"] == 3 and job["data"]["validation_range"] == [0, None], job["data"])
            test("new: project, controls", job["controls"][0]["default"] == 6 and job["controls"][0]["step"] == 0.5 and job["controls"][1]["default"] == 1
                 and job["metadata"] == {"name": "Rig", "gear_make": "me", "input_level_dbu": 12.5}, job["controls"])
            test("new: project, no volume", "linear_volume" not in job)
        volume = dict(project["knobs"][0], name="Volume", clean_volume=True)
        r, job = opened(knobs=[project["knobs"][0], volume, project["knobs"][1]], output_gain=CURVE)
        if test("new: project with a Linear Volume", bool(job), r.stderr):
            test("new: project, volume", job["linear_volume"] == dict(CURVE, index=1) and [(c["name"], c["index"]) for c in job["controls"]] == [("Gain", 0), ("Bright", 2)],
                 job["controls"])
        for name, change, words in (("other version", {"version": 2}, ["version 2"]), ("static", {"capture_type": "static"}, ["parametric", "input.wav"]),
                                    ("Linear Volume", {"knobs": [*project["knobs"], volume]}, ["Volume", "without its curve"])):
            r, _ = opened(**change)
            test(f"new: project, {name}", r.returncode == 3 and all(w in r.stderr for w in words), r.stderr)
    return test


def until(condition, what, seconds=300):
    end = time.time() + seconds
    while not (value := condition()):
        if time.time() > end:
            raise SystemExit(f"never happened: {what}")
        time.sleep(0.01)
    return value


def occupied(exe, test, folder, job) -> None:
    """Two trainings of the same job, commands before and during the loading, pause from the keyboard."""
    file, progress, command, lock = (folder / n for n in ("job.json", "progress.json", "command.json", "bolt.lock"))
    file.write_text(json.dumps(dict(job, training=dict(job["training"], epochs=100000))), "utf-8")
    last = {}

    def state():
        try:  # on Windows it cannot be read while it is being replaced
            last.update(json.loads(progress.read_text("utf-8")))
        except (OSError, ValueError):
            pass
        return last

    def order(action):
        (folder / "command.tmp").write_text(json.dumps({"action": action}), "utf-8")
        (folder / "command.tmp").replace(command)

    def start(**how):
        last.clear()
        return subprocess.Popen([exe, "train", str(folder)], **{"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, **how})

    order("stop")  # left over
    lock.touch()  # the same: a file without its process does not count
    p = start()
    try:
        done = state().get("completed_epoch", 0)
        until(lambda: p.poll() is not None or state().get("completed_epoch", 0) > done, "an epoch after an old command")
        test("an old command does not stop it", p.poll() is None and state()["status"] == "running" and state()["version"] == 1, state())
        r = run(exe, "train", folder)
        test("a second training is refused", r.returncode == 1 and "already training" in r.stderr, r.stdout[-300:] + r.stderr)
        done = state()["completed_epoch"]
        until(lambda: p.poll() is not None or state()["completed_epoch"] > done, "an epoch after the refusal")
        test("and the first one goes on", p.poll() is None and state()["status"] == "running" and "error" not in state(), state())
        order("stop")
        test("then it stops", p.wait(300) == 0 and state()["status"] == "stopped" and not lock.exists(), state())
    finally:
        p.kill()
        p.wait()

    p = start()
    try:
        until(lock.exists, "the lock")
        time.sleep(0.05)
        order("stop")
        try:
            code = p.wait(60)
        except subprocess.TimeoutExpired:
            code = None
        test("a command during the loading is not lost", code == 0 and state()["status"] == "stopped", (code, state()))
    finally:
        p.kill()
        p.wait()

    if os.name != "nt":
        keys, terminal = os.openpty()
        p = start(stdin=terminal, env={**os.environ, "PNAM_SCREEN": "1", "PNAM_SIXEL": "0"})
        try:
            done = state().get("completed_epoch", 0)
            until(lambda: state().get("completed_epoch", 0) > done, "an epoch with the screen")
            os.write(keys, b"p")
            until(lambda: state().get("on_hold"), "the pause from the keyboard")
            before, elapsed = progress.stat().st_mtime_ns, state()["elapsed"]
            until(lambda: progress.stat().st_mtime_ns != before, "progress.json written during the pause")
            time.sleep(2)
            test("pause from the keyboard", state()["status"] == "running" and state()["elapsed"] - elapsed < 1, state())
            os.write(keys, b"p")
            until(lambda: state().get("on_hold") is False, "the end of the pause")
            order("stop")
            test("and it goes on", p.wait(300) == 0 and state()["status"] == "stopped", state())
        finally:
            p.kill()
            p.wait()
            os.close(keys), os.close(terminal)

    progress.write_text(json.dumps(dict(state(), status="running", on_hold=True)), "utf-8")
    test("watch: paused from the keyboard", "PAUSED from the keyboard" in watch(exe, folder, until=b"PAUSED from the keyboard"))
    command.unlink(missing_ok=True)


def fasttanh(exe, test) -> None:
    """The other activation of the layers: trained, written in the model, played by bolt eval as during the training."""
    def one(static):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "job"
            job = make_static(folder) if static else make_job(folder)
            job["model"]["activation"], job["training"]["window"] = "Fasttanh", 2048
            (folder / "job.json").write_text(json.dumps(job), "utf-8")
            model, table = folder / ("model.nam" if static else "model.pnam"), folder / "e.csv"
            r = run(exe, "train", folder)
            if r.returncode:
                return False, False, False, r.stdout[-300:] + r.stderr
            payload = json.loads(model.read_text("utf-8"))
            configs = [(sub["model"] if static else sub)["config"] for sub in payload["config"]["submodels"]]
            written = all(c["layers"][0]["activation"] == [{"type": "Fasttanh"}] * 23 for c in configs) and len(configs) == 2

            def esr(changed):
                for c in configs:
                    c["layers"][0]["activation"] = [{"type": "LeakyReLU", "negative_slope": 0.01} if changed else {"type": "Fasttanh"}] * 23
                model.write_text(json.dumps(payload), "utf-8")
                e = run(exe, "eval", model, folder, "--csv", table)
                return float(next(csv.DictReader(io.StringIO(table.read_text("utf-8"))))["esr"]) if e.returncode == 0 else math.nan
            right, wrong = esr(False), esr(True)
            job["model"]["activation"], job["training"]["epochs"] = "LeakyReLU", 3
            (folder / "job.json").write_text(json.dumps(job), "utf-8")
            other = run(exe, "train", folder)
            return written, right != wrong and right > 0 and wrong > 0, other.returncode == 3, (right, wrong, other.stderr[-300:])

    for static in (False, True):
        written, played, refused, detail = one(static)
        kind = "static" if static else "parametric"
        test(f"Fasttanh, {kind}: trained, in the model", written, detail)
        test(f"Fasttanh, {kind}: bolt eval plays it", played, detail)
        test(f"Fasttanh, {kind}: the checkpoint is not for the other activation", refused, detail)


def paranam_job(exe, folder: Path, **options) -> tuple:
    """The made-up job as ParaNAM Trainer writes it, with the end of the training captures in "train_evaluation"."""
    own = folder / "own"
    job = make_job(own)
    job["training"]["epochs"] = 1
    (own / "job.json").write_text(json.dumps(job), "utf-8")
    r = run(exe, "train", own)
    assert r.returncode == 0, r.stdout + r.stderr
    model = json.loads((own / "model.pnam").read_text("utf-8"))    # only for the shape: any initial weights will do
    shapes = []
    for sub in model["config"]["submodels"]:
        net = sub["config"]["hypernet"]
        out = sum(t["numel"] if t["mode"] == "full" else t["rank"] * (t["out_features"] + t["rest_features"])
                  for t in (net["delta_map"]["targets"] if isinstance(net["delta_map"], dict) else net["delta_map"]))
        widths = [4, *net["hidden_sizes"], out]
        shapes.append([shape for a, b in zip(widths, widths[1:]) for shape in ([b, a], [b])])

    def rows(split, **part):
        return [dict({"x_path": str(own / "data" / "input.wav"), "y_path": str(own / "data" / row["file"]), "params": row["controls"], "delay": 0}, **part)
                for row in job["data"][split]]
    spec = {"learning": {"waveform_loss": "mse", "seed": 3, "synthetic_mute_train_indices": [2], "trainer": {"gradient_clip_val": 1.0}},
            "model": {"loss": {"mrstft_weight": 0.0005, "training_recipe": "a2"}, "optimizer": {"class": "Adam", "weight_decay": 4e-5}, "net": {"config": {}}},
            "preferences": {"batch_size": 4, "epochs": 12, "advanced_training": {"ny": 2048, "learning_rate": 0.02, **options}},
            "data": {"train": rows("train", stop_seconds=-0.4), "validation": rows("validation", start_seconds=-0.5),
                     "train_evaluation": rows("train", start_seconds=-0.4, stop_seconds=None)}}
    template = {"model": model, "layout": [], "shapes": shapes}
    (folder / "fast-cpu-template.json").write_text(json.dumps(template), "utf-8")
    return spec, folder / "spec.json"


def outside(folder: Path) -> tuple:
    """pnam-resume.bin read and written again from docs/checkpoint.md alone: [whole, without the choice of the best model]."""
    template = json.loads((folder / "fast-cpu-template.json").read_text("utf-8"))
    raw, at = (folder / "pnam-resume.bin").read_bytes(), 0

    def number(kind):
        nonlocal at
        at += 8
        return struct.unpack_from("<" + kind, raw, at - 8)[0]

    def floats(length):
        nonlocal at
        count = number("Q")
        assert count in (length, 0), f"{count} numbers instead of {length}"
        at += 4 * count
        return struct.unpack_from(f"<{count}f", raw, at - 4 * count)

    head = [number("Q") for _ in range(6)]
    assert head[0] == 0x32304D414E50 and head[1:3] == [0, 0], head
    sides, lengths = [], []
    for sub, shapes in zip(template["model"]["config"]["submodels"], template["shapes"]):
        lengths.append([sub["base_weight_count"] - 1, *(math.prod(shape) for shape in shapes)])
        params = [floats(n) for n in lengths[-1]]
        sides.append((params, number("d"), number("Q"), number("d"), number("d"), floats(sub["weight_count"])))
    moments = [floats(n) for side in lengths for n in side for _ in "mv"]
    end, choice = at, [number("Q"), number("Q"), number("d")]
    assert choice[0] == 0x524553454E4152, choice
    for sub in template["model"]["config"]["submodels"]:
        choice.append([number("d"), number("d"), [(number("d"), number("d"), number("Q"), number("d"), number("d"), floats(sub["weight_count"]))
                                                 for _ in range(number("Q"))]])
    assert at == len(raw), (at, len(raw))

    many = lambda values: struct.pack(f"<Q{len(values)}f", len(values), *values)
    out = struct.pack("<6Q", *head)
    for params, esr, epoch, loudness, gain, best in sides:
        out += b"".join(map(many, params)) + struct.pack("<dQdd", esr, epoch, loudness, gain) + many(best)
    out += b"".join(map(many, moments))
    rest = struct.pack("<QQd", *choice[:3])
    for train, lowest, candidates in choice[3:]:
        rest += struct.pack("<ddQ", train, lowest, len(candidates))
        rest += b"".join(struct.pack("<ddQdd", *row[:5]) + many(row[5]) for row in candidates)
    assert len(out) == end
    return out + rest, out


def choosing(exe, test, software=False) -> None:
    """checkpoint_method, checkpoint_alpha and train_esr_every of ParaNAM Trainer: the epoch chosen is the one its rules give.

    On Mesa's software driver the last digits change with the memory addresses, so also when a training is stopped and resumed: there the
    resumed one must follow the rule, and only one rule is tried, because it is slow. The CI asks for the same bits on the processor."""
    def train(folder, spec, epochs=12):
        (folder / "spec.json").write_text(json.dumps(spec), "utf-8")
        r = run(exe, "train", folder, "--epochs", epochs)
        progress = json.loads((folder / "progress.json").read_text("utf-8"))
        model = folder / "member-0" / "model_parametric.pnam"
        return r, progress, json.loads(model.read_text("utf-8")) if model.exists() else {}

    def expected(history, side, method, alpha):
        rows = [(r[side], r["train_" + side], r["epoch"]) for r in history]
        if method == "tolerance":
            rows = [r for r in rows if r[0] <= min(r[0] for r in rows) * 1.05 + 1e-12]
        return min(rows, key=lambda r: (alpha * r[0] + (1 - alpha) * r[1] if method == "combined" else r[1] if method == "tolerance" else r[0], r[0], r[2]))

    with tempfile.TemporaryDirectory() as tmp:
        def rule(method, alpha):
            folder = Path(tmp) / f"{method} {alpha}"
            spec, _ = paranam_job(exe, folder, checkpoint_method=method, checkpoint_alpha=alpha)
            r, progress, whole = train(folder, spec)

            def follows(r, progress, model):
                told = model.get("metadata", {}).get("training", {})
                return r.returncode == 0 and told["checkpoint_method"] == method and all(
                    (told["validation_esr_" + side], told["train_esr_" + side], told["epoch_" + side]) == expected(progress["esr_history"], side, method, alpha)
                    for side in ("full", "lite"))

            good, told = follows(r, progress, whole), whole.get("metadata", {}).get("training", {})
            test(f"best model, {method} {alpha}: the epoch of ParaNAM's rule", good, (told, progress.get("esr_history"), r.stderr))
            test(f"best model, {method} {alpha}: progress.json", good and progress["best_esr"] == min(e["full"] for e in progress["esr_history"])
                 and progress["best_train_esr"] == min(e["train_full"] for e in progress["esr_history"]), progress)
            checkpoint = (folder / "pnam-resume.bin").read_bytes()
            for name in ("pnam-resume.bin", "progress.json"):
                (folder / name).unlink()
            train(folder, spec, 7)
            written, short = outside(folder)    # as another program would: the training goes on from this file
            (folder / "pnam-resume.bin").write_bytes(short)
            r, _, _ = train(folder, spec, 7)
            test(f"checkpoint written by another program, {method} {alpha}: the choice can be left out only with validation",
                 "Resumed from epoch 7" in r.stdout if method == "validation" else r.returncode == 3 and "checkpoint_method" in r.stderr, r.stdout[-300:] + r.stderr)
            (folder / "pnam-resume.bin").write_bytes(written)
            r, progress, parts = train(folder, spec)
            if software:
                test(f"best model, {method} {alpha}: ParaNAM's rule after resuming", "Resumed from epoch 7" in r.stdout and len(progress["esr_history"]) == 12
                     and follows(r, progress, parts), r.stdout[-300:] + r.stderr)
            else:
                test(f"best model, {method} {alpha}: the same in two runs", "Resumed from epoch 7" in r.stdout and parts["weights"] == whole["weights"]
                     and (folder / "pnam-resume.bin").read_bytes() == checkpoint, r.stdout[-300:] + r.stderr)
            spec["preferences"]["advanced_training"]["checkpoint_method"] = "tolerance" if method != "tolerance" else "validation"
            r, _, _ = train(folder, spec, 13)
            test(f"best model, {method} {alpha}: not changed on the way", r.returncode == 3 and "checkpoint_method" in r.stderr, r.stderr)

        # the ESR on the training captures is that of a validation on the same samples; not at every epoch, but always that of the model
        def protocol(chunks):
            folder = Path(tmp) / f"every {chunks}"
            spec, _ = paranam_job(exe, folder, train_esr_every=5)
            data = spec["data"]
            data["validation"] = [dict(row) for row in data["train_evaluation"][:2]]
            if chunks:    # the receptive field is filled with what comes before
                spec["preferences"]["input_mode"] = "chunks"
                for row in data["validation"]:
                    row.pop("start_seconds")
                    row["start_samples"] = -int(0.4 * RATE) - RF
            r, progress, model = train(folder, spec)
            history, told = progress.get("esr_history", []), model.get("metadata", {}).get("training", {})
            measured = {side: {e["epoch"]: (e[side], e["train_" + side]) for e in history if "train_" + side in e} for side in ("full", "lite")}
            test(f"ESR on the training captures{', chunks' if chunks else ''}: right", r.returncode == 0
                 and all(rows and all(a == b for a, b in rows.values()) for rows in measured.values()), (history, r.stderr))
            test(f"ESR on the training captures{', chunks' if chunks else ''}: when asked, and of the model",
                 r.returncode == 0 and all(set(rows) == {1, 5, 10, 12, told["epoch_" + side]} for side, rows in measured.items())
                 and told["train_esr_full"] == told["validation_esr_full"] and told["train_esr_lite"] == told["validation_esr_lite"], (measured, told))

        rules = (("validation", 0.75), ("tolerance", 0.75), ("combined", 0.75), ("combined", 0))
        with ThreadPoolExecutor(3) as pool:    # they do not depend on each other
            for done in [*(pool.submit(rule, *case) for case in (rules[1:2] if software else rules)),
                         *(pool.submit(protocol, chunks) for chunks in (False, True))]:
                done.result()

        # a setting Bolt has never heard of is left out, but not in silence; those of ParaNAM Trainer that do not concern it are not named
        folder = Path(tmp) / "unknown"
        spec, _ = paranam_job(exe, folder, new_rate=3, not_set=None, fast_cpu_new=1)
        train(folder, spec, 1)
        spec["learning"]["new_loss"] = "x"
        for row in spec["data"]["train"]:
            row["new_gain"] = 2
        spec["model"]["loss"].update(val_loss="esr", new_weight=0.5)
        (folder / "spec.json").write_text(json.dumps(spec), "utf-8")
        names = ["advanced_training.new_rate", "data.train.new_gain", "learning.new_loss", "model.loss.new_weight"]
        found = json.loads(run(exe, "check", folder, "--json").stdout)
        test("unknown settings: bolt check", found["ok"] and found["unknown_settings"] == names and ", ".join(names) in run(exe, "check", folder).stdout, found)
        r, progress, _ = train(folder, spec, 1)
        test("unknown settings: bolt train", r.returncode == 0 and ", ".join(names) in r.stdout and progress.get("unknown_settings") == names, r.stdout + r.stderr)
        del spec["learning"]["new_loss"], spec["model"]["loss"]["new_weight"], spec["preferences"]["advanced_training"]["new_rate"]
        for row in spec["data"]["train"]:
            del row["new_gain"]
        r, progress, _ = train(folder, spec, 1)
        test("unknown settings: none", r.returncode == 0 and "Not known" not in r.stdout and "unknown_settings" not in progress, r.stdout + r.stderr)

        folder = Path(tmp) / "without"
        spec, _ = paranam_job(exe, folder, checkpoint_method="combined")
        del spec["data"]["train_evaluation"]
        (folder / "spec.json").write_text(json.dumps(spec), "utf-8")
        r = run(exe, "check", folder)
        test("best model: without the training captures it is refused", r.returncode == 3 and "train_evaluation" in r.stderr + r.stdout, r.stdout + r.stderr)


def held(exe, test) -> None:
    """Another program that keeps opening the files: on Windows a file held open cannot be replaced."""
    def one(name):
        with tempfile.TemporaryDirectory() as tmp:
            folder, over = Path(tmp) / "job", threading.Event()
            (folder / "job.json").write_text(json.dumps(make_job(folder)), "utf-8")

            def hold():
                while not over.is_set():
                    try:
                        with open(folder / name, "rb"):
                            time.sleep(0.03)
                    except OSError:
                        pass
                    time.sleep(0.01)
            thread = threading.Thread(target=hold)
            thread.start()
            try:
                r = run(exe, "train", folder)
            finally:
                over.set()
                thread.join()
            p = json.loads((folder / "progress.json").read_text("utf-8"))
            return r.returncode == 0 and p.get("status") == "completed" and p.get("completed_epoch") == 2, (r.returncode, r.stderr[-300:], p.get("status"))

    names = ("progress.json", "checkpoint.bin", "model.pnam")
    with ThreadPoolExecutor(len(names)) as pool:
        for name, (good, detail) in zip(names, pool.map(one, names)):
            test(f"{name} held open now and then", good, detail)


def training(exe, short=False) -> Tests:
    test = Tests(live=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "job"
        job = make_job(folder)
        file, progress, model = folder / "job.json", folder / "progress.json", folder / "model.pnam"

        def train(*args):
            file.write_text(json.dumps(job), "utf-8")
            r = run(exe, "train", folder, *args)
            return r, json.loads(progress.read_text("utf-8")) if progress.exists() else {}

        r, p = train()
        test("training", r.returncode == 0 and p.get("status") == "completed" and p.get("completed_epoch") == 2, r.stderr or p)
        test("steps", p.get("global_step") == 2 * p.get("train_batches", 0) > 0, p.get("global_step"))
        test("outputs", sorted(f.name for f in folder.iterdir()) == ["checkpoint.bin", "data", "job.json", "model.pnam", "progress.json"],
             [f.name for f in folder.iterdir()])
        test("the device", p.get("device") == ("cpu" if os.environ.get("PNAM_GPU") == "cpu" else "vulkan") and p.get("device_name"), p)
        payload = json.loads(model.read_text("utf-8"))
        test("metadata", payload["metadata"]["name"] == "Test" and "loudness" in payload["metadata"]
             and payload["metadata"]["training"]["recipe"]["batch"] == 4)
        made = payload["metadata"]["training"]
        test("uniform weights and version, in the model and in progress.json", type(p.get("uniform_weights")) is bool
             and made.get("uniform_weights") == p["uniform_weights"] and made.get("bolt_version") in run(exe, "--version").stdout, made)
        uniform = "on" if p.get("uniform_weights") else "off"
        shown = watch(exe, folder, until=b"spectral convergence", size="120x50", info="1")
        test("info: the recipe", all(w in shown for w in (f"uniform weights: {uniform}", "batch: 4", "learning rate: ", "hypernetwork: ", "rank: ",
             "weight decay: ", "loss: ")), shown[-1500:])
        if short:    # where the software driver is slow: nothing more before this
            return test
        held(exe, test)
        fasttanh(exe, test)
        choosing(exe, test, "llvmpipe" in p["device_name"])
        best = p["best_esr"]

        model.unlink()  # the best model is in the checkpoint too
        job["training"]["epochs"] = 3
        r, p = train()
        test("resume", r.returncode == 0 and "Resumed from epoch 2" in r.stdout and p["completed_epoch"] == 3 and model.exists(), r.stdout + r.stderr)
        test("history", [e["epoch"] for e in p["esr_history"]] == [1, 2, 3] and p["best_esr"] <= best)

        job["data"]["validation"] = [{"file": "w.wav", "controls": {"Gain": 7, "Mode": "three"}}]
        r, p2 = train()
        test("changed validations", "measured again" in r.stdout and r.returncode == 0, r.stdout + r.stderr)
        again_model = json.loads(model.read_text("utf-8"))
        again = again_model["metadata"]["training"]["validation_esr_full"]
        test("ESR measured again", math.isfinite(again) and again != p["best_esr"], again)

        job["controls"][0]["max"] = 11
        r, p = train()
        test("different network rejected", r.returncode == 3 and p["status"] == "failed" and "error" in p, r.stderr)
        job["controls"][0]["max"] = 10
        job["training"]["epochs"] = 4
        r, p = train()
        test("starts again after the error", r.returncode == 0 and p["status"] == "completed" and "error" not in p, r.stderr)

        occupied(exe, test, folder, job)

        # gradients that are not finite: with one impossible sample those steps are skipped and the rest is trained; if they
        # are all like that it stops, and what was there stays
        other = Path(tmp) / "broken"
        job = make_job(other)
        folder, file, progress, model = other, other / "job.json", other / "progress.json", other / "model.pnam"
        job["training"]["loss"] = {"waveform": "mse", "spectral_weight": 0.0005}
        sound = (other / "data" / "b.wav").read_bytes()
        write_float(other / "data" / "b.wav", [1e30 if i == RATE else 0.1 for i in range(RATE * 3 // 2)])
        r, p = train()
        test("one bad sample: its steps are skipped", r.returncode == 0 and 0 < p.get("skipped_steps", 0) < p["global_step"]
             and "steps skipped" in r.stdout and all(math.isfinite(e["full"]) for e in p["esr_history"]), r.stdout + r.stderr)
        # a NaN is written as null. Lists of only null are empty settings of the layers, not weights
        lists = [json.loads(t) for t in re.findall(r"\[[-+.\deE,\snul]*\]", model.read_text("utf-8"))]
        lists = [v for v in lists if len(v) != 23 or any(x is not None for x in v)]
        bad = [(len(v), v.count(None)) for v in lists if None in v]
        test("one bad sample: the weights are finite", sum(map(len, lists)) > 1000 and not bad, bad)
        before, checkpoint = model.read_bytes(), (other / "checkpoint.bin").read_bytes()
        for name in ("a", "b"):
            write_float(other / "data" / f"{name}.wav", [1e30] * (RATE * 3 // 2))
        job["data"]["train"] = job["data"]["train"][:2]
        job["training"]["epochs"] = 200
        r, p = train()
        test("nothing but bad samples: it stops", r.returncode != 0 and p["status"] == "failed" and "diverged" in p["error"], r.stdout[-300:] + r.stderr)
        test("nothing but bad samples: the best model is still there", model.read_bytes() == before and len(checkpoint) == (other / "checkpoint.bin").stat().st_size)
        (other / "data" / "a.wav").write_bytes(sound), (other / "data" / "b.wav").write_bytes(sound)
        job["training"]["epochs"] = p["completed_epoch"] + 1
        r, p = train()
        test("and it can go on from the checkpoint", r.returncode == 0 and p["skipped_steps"] == 0 and math.isfinite(p["esr_history"][-1]["full"]), r.stdout + r.stderr)

        # a single network, 16-bit, from scratch in another folder
        other = Path(tmp) / "single"
        job = make_job(other)
        job["model"]["widths"], job["training"]["half_precision"] = ["full"], True
        job["linear_volume"] = CURVE
        folder, file, progress = other, other / "job.json", other / "progress.json"
        r, p = train("--epochs", 1)
        single = json.loads((other / "model.pnam").read_text("utf-8")) if r.returncode == 0 else {}
        test("Full only, 16-bit", single.get("architecture") == "HyperWaveNet" and p["esr_history"][0]["lite"] is None, r.stderr)
        r = run(exe, "bench", "--seconds", 1, "--json", timeout=900)
        bench = json.loads(r.stdout) if r.returncode == 0 else {}
        cases = [(c["network"], c["bits"]) for c in bench.get("results", [])]
        bits = (32, 16) if bench.get("half_precision") else (32,)
        test("bench", cases == [(n, b) for n in ("full+lite", "full", "lite") for b in bits] and all(c["it_per_s"] > 0 for c in bench["results"]),
             r.stderr or bench)

        # static: Lite and Full, resume, another capture, one network alone
        folder = Path(tmp) / "static"
        job, file, progress, model = make_static(folder), folder / "job.json", folder / "progress.json", folder / "model.nam"
        r, p = train()
        payload = json.loads(model.read_text("utf-8")) if r.returncode == 0 else {}
        test("static: training", p.get("completed_epoch") == 2 and payload.get("architecture") == "SlimmableContainer"
             and payload["metadata"]["training"]["recipe"]["batch"] == 4 and all("loudness" in s["model"]["metadata"] for s in payload["config"]["submodels"]), r.stderr)
        test("static: who made it", payload["metadata"]["training"].get("uniform_weights") == p["uniform_weights"]
             and "bolt_version" in payload["metadata"]["training"], payload["metadata"]["training"])
        shown = watch(exe, folder, until=b"spectral convergence", size="120x50", info="1")
        test("static: info", "loss: mse" in shown and "learning rate: " in shown and "hypernetwork" not in shown, shown[-1500:])
        csv_file = folder / "e.csv"
        run(exe, "eval", model, folder, "--csv", csv_file)
        esr = float(next(csv.DictReader(io.StringIO(csv_file.read_text("utf-8"))))["esr"])
        test("static: watch, volume", "volume" in watch(exe, folder, 3, b"distortion"))
        test("static: the level of the capture is back", 0 < esr < 1.5, esr)
        job["training"]["epochs"] = 3
        progress.write_text(json.dumps(dict(p, elapsed=1000)), "utf-8")
        r, p = train()
        test("static: resume", "Resumed from epoch 2" in r.stdout and p["completed_epoch"] == 3, r.stdout + r.stderr)
        test("elapsed: a resumed training goes on counting", 1000 < p["elapsed"] < 1100, p["elapsed"])
        test("elapsed: on the screen", " elapsed" in watch(exe, folder, until=b" elapsed", size="120x40"))
        (folder / "checkpoint.bin").rename(folder / "kept.bin")
        r, p = train()
        test("elapsed: from the start it is zero again", p["completed_epoch"] == 3 and 0 < p["elapsed"] < 100, p["elapsed"])
        (folder / "kept.bin").replace(folder / "checkpoint.bin")
        job["data"]["train"] = [{"file": "b.wav"}]
        r, p = train()
        test("static: another capture rejected", r.returncode == 3 and "another capture" in p.get("error", ""), r.stderr)
        for size, count in (("full", 12146), ("lite", 1871)):
            folder = Path(tmp) / f"static {size}"
            job, file, progress = make_static(folder), folder / "job.json", folder / "progress.json"
            job["model"]["widths"] = [size]
            r, p = train("--epochs", 1)
            payload = json.loads((folder / "model.nam").read_text("utf-8")) if r.returncode == 0 else {}
            told = payload.get("metadata", {}).get("training", {})
            test(f"static: {size} only", payload.get("architecture") == "WaveNet" and len(payload["weights"]) == count and told["a2_flavor"] == size
                 and "loudness" in payload["metadata"] and [k for k in told if k.startswith("validation_esr_")] == [f"validation_esr_{size}"], r.stderr or told)

        # two WAVs in one go, in different folders and with a space in the name; then again, to go on
        pair, away = Path(tmp) / "pair", Path(tmp) / "inputs"
        pair.mkdir(), away.mkdir()
        source = Path(tmp) / "static" / "data"
        for name, target in (("input", away / "input.wav"), ("a", pair / "My amp.wav"), ("b", pair / "other.wav")):
            with wave.open(str(source / f"{name}.wav")) as w:
                samples = array.array("h", w.readframes(w.getnframes()))
            write_wav(target, [v / 32000 for v in samples], times=10)  # 15 s: the last 9 are the validation
        both = away / "input.wav", pair / "My amp.wav"
        folder = pair / "My amp"
        state = lambda: json.loads((folder / "progress.json").read_text("utf-8"))
        r = run(exe, "train", *both, "--epochs", 1, "--name", "Amp", "--16bit", "--set", "seed=5")
        made = json.loads((folder / "model.nam").read_text("utf-8")) if r.returncode == 0 else {}
        test("two WAVs: trained", made.get("architecture") == "SlimmableContainer" and made["metadata"]["name"] == "Amp" and state()["completed_epoch"] == 1
             and "model.nam" in r.stdout.splitlines()[-1], r.stdout + r.stderr)
        test("two WAVs: --set, in the job and in the model", bool(made) and made["metadata"]["training"]["recipe"]["seed"] == 5
             and json.loads((folder / "job.json").read_text("utf-8"))["training"]["seed"] == 5)
        r = run(exe, "train", *both, "--set", "seed=6")
        test("two WAVs: --set, not on the job already there", r.returncode == 3 and "only --epochs" in r.stderr, r.stderr)
        r = run(exe, "train", *both, "--skip-start", "1")
        test("two WAVs: --skip-start, not on the job already there", r.returncode == 3 and "only --epochs" in r.stderr, r.stderr)
        test("two WAVs: only its folder is new", sorted(f.name for f in pair.iterdir()) == ["My amp", "My amp.wav", "other.wav"], list(pair.iterdir()))
        r = run(exe, *both, "--epochs", 2)  # without "train" too
        test("two WAVs: again, it goes on", r.returncode == 0 and "Resumed from epoch 1" in r.stdout and state()["completed_epoch"] == 2, r.stdout + r.stderr)
        r = run(exe, "train", *both, "--delay", 3)
        test("two WAVs: the job cannot change", r.returncode == 3 and "only --epochs" in r.stderr, r.stderr)
        r = run(exe, "train", pair / "other.wav", both[1])
        test("two WAVs: other input", r.returncode == 3 and "other files" in r.stderr and state()["completed_epoch"] == 2, r.stderr)

        r = run(exe, "bench", "--seconds", "0")
        test("bench, wrong option", r.returncode == 2 and "--seconds" in r.stderr, r.stderr)
        test("Linear Volume in the model", single.get("extensions") == {"linear_volume": CURVE} and "extensions" not in again_model, single.get("extensions"))
    return test


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    program = str(Path(sys.argv[1]).resolve())  # Windows does not start a relative path with forward slashes
    result = training(program, sys.argv[3:] == ["--short"]) if sys.argv[2:] in (["--train"], ["--train", "--short"]) else making(program) if sys.argv[2:] == ["--new"] else reading(program, sys.argv[2:])
    print(f"{result.count - result.failed} of {result.count}")
    raise SystemExit(int(result.failed > 0))
