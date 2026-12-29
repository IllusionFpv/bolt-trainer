# SPDX-FileCopyrightText: 2026 IllusionFpv
# SPDX-License-Identifier: GPL-3.0-only
"""Does Bolt still learn the same way? Small trainings, always the same, compared epoch by epoch with regression.json.

  python regression.py PATH/bolt.exe            needs Vulkan; a software driver is enough (Mesa's lavapipe, as in the CI)
  python regression.py PATH/bolt.exe --exact    also trains everything twice: ESR and checkpoint must be identical, to the last bit
  python regression.py PATH/bolt.exe --write    a change to the results was wanted: writes the new reference

The ESR must match within TOLERANCE: rounding differs between drivers, and grows with the epochs. On one machine nothing may differ:
if --exact fails, something depends on timing or on memory never written (a missing barrier, for example). On Linux start it with
setarch -R: the last digits also change with the memory addresses, which are random at every start. Standard library only."""

import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path

from check_job import RATE, RF, run, write_wav

REFERENCE = Path(__file__).with_name("regression.json")
TOLERANCE = 0.01
EPOCHS = 4


def pedal(folder: Path) -> dict:
    """A distortion with a knob and a switch: six captures of 1 s, two validations at settings never trained."""
    rng = random.Random(7)
    x = [0.0]
    for _ in range(RATE - 1):
        x.append(0.97 * x[-1] + 0.06 * rng.gauss(0, 1))
    write_wav(folder / "input.wav", x)

    def capture(name, gain, bright):
        y, low = [], 0.0
        for v in x:
            v = math.tanh((1 + gain) * v)
            low += 0.2 * (v - low)
            y.append(0.5 * (v if bright else low))
        write_wav(folder / f"{name}.wav", y)
        return {"file": f"{name}.wav", "controls": {"Gain": gain, "Bright": bright}}

    train = [capture(f"t{i}", 2 * i, i % 2) for i in range(6)]
    write_wav(folder / "zero.wav", [0.0] * len(x))
    train.append({"file": "zero.wav", "controls": {"Gain": 0, "Bright": 0}, "mute": True})
    rate = {"factor": 0.99, "every": 5}
    return {
        "format": "bolt-job", "version": 1,
        "model": {"type": "hyper-a2", "widths": ["lite", "full"], "hypernetwork": {"hidden": [16], "rank": 4}},
        "controls": [{"name": "Gain", "type": "knob", "min": 0, "max": 10, "default": 5},
                     {"name": "Bright", "type": "switch", "positions": ["off", "on"], "default": 0}],
        "data": {"folder": ".", "input": "input.wav", "train": train, "validation": [capture("v0", 3, 1), capture("v1", 7, 0)]},
        "training": {"epochs": EPOCHS, "seed": 3, "batch": 4, "window": 2048,
                     "network_rate": {"start": 0.001, **rate}, "hypernetwork_rate": {"start": 0.0003, **rate}},
    }


def write_order(path: Path, job: dict) -> None:
    """Which windows make each batch: std::shuffle gives another order on Windows than on Linux."""
    rng, batch, window = random.Random(5), job["training"]["batch"], job["training"]["window"]
    lines = []
    for _ in range(EPOCHS):
        epoch = []
        for capture in range(len(job["data"]["train"])):
            starts = list(range(0, RATE - RF - window + 1, window))
            rng.shuffle(starts)
            epoch += [[capture, *starts[at:at + batch]] for at in range(0, len(starts) - batch + 1, batch)]
        rng.shuffle(epoch)
        lines += epoch
    path.write_text("".join(" ".join(map(str, line)) + "\n" for line in lines), "utf-8")


CASES = {
    "Lite and Full, mse": {"loss": {"waveform": "mse", "spectral_weight": 0.0005, "level_exponent": 0.5}},
    "Lite and Full, the recipe of bolt new, 16-bit": {
        "half_precision": True, "weight_decay": 4e-05, "clip": 1.0,
        "loss": {"waveform": "dual_file_esr", "pre_emphasis": 0.0, "raw_weight": 1.0, "floor_db": 80, "scale": 1.0, "spectral_weight": 0.0005}},
    "Lite and Full, with the RMS level loss": {
        "loss": {"waveform": "dual_file_esr", "pre_emphasis": 0.0, "raw_weight": 1.0, "floor_db": 80, "scale": 1.0, "spectral_weight": 0.0005,
        }, "modules": {"rms_level": {"weight": 0.1}}},
}


def train(exe: str, recipe: dict, epochs: int = EPOCHS) -> tuple[dict | None, bytes, str]:
    """One training from scratch, in a folder of its own: its progress (None if it failed), the checkpoint, the output."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        job = pedal(folder)
        job["training"].update(recipe)
        (folder / "job.json").write_text(json.dumps(job), "utf-8")
        write_order(folder / "order.txt", job)
        r = run(exe, "train", folder, "--epochs", epochs, "--order", folder / "order.txt", timeout=600)
        if r.returncode:
            return None, b"", r.stdout[-1500:] + r.stderr[-1500:]
        return json.loads((folder / "progress.json").read_text("utf-8")), (folder / "checkpoint.bin").read_bytes(), r.stdout


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    exe = str(Path(sys.argv[1]).resolve())
    write, exact = "--write" in sys.argv[2:], "--exact" in sys.argv[2:]
    reference = {} if write else json.loads(REFERENCE.read_text("utf-8"))
    found, failed = {}, 0
    for name, recipe in CASES.items():
        began = time.time()
        progress, checkpoint, output = train(exe, recipe)
        if progress is None:
            print(f"FAIL  {name}\n{output}")
            failed += 1
            continue
        found[name] = {side: [e[side] for e in progress["esr_history"]] for side in ("lite", "full")}
        print(f"{name}: {progress['global_step']} steps, {time.time() - began:.0f} s on {progress['device_name']}")
        for side, values in found[name].items():
            wanted = reference.get(name, {}).get(side, values)
            worst = max(abs(a / b - 1) for a, b in zip(values, wanted, strict=True))
            learned = values[-1] < 0.9 * values[0]
            good = worst <= TOLERANCE and learned
            failed += not good
            print(f"  {'ok  ' if good else 'FAIL'}  {side}: ESR {' '.join(f'{v:.5f}' for v in values)}, at most {worst:.2%} from the reference"
                  + ("" if learned else "; it does not learn"))
            if not good:
                print(f"        reference {' '.join(f'{v:.5f}' for v in wanted)}")
        if exact:
            again, checkpoint_again, output = train(exe, recipe)
            if again is None:
                print(f"  FAIL  exact: the second training failed\n{output}")
                failed += 1
                continue
            same = again["esr_history"] == progress["esr_history"]
            identical = same and checkpoint_again == checkpoint
            failed += not identical
            print("  ok    exact: the second training gives the same ESR and the same checkpoint" if identical else
                  f"  FAIL  exact: the second training gives {'the same ESR but another checkpoint' if same else 'another ESR'}")
            if not same:
                for first, second in zip(progress["esr_history"], again["esr_history"]):
                    print(f"        {first} then {second}")
    if write and not failed:
        REFERENCE.write_text(json.dumps(found, indent=1) + "\n", "utf-8")
        print(f"written {REFERENCE}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
