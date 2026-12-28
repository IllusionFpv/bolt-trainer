# SPDX-FileCopyrightText: 2026 IllusionFpv
"""Loudness and gain from bolt against those ParaNAM Trainer wrote in a .pnam.

  python compare_export.py PATH/bolt.exe JOB DATA FILE.pnam
"""

import json
import subprocess
import sys
from pathlib import Path


def main(exe: str, job: str, data_dir: str, model: str) -> int:
    subs = json.loads(Path(model).read_text("utf-8"))["config"]["submodels"]
    out = subprocess.run([exe, job, "--data", data_dir, "--measure", model], check=True, capture_output=True, text=True).stdout
    worst = [0.0, 0.0]
    for line in out.splitlines():
        if not line.startswith("MEASURE "):
            continue
        side, loudness, gain = line.split()[1:]
        theirs = subs[int(side)]["metadata"]
        print(f"{subs[int(side)]['name']}: loudness {float(loudness):.4f} (ParaNAM {theirs['loudness']:.4f}), "
              f"gain {float(gain):.5f} (ParaNAM {theirs['gain']:.5f})")
        worst = [max(worst[0], abs(float(loudness) - theirs["loudness"])), max(worst[1], abs(float(gain) - theirs["gain"]))]
    return int(worst[0] > 0.01 or worst[1] > 0.001)


if __name__ == "__main__":
    sys.exit(main(str(Path(sys.argv[1]).resolve()), *sys.argv[2:5]))
