"""Loudness e gain di pnam_train contro quelli che il ParaNAM Trainer ha scritto in un .pnam.

  python compare_export.py PERCORSO/pnam_train.exe JOB DATI FILE.pnam
"""

import json
import subprocess
import sys
from pathlib import Path


def main(exe: str, job: str, data_dir: str, model: str) -> int:
    subs = json.loads(Path(model).read_text("utf-8"))["config"]["submodels"]
    out = subprocess.run([exe, job, "--dati", data_dir, "--misura", model], check=True, capture_output=True, text=True).stdout
    worst = [0.0, 0.0]
    for line in out.splitlines():
        if not line.startswith("MISURA "):
            continue
        side, loudness, gain = line.split()[1:]
        theirs = subs[int(side)]["metadata"]
        print(f"{subs[int(side)]['name']}: loudness {float(loudness):.4f} (ParaNAM {theirs['loudness']:.4f}), "
              f"gain {float(gain):.5f} (ParaNAM {theirs['gain']:.5f})")
        worst = [max(worst[0], abs(float(loudness) - theirs["loudness"])), max(worst[1], abs(float(gain) - theirs["gain"]))]
    return int(worst[0] > 0.01 or worst[1] > 0.001)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
