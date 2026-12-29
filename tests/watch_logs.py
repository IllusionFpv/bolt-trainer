# SPDX-FileCopyrightText: 2026 IllusionFpv
"""Follows live the logs of a comparison between trainers (bolt, ParaNAM Trainer's worker, nam-cpu-trainer).

  python watch_logs.py NAME=FILE.log [NAME=FILE.log ...] [--epochs N] [--once]

A file that is not there yet shows as "waiting". Close it with Ctrl+C.
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

OURS = re.compile(r"^Epoch (\d+)/(\d+): \d+ steps, ([0-9.]+) it/s.*?ESR Full=([0-9.]+|-) Lite=([0-9.]+|-)")
PARANAM = re.compile(r"Epoch (\d+)/(\d+) \|.*?([0-9.]+) it/s \| Validation ESR \| Full=([0-9.e-]+) \| Lite=([0-9.e-]+)")
# The speed in PARANAM's line is the average since training started; this line, before it, has the epoch's own speed
PARANAM_SPEED = re.compile(r"Training throughput epoch (\d+): ([0-9.]+) it/s")
# bolt's profile when the GPU does nothing for Lite
IDLE_LITE = re.compile(r"Lite: write 0, record 0, submit and wait 0 \(GPU 0\)")
MIKE = re.compile(r"^Epoch +(\d+): ([0-9.]+)s .*ESR: ([0-9.]+)")


def read(path: Path, epochs):
    """Rows (width, epoch, of, speed, Full ESR, Lite ESR) read from the log."""
    try:
        text = path.read_text("utf-8", errors="replace").replace("\r", "\n")
    except OSError:
        return []
    rows, channels, speeds = [], "", {}
    for line in text.split("\n"):
        if m := PARANAM_SPEED.search(line):
            speeds[int(m[1])] = float(m[2])
        elif m := OURS.match(line) or PARANAM.search(line):
            full, lite = (None if x == "-" else float(x) for x in (m[4], m[5]))
            kind = "Lite only" if full is None else "Full only" if lite is None else "Full+Lite"
            epoch = int(m[1])
            # Logs of old ParaNAM versions only have the average since the start
            average = m.re is PARANAM and epoch not in speeds
            speed = f"{speeds.get(epoch, float(m[3])):.0f} it/s" + (" (avg)" if average else "")
            rows.append((kind, epoch, int(m[2]), speed, full, lite))
        elif line.startswith("=== "):
            channels = line.split()[1]
        elif m := MIKE.match(line):
            lite = channels == "3"
            rows.append(("Lite" if lite else "Full", int(m[1]), epochs, f"{float(m[2]):.2f} s/epoch",
                         None if lite else float(m[3]), float(m[3]) if lite else None))
    if IDLE_LITE.search(text):  # Lite is not trained: its ESR means nothing
        rows = [("Full only", r[1], r[2], r[3], r[4], None) for r in rows]
    return rows


def esr(values) -> str:
    values = [v for v in values if v is not None]
    return f"{values[-1]:.5f} ({min(values):.5f})" if values else "-"


def table(logs, epochs) -> str:
    out = [f"{'trainer':<10}{'network':<11}{'epoch':<10}{'speed':<16}{'ESR Full (best)':<22}{'ESR Lite (best)'}",
           "-" * 91]
    for name, path in logs:
        rows = read(path, epochs)
        if not rows:
            out.append(f"{name:<10}waiting")
            continue
        for kind in dict.fromkeys(r[0] for r in rows):  # nam-cpu-trainer: first Lite, then Full
            own = [r for r in rows if r[0] == kind]
            _, epoch, total, speed, _, _ = own[-1]
            out.append(f"{name:<10}{kind:<11}{f'{epoch}/{total or chr(63)}':<10}{speed:<16}"
                       f"{esr([r[4] for r in own]):<22}{esr([r[5] for r in own])}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="+", help="NAME=FILE")
    ap.add_argument("--epochs", type=int, help="expected epochs (nam-cpu-trainer does not write them)")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    logs = [(name, Path(path)) for name, path in (item.split("=", 1) for item in a.log)]
    sys.stdout.reconfigure(encoding="utf-8")
    if os.name == "nt":
        os.system("chcp 65001 >nul")
    if a.once:
        print(table(logs, a.epochs))
        return
    # Redrawn on top, without clearing the screen (it would flicker), and only if something changed
    os.system("cls" if os.name == "nt" else "clear")
    shown = None
    try:
        while True:
            text = table(logs, a.epochs)
            if text != shown:
                # cursor at the top, each line cleared to its end, then whatever is left below
                print("\x1b[H" + text.replace("\n", "\x1b[K\n") + "\x1b[K\n\x1b[J", end="", flush=True)
                shown = text
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
