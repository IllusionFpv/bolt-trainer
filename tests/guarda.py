"""Guarda dal vivo i log di un confronto tra trainer (pnam_train, worker di ParaNAM, nam-cpu-trainer).

  python guarda.py NOME=FILE.log [NOME=FILE.log ...] [--epoche N] [--una-volta]

Un file che non c'è ancora risulta "in attesa". Si chiude con Ctrl+C.
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

OURS = re.compile(r"^Epoca (\d+)/(\d+): \d+ passi, ([0-9.]+) it/s.*?ESR Full=([0-9.]+|-) Lite=([0-9.]+|-)")
PARANAM = re.compile(r"Epoch (\d+)/(\d+) \|.*?([0-9.]+) it/s \| Validation ESR \| Full=([0-9.e-]+) \| Lite=([0-9.e-]+)")
# il profilo di pnam_train quando la GPU non fa niente per il Lite
IDLE_LITE = re.compile(r"Lite: scrittura 0, registrazione 0, invio e attesa 0 \(GPU 0\)")
MIKE = re.compile(r"^Epoch +(\d+): ([0-9.]+)s .*ESR: ([0-9.]+)")


def read(path: Path, epochs):
    """Righe (larghezza, epoca, di, velocità, ESR Full, ESR Lite) lette dal log."""
    try:
        text = path.read_text("utf-8", errors="replace").replace("\r", "\n")
    except OSError:
        return []
    rows, channels = [], ""
    for line in text.split("\n"):
        if m := OURS.match(line) or PARANAM.search(line):
            full, lite = (None if x == "-" else float(x) for x in (m[4], m[5]))
            kind = "solo Lite" if full is None else "solo Full" if lite is None else "Full+Lite"
            rows.append((kind, int(m[1]), int(m[2]), f"{float(m[3]):.0f} it/s", full, lite))
        elif line.startswith("=== "):
            channels = line.split()[1]
        elif m := MIKE.match(line):
            lite = channels == "3"
            rows.append(("Lite" if lite else "Full", int(m[1]), epochs, f"{float(m[2]):.2f} s/epoca",
                         None if lite else float(m[3]), float(m[3]) if lite else None))
    if IDLE_LITE.search(text):  # il Lite non si addestra: la sua ESR non vuol dire niente
        rows = [("solo Full", r[1], r[2], r[3], r[4], None) for r in rows]
    return rows


def esr(values) -> str:
    values = [v for v in values if v is not None]
    return f"{values[-1]:.5f} ({min(values):.5f})" if values else "-"


def table(logs, epochs) -> str:
    out = [f"{'trainer':<10}{'rete':<11}{'epoca':<10}{'velocità':<14}{'ESR Full (migliore)':<22}{'ESR Lite (migliore)'}",
           "-" * 89]
    for name, path in logs:
        rows = read(path, epochs)
        if not rows:
            out.append(f"{name:<10}in attesa")
            continue
        for kind in dict.fromkeys(r[0] for r in rows):  # Mike: prima il Lite, poi il Full
            own = [r for r in rows if r[0] == kind]
            _, epoch, total, speed, _, _ = own[-1]
            out.append(f"{name:<10}{kind:<11}{f'{epoch}/{total or chr(63)}':<10}{speed:<14}"
                       f"{esr([r[4] for r in own]):<22}{esr([r[5] for r in own])}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="+", help="NOME=FILE")
    ap.add_argument("--epoche", type=int, help="epoche previste (nam-cpu-trainer non le scrive)")
    ap.add_argument("--una-volta", action="store_true")
    a = ap.parse_args()
    logs = [(name, Path(path)) for name, path in (item.split("=", 1) for item in a.log)]
    sys.stdout.reconfigure(encoding="utf-8")
    if os.name == "nt":
        os.system("chcp 65001 >nul")
    if a.una_volta:
        print(table(logs, a.epoche))
        return
    # Si ridisegna sopra, senza cancellare lo schermo (che lampeggia), e solo se qualcosa è cambiato
    os.system("cls" if os.name == "nt" else "clear")
    shown = None
    try:
        while True:
            text = table(logs, a.epoche)
            if text != shown:
                # cursore in alto, ogni riga pulita fino in fondo, poi via quello che avanza sotto
                print("\x1b[H" + text.replace("\n", "\x1b[K\n") + "\x1b[K\n\x1b[J", end="", flush=True)
                shown = text
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
