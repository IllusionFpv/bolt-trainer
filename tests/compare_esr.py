# SPDX-FileCopyrightText: 2026 IllusionFpv
# SPDX-License-Identifier: GPL-3.0-only
"""Does a change make the ESR better? The same job trained by two versions of Bolt (or two recipes by one), with several seeds.

  python compare_esr.py JOB OLD/bolt.exe NEW/bolt.exe --out FOLDER [--seeds 1,2,3,4,5] [--epochs N]
  python compare_esr.py JOB bolt.exe bolt.exe --job-b OTHER_JOB --out FOLDER      two recipes, on the same validations

To keep the version before a change, copy bolt.exe and loudness_input.wav from the build folder.
JOB is a Bolt job (job.json or its folder); it is only read. One seed says little: changing nothing else, it can move the ESR by half.
So each seed is trained by both, and the answer is "better" or "worse" only if the 95% interval of the change leaves out zero;
otherwise it is "not known", and it takes more seeds. The ESR is the best epoch's, as in the model Bolt keeps.

It takes 2 x seeds trainings, one at a time: use a real but small dataset. If interrupted, the same command goes on from there.
Keep the same --out for every try: a training already done (same program, job, data and seed) is not repeated, so from the second
change on only the new version is trained.
--epochs shortens the training without touching the decay of the learning rate. Standard library only."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

# Student's t, 97.5%, by degrees of freedom (beyond the table: the last one, a little cautious)
T = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    """The job, with absolute paths: it will be trained from another folder."""
    file = (path / "job.json" if path.is_dir() else path).resolve()
    if not file.is_file():
        raise SystemExit(f"{file}: not found")
    job = json.loads(file.read_text("utf-8"))
    if job.get("format") != "bolt-job":
        raise SystemExit(f"{file}: not a Bolt job")
    job["data"]["folder"] = str((file.parent / job["data"].get("folder", ".")).resolve())
    if job["training"].get("initial_weights"):
        job["training"]["initial_weights"] = str((file.parent / job["training"]["initial_weights"]).resolve())
    return job


def measured_on(job: dict) -> list:
    """What the ESR is measured on: two jobs can be compared only if it is the same."""
    data = job["data"]
    folder = Path(data["folder"])
    return [digest(folder / data["input"]), data.get("sample_rate"), data.get("validation_range"),
            [{**v, "file": digest(folder / v["file"])} for v in data["validation"]]]


def fingerprint(exe_hash: str, job: dict) -> str:
    """The same only for the same program, job and sound files: the name of the folders of its trainings."""
    data = job["data"]
    folder = Path(data["folder"])
    files = [data["input"], *(row["file"] for split in ("train", "validation") for row in data[split])]
    if job["training"].get("initial_weights"):
        files.append(job["training"]["initial_weights"])    # absolute: it stays as it is
    # the seed is in the name of the folder
    recipe = {**job, "training": {k: v for k, v in job["training"].items() if k != "seed"}}
    known = json.dumps([exe_hash, recipe, [digest(folder / file) for file in files]], sort_keys=True)
    return hashlib.sha256(known.encode()).hexdigest()[:12]


def train(exe: Path, exe_hash: str, job: dict, folder: Path) -> tuple[dict, bool]:
    """Best ESR of each size, and whether it was already there. A finished training is not repeated, an interrupted one goes on from its checkpoint."""
    folder.mkdir(parents=True, exist_ok=True)
    wanted = {"exe": exe_hash, "job": job}
    made_by = folder / "made_by.json"
    if made_by.is_file():
        if json.loads(made_by.read_text("utf-8")) != wanted:
            raise SystemExit(f"{folder}: trained with another program or another job. Choose another --out")
    else:
        if any(folder.iterdir()):
            raise SystemExit(f"{folder}: not empty, and not made by this script. Choose another --out")
        (folder / "job.json").write_text(json.dumps(job, indent=1), "utf-8")
        made_by.write_text(json.dumps(wanted), "utf-8")

    def progress() -> dict:
        file = folder / "progress.json"
        return json.loads(file.read_text("utf-8")) if file.is_file() else {}

    ready = progress().get("status") == "completed"
    if not ready:
        with (folder / "train.log").open("ab") as log:
            code = subprocess.run([str(exe), "train", str(folder)], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode
        if code or progress().get("status") != "completed":
            raise SystemExit(f"{folder}: training not completed (exit code {code}), see train.log")
    history = progress()["esr_history"]
    best = {}
    for side in ("full", "lite"):
        values = [e[side] for e in history if isinstance(e.get(side), (int, float))]
        if values:
            best[side] = min(values)
    return best, ready


def compare(a: list[float], b: list[float]) -> tuple[str, str]:
    """The verdict on B, and the numbers behind it. Ratios, seed by seed: an ESR counts by how many times, not by how much."""
    logs = [math.log(y / x) for x, y in zip(a, b, strict=True)]
    if not any(logs):
        return "identical", "the same ESR with every seed"
    middle = statistics.mean(logs)
    half = T[min(len(logs) - 1, len(T)) - 1] * statistics.stdev(logs) / math.sqrt(len(logs))
    low, high = math.expm1(middle - half), math.expm1(middle + half)
    verdict = "better" if high < 0 else "worse" if low > 0 else "not known"
    return verdict, (f"ESR {math.expm1(middle):+.1%} on average, 95% interval from {low:+.1%} to {high:+.1%}; "
                     f"B lower with {sum(v < 0 for v in logs)} seeds out of {len(logs)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", type=Path)
    parser.add_argument("a", type=Path, help="bolt before the change")
    parser.add_argument("b", type=Path, help="bolt after the change")
    parser.add_argument("--job-b", type=Path, help="another job for B")
    parser.add_argument("--out", type=Path, required=True, help="folder of the trainings, outside the repository")
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    try:
        seeds = [int(s) for s in args.seeds.split(",")]
    except ValueError:
        parser.error("--seeds: integers separated by commas")
    if len(seeds) < 2 or len(set(seeds)) < len(seeds):
        parser.error("--seeds: at least two, all different")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs: at least 1")
    for exe in (args.a, args.b):
        if not exe.is_file():
            parser.error(f"{exe}: not found")
        if not exe.with_name("loudness_input.wav").is_file():
            parser.error(f"{exe}: without loudness_input.wav next to it, it cannot write the model")

    jobs = {"A": load(args.job), "B": load(args.job_b or args.job)}
    exes = {"A": args.a.resolve(), "B": args.b.resolve()}
    hashes = {name: digest(exe) for name, exe in exes.items()}
    if hashes["A"] == hashes["B"] and jobs["A"] == jobs["B"]:
        parser.error("A and B are the same program with the same job: nothing to compare")
    if args.job_b and measured_on(jobs["A"]) != measured_on(jobs["B"]):
        parser.error("the two jobs have different input or validations: their ESR cannot be compared")
    if args.epochs:
        for job in jobs.values():
            job["training"]["epochs"] = args.epochs

    print(f"Up to {2 * len(seeds)} trainings of {jobs['A']['training']['epochs']} epochs (B: {jobs['B']['training']['epochs']}), in {args.out.resolve()}", flush=True)
    names = {name: fingerprint(hashes[name], job) for name, job in jobs.items()}
    for name in names:
        print(f"  {name}: {exes[name]}, folders {names[name]}-seed*", flush=True)
    found = {"A": [], "B": []}
    for seed in seeds:
        for name in ("A", "B"):
            job = {**jobs[name], "training": {**jobs[name]["training"], "seed": seed}}
            began = time.time()
            best, ready = train(exes[name], hashes[name], job, args.out.resolve() / f"{names[name]}-seed{seed}")
            found[name].append(best)
            print(f"  seed {seed:<6} {name}  " + "  ".join(f"{side} {value:.5f}" for side, value in best.items())
                  + ("  (already done)" if ready else f"  ({time.time() - began:.0f} s)"), flush=True)

    result = {"a": {"program": str(exes["A"]), "folders": names["A"]}, "b": {"program": str(exes["B"]), "folders": names["B"]}, "seeds": seeds, "esr": found, "verdict": {}}
    for side in ("full", "lite"):
        if not all(side in best for best in found["A"] + found["B"]):
            continue
        a, b = ([best[side] for best in found[name]] for name in ("A", "B"))
        verdict, why = compare(a, b)
        result["verdict"][side] = {"b": verdict, "why": why}
        print(f"\n{side.capitalize()}: B is {verdict.upper()}\n  {why}")
        for name, values in (("A", a), ("B", b)):
            print(f"  {name}: mean {statistics.mean(values):.5f}, from {min(values):.5f} to {max(values):.5f}")
    (args.out / f"result-{names['A']}-{names['B']}.json").write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
