"""Il job di Bolt (job.json, docs/job.md): modello, pesi iniziali e controlli. Senza scheda, solo Python di serie.

  python check_job.py PERCORSO/bolt.exe [TEMPLATE.json ...]
  python check_job.py PERCORSO/bolt.exe --addestra       un addestramento minuscolo sulla scheda (pochi secondi): fine,
                                                         ripresa, validazioni cambiate, rete cambiata, errore
TEMPLATE.json = {"model": model.json, "template": fast-cpu-template.json} di ParaNAM: il modello scritto da Bolt per le stesse
manopole e la stessa rete deve essere uguale, pesi a parte.
"""

import array
import copy
import json
import math
import random
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

RATE = 48000
RF = 6346


def write_wav(path: Path, samples, rate=RATE, channels=1) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(array.array("h", [int(max(-1, min(1, v)) * 32000) for v in samples]).tobytes())


def make_job(folder: Path) -> dict:
    """Un job piccolo e completo: due manopole (una e' un interruttore), tre catture da 1,5 s."""
    data = folder / "dati"
    data.mkdir(parents=True)
    rng = random.Random(1)
    x = [0.0]
    for _ in range(RATE * 3 // 2 - 1):
        x.append(0.97 * x[-1] + 0.06 * rng.gauss(0, 1))
    write_wav(data / "input.wav", x)
    for name, gain in (("a", 1.0), ("b", 3.0), ("v", 2.0), ("w", 2.5)):
        write_wav(data / f"{name}.wav", [0.5 * math.tanh(gain * v) for v in x])
    write_wav(data / "zero.wav", [0.0] * len(x))
    write_wav(data / "corta.wav", x[:5000])
    write_wav(data / "stereo.wav", x, channels=2)
    write_wav(data / "44.wav", x, rate=44100)
    rate = {"start": 0.004, "factor": 0.994, "every": 20.5}
    return {
        "format": "bolt-job", "version": 1,
        "model": {"type": "hyper-a2", "widths": ["lite", "full"], "hypernetwork": {"hidden": [8], "rank": 2}},
        "controls": [{"name": "Gain", "type": "knob", "min": 0, "max": 10, "default": 5},
                     {"name": "Modo", "type": "switch", "positions": ["uno", "due", "tre"], "default": "due"}],
        "metadata": {"name": "Prova"},
        "data": {"folder": "dati", "input": "input.wav",
                 "train": [{"file": "a.wav", "controls": {"Gain": 1, "Modo": "uno"}},
                           {"file": "b.wav", "controls": {"Gain": 9, "Modo": 2}},
                           {"file": "zero.wav", "controls": {"Gain": 0, "Modo": "uno"}, "mute": True}],
                 "validation": [{"file": "v.wav", "controls": {"Gain": 5, "Modo": "due"}, "range": [-0.5, None]}]},
        "training": {"epochs": 2, "batch": 4, "window": 2048, "network_rate": rate, "hypernetwork_rate": dict(rate, start=0.001),
                     "weight_decay": 4e-5, "clip": 1.0,
                     "loss": {"waveform": "dual_file_esr", "pre_emphasis": 0, "raw_weight": 1, "floor_db": 80, "scale": 1,
                              "spectral_weight": 0.0005}}}


def run(exe, *args):
    return subprocess.run([exe, *map(str, args)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)


# nome, modifica al job, parole che il problema deve contenere
BROKEN = [
    ("chiave sconosciuta", lambda j: j["training"].update(snr_weight=1), ["training", "snr_weight"]),
    ("chiave sconosciuta nella rete", lambda j: j["model"]["hypernetwork"].update(mode="full"), ["mode"]),
    ("versione", lambda j: j.update(version=2), ["version"]),
    ("formato", lambda j: j.update(format="altro"), ["format"]),
    ("manca una voce", lambda j: j["training"].pop("epochs"), ["manca", "epochs"]),
    ("epoche a zero", lambda j: j["training"].update(epochs=0), ["epochs"]),
    ("batch non intero", lambda j: j["training"].update(batch=4.5), ["batch", "intero"]),
    ("numero come testo", lambda j: j["training"].update(batch="4"), ["batch"]),
    ("loss sconosciuta", lambda j: j["training"].update(loss={"waveform": "esr", "spectral_weight": 0}), ["esr"]),
    ("mse coi parametri della doppia", lambda j: j["training"]["loss"].update(waveform="mse"), ["pre_emphasis"]),
    ("finestra corta con la spettrale", lambda j: j["training"].update(window=1024), ["window"]),
    ("larghezza", lambda j: j["model"].update(widths=["nano"]), ["widths"]),
    ("larghezze vuote", lambda j: j["model"].update(widths=[]), ["widths"]),
    ("min e max", lambda j: j["controls"][0].update(min=10), ["Gain", "min"]),
    ("default fuori corsa", lambda j: j["controls"][0].update(default=11), ["Gain", "default"]),
    ("default interruttore", lambda j: j["controls"][1].update(default="sei"), ["Modo", "sei"]),
    ("nome doppio", lambda j: j["controls"][1].update(name="Gain"), ["doppio"]),
    ("tipo di manopola", lambda j: j["controls"][0].update(type="slider"), ["slider"]),
    ("manopola mancante", lambda j: j["data"]["train"][0]["controls"].pop("Gain"), ["train[0]", "Gain"]),
    ("manopola in piu'", lambda j: j["data"]["train"][1]["controls"].update(Tono=1), ["train[1]", "Tono"]),
    ("manopola fuori corsa", lambda j: j["data"]["train"][0]["controls"].update(Gain=12), ["train[0]", "Gain"]),
    ("posizione inesistente", lambda j: j["data"]["train"][0]["controls"].update(Modo=3), ["Modo", "3"]),
    ("muta tra le validazioni", lambda j: j["data"]["validation"][0].update(mute=True), ["validation[0]", "mute"]),
    ("senza validazioni", lambda j: j["data"].update(validation=[]), ["validation"]),
    ("validazioni tutte mute", lambda j: j["data"]["validation"][0].update(file="zero.wav"), ["validation", "mute"]),
    ("validazione corta", lambda j: j["data"]["validation"][0].update(range=[-0.1, None]), ["validation[0]", "campo ricettivo"]),
    ("cattura corta", lambda j: j["data"].update(train_range=[0, 0.25]), ["train[0]", "corta"]),
    ("lunghezze diverse", lambda j: j["data"]["train"][0].update(file="corta.wav"), ["train[0]", "lunghezza"]),
    ("stereo", lambda j: j["data"]["train"][0].update(file="stereo.wav"), ["mono"]),
    ("frequenza", lambda j: j["data"]["train"][0].update(file="44.wav"), ["44100"]),
    ("file che manca", lambda j: j["data"]["train"][0].update(file="nessuno.wav"), ["nessuno.wav"]),
    ("cartella che manca", lambda j: j["data"].update(folder="altrove"), ["altrove"]),
    ("pesi iniziali che mancano", lambda j: j["training"].update(initial_weights="pesi.f32"), ["pesi.f32"]),
    ("dati non oggetto", lambda j: j.update(data=[]), ["data"]),
    ("allenamento non oggetto", lambda j: j.update(training=3), ["training"]),
    ("manopole non lista", lambda j: j.update(controls={}), ["controls"]),
]


class Tests:
    def __init__(self):
        self.failed = 0
        self.count = 0

    def __call__(self, name, good, detail=""):
        self.count += 1
        if not good:
            self.failed += 1
            print(f"NO  {name} {detail}")


def differences(a, b, where=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in sorted({*a, *b}) for x in ([f"{where}.{k}"] if (k in a) != (k in b) else differences(a[k], b[k], f"{where}.{k}"))]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in differences(u, v, f"{where}[{i}]")]
    return [] if a == b else [f"{where}: {str(a)[:50]} / {str(b)[:50]}"]


def from_paranam(model: dict, base: dict) -> dict:
    """Il job di Bolt con la rete e le manopole di un model.json."""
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
    """Pesi iniziali: limiti e ampiezza di ogni gruppo di tensori della rete di base, ultimo strato a zero, ancora."""
    weights = template["model"]["weights"]
    for sub, shapes in zip(template["model"]["config"]["submodels"], template["shapes"]):
        layer = sub["config"]["layers"][0]
        c, at = layer["channels"], sub["weight_offset"]
        groups = {}

        def take(group, count, fan):
            nonlocal at
            groups.setdefault(group, []).extend(v * math.sqrt(fan) for v in weights[at:at + count])
            at += count

        take("ingresso", c, 1)
        for k in layer["kernel_sizes"]:
            for group, count, fan in (("conv", c * c * k, c * k), ("bias", c, c * k), ("mixer", c, 1), ("1x1", c * c, c), ("bias", c, c)):
                take(group, count, fan)
        take("testa", 16 * c, 16 * c)
        take("bias", 1, 16 * c)
        for group, values in groups.items():
            spread = math.sqrt(3 * sum(v * v for v in values) / len(values))
            test(f"{name} {sub['name']} {group}", max(map(abs, values)) <= 1.000001 and abs(spread - 1) < 4 / math.sqrt(len(values)), spread)
        test(f"{name} {sub['name']} scala", abs(weights[at] - 0.01) < 1e-8)
        at += 1
        for i, shape in enumerate(shapes):
            count = math.prod(shape)
            values = weights[at:at + count]
            at += count
            if i >= len(shapes) - 2:
                test(f"{name} {sub['name']} ultimo strato", not any(values))
            else:
                test(f"{name} {sub['name']} strato {i}", 0 < max(map(abs, values)) <= 1.000001 / math.sqrt(shapes[i - i % 2][1]))
        pos = at
        for t in sub["config"]["hypernet"]["delta_map"]:
            if t["mode"] == "full":
                test(f"{name} ancora piena", not any(weights[pos:pos + t["numel"]]))
                pos += t["numel"]
                continue
            r, out, rest = t["rank"], t["out_features"], t["rest_features"]
            u, v = weights[pos:pos + out * r], weights[pos + out * r:pos + r * (out + rest)]
            pos += r * (out + rest)
            good = all(any(u[k::r]) == (k % 2 == 0) and any(v[k * rest:(k + 1) * rest]) == (k % 2 == 1) for k in range(r))
            test(f"{name} ancora alternata {t['name']}", good)
        anchor = [v for v in weights[at:pos] if v]
        spread = math.sqrt(sum(v * v for v in anchor) / len(anchor))
        test(f"{name} ampiezza ancora", abs(spread / 0.01 - 1) < 4 / math.sqrt(2 * len(anchor)), spread)
        test(f"{name} conto dei pesi", pos == sub["weight_offset"] + sub["weight_count"])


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

        def model(job, name="modello.json"):
            file.write_text(json.dumps(job), "utf-8")
            r = run(exe, "train", file, "--modello", folder / name)
            return json.loads((folder / name).read_text("utf-8")) if r.returncode == 0 else {"errore": r.stderr}

        r, answer = check(good)
        test("job buono", r.returncode == 0 and answer["ok"], answer)
        test("cartella dei dati da comando", run(exe, "check", folder, "--data", folder / "dati").returncode == 0)
        for name, change, words in BROKEN:
            job = copy.deepcopy(good)
            change(job)
            r, answer = check(job)
            text = " ".join(answer["problems"])
            test(name, r.returncode == 3 and answer["ok"] is False and all(w in text for w in words), answer)
        both = copy.deepcopy(good)
        both["training"]["batch"], both["controls"][0]["min"], both["model"]["widths"] = 0, 10, []
        test("problemi raccolti tutti", len(check(both)[1]["problems"]) >= 3)
        file.write_text("{ non json", "utf-8")
        test("json rotto", run(exe, "check", folder).returncode == 3)
        for args in ((), ("train",), ("check", folder, "--epochs", "3"), ("train", folder, "--epochs", "x"), ("train", folder, "--boh", "1"),
                     ("train", folder, "--gpus", "5"), ("train", folder, "--epochs")):
            test(f"comando sbagliato {args[:1]}{args[2:]}", run(exe, *args).returncode == 2)
        test("versione", run(exe, "--version").returncode == 0)

        first, again = model(good), model(good, "altro.json")
        test("stesso seme, stessi pesi", first == again and "model" in first, first.get("errore"))
        other = copy.deepcopy(good)
        other["training"]["seed"] = 1
        test("altro seme, altri pesi", model(other)["model"]["weights"] != first["model"]["weights"])
        check_weights(test, "prova", first)

        count = len(first["model"]["weights"])
        values = array.array("f", [i / count for i in range(count)])
        (folder / "pesi.f32").write_bytes(values.tobytes())
        given = copy.deepcopy(good)
        given["training"]["initial_weights"] = "pesi.f32"
        test("pesi iniziali da file", model(given)["model"]["weights"] == list(values))

        for path in templates:
            source = json.loads(Path(path).read_text("utf-8"))
            ours, theirs = model(from_paranam(source["model"], good)), source["template"]
            name = Path(path).stem
            if "model" not in ours:
                test(name, False, ours)
                continue
            test(f"{name}: numero di pesi", len(ours["model"]["weights"]) == len(theirs["model"]["weights"]))
            check_weights(test, name, ours)
            for t in (ours, theirs):
                t["model"].pop("weights")
            found = differences(theirs["model"], ours["model"]) + differences(theirs["shapes"], ours["shapes"])
            test(f"{name}: modello come ParaNAM", not found, found[:5])
    return test


def training(exe) -> Tests:
    test = Tests()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "job"
        job = make_job(folder)
        file, progress, model = folder / "job.json", folder / "progress.json", folder / "model.pnam"

        def train(*args):
            file.write_text(json.dumps(job), "utf-8")
            r = run(exe, "train", folder, *args)
            return r, json.loads(progress.read_text("utf-8")) if progress.exists() else {}

        r, p = train()
        test("addestramento", r.returncode == 0 and p.get("status") == "completed" and p.get("completed_epoch") == 2, r.stderr or p)
        test("passi", p.get("global_step") == 2 * p.get("train_batches", 0) > 0, p.get("global_step"))
        test("uscite", sorted(f.name for f in folder.iterdir()) == ["checkpoint.bin", "dati", "job.json", "model.pnam", "progress.json"],
             [f.name for f in folder.iterdir()])
        payload = json.loads(model.read_text("utf-8"))
        test("metadati", payload["metadata"]["name"] == "Prova" and "loudness" in payload["metadata"]
             and payload["metadata"]["training"]["recipe"]["batch"] == 4)
        best = p["best_esr"]

        model.unlink()  # il modello migliore sta anche nel checkpoint
        job["training"]["epochs"] = 3
        r, p = train()
        test("ripresa", r.returncode == 0 and "Ripresa dall'epoca 2" in r.stdout and p["completed_epoch"] == 3 and model.exists(), r.stdout + r.stderr)
        test("cronologia", [e["epoch"] for e in p["esr_history"]] == [1, 2, 3] and p["best_esr"] <= best)

        job["data"]["validation"] = [{"file": "w.wav", "controls": {"Gain": 7, "Modo": "tre"}}]
        r, p2 = train()
        test("validazioni cambiate", "rimisurato" in r.stdout and r.returncode == 0, r.stdout + r.stderr)
        again = json.loads(model.read_text("utf-8"))["metadata"]["training"]["validation_esr_full"]
        test("ESR rimisurato", math.isfinite(again) and again != p["best_esr"], again)

        job["controls"][0]["max"] = 11
        r, p = train()
        test("rete diversa rifiutata", r.returncode == 3 and p["status"] == "failed" and "error" in p, r.stderr)
        job["controls"][0]["max"] = 10
        job["training"]["epochs"] = 4
        r, p = train()
        test("dopo l'errore riparte", r.returncode == 0 and p["status"] == "completed" and "error" not in p, r.stderr)

        # una rete sola, 16 bit, da zero in un'altra cartella
        other = Path(tmp) / "solo"
        job = make_job(other)
        job["model"]["widths"], job["training"]["half_precision"] = ["full"], True
        folder, file, progress = other, other / "job.json", other / "progress.json"
        r, p = train("--epochs", 1)
        payload = json.loads((other / "model.pnam").read_text("utf-8")) if r.returncode == 0 else {}
        test("solo Full a 16 bit", payload.get("architecture") == "HyperWaveNet" and p["esr_history"][0]["lite"] is None, r.stderr)
    return test


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    program = str(Path(sys.argv[1]).resolve())  # Windows non lancia un percorso relativo con le barre /
    result = training(program) if sys.argv[2:] == ["--addestra"] else reading(program, sys.argv[2:])
    print(f"{result.count - result.failed} su {result.count}")
    raise SystemExit(int(result.failed > 0))
