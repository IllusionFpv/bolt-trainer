"""Passi di addestramento di pnam_train contro il worker nativo del ParaNAM Trainer, sugli stessi batch del job vero.

Confronta i gradienti dei parametri al primo passo e i parametri dopo tutti i passi (loss, ipernetwork, Adam e
andamento del passo). Col Python del trainer:
  python compare_train.py PERCORSO/pnam_train.exe JOB DATI
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from paranam.fast_cpu_loss import capture_loss_scales, file_energies, rates_for_update, spectral_gradient, waveform_gradient
from paranam.fast_cpu_training import Model, active_adam_views, controls, optimize
from paranam.vulkan_model import VulkanA2

RF = 6346
STEPS = 8  # catture diverse; poi alcune ripetute


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main(exe: str, job: str, data_dir: str) -> int:
    job, data_dir = Path(job), Path(data_dir)
    spec = json.loads((job / "spec.json").read_text("utf-8"))
    template = json.loads((job / "fast-cpu-template.json").read_text("utf-8"))
    options = spec["preferences"]["advanced_training"]
    learning, batch, ny = spec["learning"], spec["preferences"]["batch_size"], options["ny"]
    model = Model(template)
    specs = model.payload["config"].get("params", [])
    static = bool(spec.get("static_captures"))
    views = active_adam_views(model.params, template["inactive_adam_spans"]) if template.get("inactive_adam_count") else None
    synthetic = set(learning.get("synthetic_mute_train_indices", []))

    def load(index):
        row = {**spec["data"].get("common", {}), **spec["data"]["train"][index]}
        x, rate = sf.read(data_dir / Path(row["x_path"]).name, dtype="float32")
        y, _ = sf.read(data_dir / Path(row["y_path"]).name, dtype="float32")
        mark = slice(*(None if row.get(k) is None else round(rate * row[k]) for k in ("start_seconds", "stop_seconds")))
        assert not row.get("delay")
        x, y = x[mark], y[mark]
        if static:  # come il worker: uscita a -18 dBFS
            y = y * float(10**(-18/20) / np.sqrt(np.mean(y**2, dtype=np.float64)))
        return x, y, controls(row, specs)

    energies = [None] * len(spec["data"]["train"])
    if learning.get("waveform_loss", "mse") != "mse":
        energies = file_energies([load(i)[1] for i in range(len(energies))], synthetic,
                                 learning.get("dual_pre_emphasis", .85), learning.get("dual_floor_db", 30.))
    rng = np.random.default_rng(7)
    picks = [int(i) for i in rng.choice(len(spec["data"]["train"]), STEPS - 1, replace=static)]
    picks.append(min(synthetic) if synthetic else 0)  # anche una muta sintetica, se c'è
    # catture già viste, con altre finestre: pnam_train riusa i comandi registrati per la cattura
    picks += [picks[0], picks[-1], picks[1], picks[0]]
    batches = []
    for index in picks:
        count = (len(load(index)[0]) - RF - ny) // ny + 1
        batches.append((index, [int(p) * ny for p in rng.choice(count, batch, replace=False)]))

    nets = [VulkanA2(c, ny, batch, model.scales[i]) for i, c in enumerate((3, 8))]
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in model.params]
    base_rates = (options["learning_rate"], options.get("hypernetwork_learning_rate", options["learning_rate"]))
    clip = learning.get("trainer", {}).get("gradient_clip_val")
    first = None
    for step, (index, positions) in enumerate(batches):
        x, y, p = load(index)
        weights = model.forward(p)
        inputs = np.stack([x[at:at + RF + ny] for at in positions])
        targets = np.stack([y[at + RF:at + RF + ny] for at in positions])
        scale, spectral_scale = capture_loss_scales(y, learning, index in synthetic)
        acoustic = []
        for side, net in enumerate(nets):
            pred = np.array(net.forward(np.tile(weights[side], (batch, 1)), inputs))[:batch]
            gradient = waveform_gradient(pred, targets, learning, energies[index], index in synthetic, scale)
            if index not in synthetic:
                gradient += spec["model"]["loss"]["mrstft_weight"] * spectral_scale * spectral_gradient(pred, targets)
            acoustic.append(np.array(net.backward(np.ascontiguousarray(gradient, np.float32))).sum(axis=0))
        gradients = model.backward(acoustic)
        if first is None:
            first = np.concatenate([g.ravel() for g in gradients]).astype(np.float64)
        audio, hyper = rates_for_update(spec["model"].get("lr_scheduler"), base_rates, 0, step)
        rates = [audio if i == 0 else hyper for group in model.groups for i in range(len(group))]
        optimize(model.params, gradients, moments, step + 1, rates, spec["model"]["optimizer"], clip, active_views=views)

    start = np.concatenate([v.ravel() for v in Model(template).params]).astype(np.float64)
    theirs = np.concatenate([v.ravel() for v in model.params]).astype(np.float64)

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "batches.txt").write_text("".join(f"{i} {' '.join(map(str, at))}\n" for i, at in batches), "utf-8")
        subprocess.run([exe, str(job), "--dati", str(data_dir), "--check", str(d)], check=True)
        grad = np.fromfile(d / "grad1.f32", np.float32).astype(np.float64)
        ours = np.fromfile(d / "params.f32", np.float32).astype(np.float64)

    g, moved = relative(grad, first), relative(ours - start, theirs - start)
    print(f"{len(first)} parametri | gradienti al primo passo: {g:.2e} | spostamento dei parametri dopo {len(batches)} passi: {moved:.2e}")
    # Adam porta ogni parametro a passi quasi uguali: i gradienti vicini a zero cambiano segno per il solo arrotondamento
    return int(g > 1e-2 or moved > 0.1)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
