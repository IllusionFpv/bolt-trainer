"""Uscite e gradienti del nostro passo A2 contro il motore Vulkan del ParaNAM Trainer, a parità di pesi.

Col Python del trainer: python compare_engine.py PERCORSO/a2_step.exe

Con PNAM_16BIT=1 nell'ambiente a2_step usa attivazioni fp16 e gradienti bf16: le soglie sono quelle del loro
arrotondamento (misurato il 2026-12-23: uscite 3,5e-3, gradienti 3,2e-2 con errore casuale, 4e-4 nel passo con MSE).
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from paranam.vulkan_model import RECEPTIVE_FIELD, VulkanA2, VulkanSpectral

BATCH, FRAMES, SCALE = 16, 8192, 0.01
RESOLUTIONS = ((1024, 120, 600), (2048, 240, 1200), (512, 50, 240))


def mrstft_reference(pred, target):
    """Il gradiente di fast_cpu_loss.spectral_gradient, tutto in float64."""
    batch, samples = pred.shape
    total = np.zeros((batch, samples))
    for fft, hop, length in RESOLUTIONS:
        pad = fft // 2
        window = np.pad(.5 - .5 * np.cos(2 * np.pi * np.arange(length) / length), ((fft - length) // 2,) * 2)
        source = np.pad(np.arange(samples), pad, mode="reflect")  # da quale campione viene ogni posizione
        at = np.arange(0, len(source) - fft + 1, hop)[:, None] + np.arange(fft)
        spectrum = np.fft.rfft(pred.astype(np.float64)[:, source][:, at] * window)
        goal = np.maximum(np.abs(np.fft.rfft(target.astype(np.float64)[:, source][:, at] * window)), 1e-4)
        magnitude = np.sqrt(np.maximum(np.abs(spectrum) ** 2, 1e-8))
        difference = magnitude - goal
        norm, goal_norm = np.linalg.norm(difference), np.linalg.norm(goal)
        derivative = (np.sign(difference) / magnitude / difference.size + difference / (norm * goal_norm)) / magnitude
        adjoint = spectrum * np.where(np.abs(spectrum) ** 2 < 1e-8, 0, derivative)
        adjoint[..., 0] *= 2
        adjoint[..., -1] *= 2
        frames = np.fft.irfft(adjoint, n=fft) * window * (fft / 2)
        for b in range(batch):
            np.add.at(total[b], source[at], frames[b])
    return total / len(RESOLUTIONS)


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main(exe: str) -> int:
    rng = np.random.default_rng(1)
    bad = False
    for channels in (3, 8):
        theirs = VulkanA2(channels, FRAMES, BATCH, SCALE)
        count = theirs.count
        weights = (rng.standard_normal(count) * 0.2).astype(np.float32)
        inputs = (rng.standard_normal((BATCH, FRAMES + RECEPTIVE_FIELD)) * 0.2).astype(np.float32)
        error = (rng.standard_normal((BATCH, FRAMES)) * 1e-3).astype(np.float32)

        out_theirs = np.array(theirs.forward(np.tile(weights, (BATCH, 1)), inputs))
        grad_theirs = np.array(theirs.backward(error)).astype(np.float64).sum(axis=0)
        # MSE media sul batch verso un bersaglio casuale, per il passo intero
        target = (rng.standard_normal((BATCH, FRAMES + RECEPTIVE_FIELD)) * 0.2).astype(np.float32)
        out_again = np.array(theirs.forward(np.tile(weights, (BATCH, 1)), inputs))[:BATCH]
        mse = (out_again - target[:, RECEPTIVE_FIELD:]) * np.float32(2 / (FRAMES * BATCH))
        step_theirs = np.array(theirs.backward(mse)).astype(np.float64).sum(axis=0)

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            weights.tofile(d / "weights.f32")
            inputs.tofile(d / "inputs.f32")
            error.tofile(d / "doutput.f32")
            target.tofile(d / "target.f32")
            # MRSTFT: un'uscita vicina al bersaglio e con livelli diversi per finestra (le norme sono del batch)
            goal = target[:, RECEPTIVE_FIELD:]
            pred = (goal * np.linspace(0.05, 1.5, BATCH, dtype=np.float32)[:, None]
                    + rng.standard_normal(goal.shape).astype(np.float32) * 0.01).astype(np.float32)
            pred.tofile(d / "pred.f32")
            spectral_theirs = VulkanSpectral(FRAMES, BATCH).gradient(pred, goal).astype(np.float64)
            subprocess.run([exe, str(channels), str(BATCH), str(FRAMES), str(d)], check=True)
            out_ours = np.fromfile(d / "outputs.f32", np.float32).reshape(BATCH, FRAMES)
            grad_ours = np.fromfile(d / "gradient.f32", np.float32).astype(np.float64)
            step_ours = np.fromfile(d / "step_gradient.f32", np.float32).astype(np.float64)
            spectral_ours = np.fromfile(d / "spectral.f32", np.float32).astype(np.float64).reshape(BATCH, FRAMES)

        o, g = relative(out_ours, out_theirs[:BATCH]), relative(grad_ours, grad_theirs)
        worst = np.abs(grad_ours - grad_theirs).max() / np.abs(grad_theirs).max()
        print(f"{channels} canali, {count} pesi: uscite {o:.2e}, gradienti {g:.2e} (peggiore {worst:.2e})")
        t = relative(step_ours, step_theirs)
        print(f"  passo intero (MSE): gradienti {t:.2e}")
        # A 8 canali l'arrotondamento float32 da solo arriva a 1e-3 anche fra i due motori del ParaNAM Trainer
        exact = mrstft_reference(pred, goal)
        m, p = relative(spectral_ours, exact), relative(spectral_theirs, exact)
        print(f"  MRSTFT, contro il riferimento float64: nostra {m:.2e}, ParaNAM {p:.2e}")
        # Il rumore float32 della log-magnitudine va da 2e-4 a 2e-3 secondo il segnale, in tutti e due i motori (misurato
        # il 2026-12-23 su 9 segnali; il percorso senza convergenza spettrale di gpugrad sbaglia quanto quello con)
        half = "PNAM_16BIT" in os.environ
        bad = bad or o > (1e-2 if half else 1e-4) or g > (6e-2 if half else 3e-3) or t > 3e-3 or m > 5e-3
    return int(bad)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
