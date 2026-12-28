# SPDX-FileCopyrightText: 2026 IllusionFpv
"""Outputs and gradients of our A2 step against ParaNAM Trainer's Vulkan engine, with the same weights.

With the trainer's Python: python compare_engine.py PATH/a2_step.exe

With PNAM_16BIT=1 in the environment a2_step uses fp16 activations and bf16 gradients: the thresholds are those of their
rounding (measured on 2026-12-23: outputs 3.5e-3, gradients 3.2e-2 with a random error, 4e-4 in the step with MSE).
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
    """The gradient of fast_cpu_loss.spectral_gradient, all in float64."""
    batch, samples = pred.shape
    total = np.zeros((batch, samples))
    for fft, hop, length in RESOLUTIONS:
        pad = fft // 2
        window = np.pad(.5 - .5 * np.cos(2 * np.pi * np.arange(length) / length), ((fft - length) // 2,) * 2)
        source = np.pad(np.arange(samples), pad, mode="reflect")  # which sample each position comes from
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
        # MSE averaged over the batch towards a random target, for the whole step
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
            # MRSTFT: an output close to the target, with a different level per window (the norms are the batch's)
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
        print(f"{channels} channels, {count} weights: outputs {o:.2e}, gradients {g:.2e} (worst {worst:.2e})")
        t = relative(step_ours, step_theirs)
        print(f"  whole step (MSE): gradients {t:.2e}")
        # With 8 channels float32 rounding alone reaches 1e-3 even between ParaNAM Trainer's two engines
        exact = mrstft_reference(pred, goal)
        m, p = relative(spectral_ours, exact), relative(spectral_theirs, exact)
        print(f"  MRSTFT, against the float64 reference: ours {m:.2e}, ParaNAM {p:.2e}")
        # The float32 noise of the log magnitude goes from 2e-4 to 2e-3 depending on the signal, in both engines (measured
        # on 2026-12-23 on 9 signals; gpugrad's path without spectral convergence is as far off as the one with it)
        half = "PNAM_16BIT" in os.environ
        bad = bad or o > (1e-2 if half else 1e-4) or g > (6e-2 if half else 3e-3) or t > 3e-3 or m > 5e-3
    return int(bad)


if __name__ == "__main__":
    sys.exit(main(str(Path(sys.argv[1]).resolve())))
