# Credits and licenses

Bolt is distributed under the GPL-3.0 (`LICENSE`). It uses or derives from:

| Project | What | License |
|---|---|---|
| [cpugrad](https://github.com/mikeoliphant/cpugrad) by Mike Oliphant | compute engine (cpugrad and gpugrad), in `deps/cpugrad` from our [fork](https://github.com/IllusionFpv/cpugrad/tree/pnam), branch `pnam` | MIT |
| nam-cpu-trainer by Mike Oliphant | the A2 model (`core/a2.h`) | GPL-3.0 |
| [cpugrad-PNAM](https://github.com/DLC86/cpugrad-PNAM) by DLC86 | its 20 commits are in our fork of cpugrad (`deps/cpugrad`): Adam, HyperA2, FiLM and a trainable FIR on the GPU, residual FFT in the MRSTFT, packed and cooperative convolutions, 16-bit audio, uploads ahead of time, AMX, kernels of the program in the build. The kernel of the RMS level loss (`modules/rms_level/rms_level.comp`) | MIT |
| [PNAM-Engine](https://github.com/DLC86/PNAM-Engine) by DLC86 | training on the processor (`core/cpu_a2.h`): how the gradients of cpugrad go back in the order of the weights | GPL-3.0 |
| [neural-amp-modeler](https://github.com/sdatkinson/neural-amp-modeler) by Steven Atkinson | `.nam` format, loudness and gain computation, `resources/loudness_input.wav` | MIT (`resources/LICENSE.neural-amp-modeler`) |
| [neural-amp-modeler-parametric](https://github.com/phillipmself/neural-amp-modeler-parametric) by phillipmself | parametric NAMs and HyperA2 | MIT |
| [ParaNAM Trainer](https://github.com/DLC86/paranam-trainer) by DLC86 | `.pnam` format and export, hypernetwork and Adam (`core/hypernet.h`), choice of the best epoch (`core/selection.h`), training and initial weight rules, jobs that Bolt can still read | MIT |

Only in the zip for macOS, as they come in LunarG's [Vulkan SDK](https://vulkan.lunarg.com) (their licenses are in `resources/licenses-macos`):

| Project | What | License |
|---|---|---|
| [Vulkan-Loader](https://github.com/KhronosGroup/Vulkan-Loader) by Khronos | finds the driver | Apache-2.0 |
| [MoltenVK](https://github.com/KhronosGroup/MoltenVK) by Khronos, with SPIRV-Cross, SPIRV-Tools and cereal inside | driver, Vulkan on Metal | Apache-2.0, cereal BSD-3-Clause |
| [KosmicKrisp](https://docs.mesa3d.org/drivers/kosmickrisp.html) by LunarG and Google, part of Mesa | driver, Vulkan on Metal | MIT |

Ideas used here, without their code:

- [ParametricNAM-Capture](https://github.com/Faverooo/ParametricNAM-Capture) by Faverooo: the Dual File ESR loss.
- [auraloss](https://github.com/csteinmetz1/auraloss) by Christian J. Steinmetz and Joshua D. Reiss: the multi-resolution
  spectral loss (MRSTFT), computed here by cpugrad.

The dependencies of cpugrad (NeuralAudio and its own) have their licenses in their folders.
