# Credits and licenses

Bolt is distributed under the GPL-3.0 (`LICENSE`). It uses or derives from:

| Project | What | License |
|---|---|---|
| [cpugrad](https://github.com/mikeoliphant/cpugrad) by Mike Oliphant | compute engine (cpugrad and gpugrad), in `deps/cpugrad` from our [fork](https://github.com/IllusionFpv/cpugrad/tree/pnam), branch `pnam` | MIT |
| nam-cpu-trainer by Mike Oliphant | the A2 model (`core/a2.h`) | GPL-3.0 |
| [neural-amp-modeler](https://github.com/sdatkinson/neural-amp-modeler) by Steven Atkinson | `.nam` format, loudness and gain computation, `resources/loudness_input.wav` | MIT (`resources/LICENSE.neural-amp-modeler`) |
| [neural-amp-modeler-parametric](https://github.com/phillipmself/neural-amp-modeler-parametric) by phillipmself | parametric NAMs and HyperA2 | see the project |
| [ParaNAM Trainer](https://github.com/DLC86/paranam-trainer) by DLC86 | `.pnam` format, training and initial weight rules, jobs that Bolt can still read | MIT |

The dependencies of cpugrad (NeuralAudio and its own) have their licenses in their folders.
