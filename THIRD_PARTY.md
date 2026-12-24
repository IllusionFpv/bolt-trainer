# Crediti e licenze

Bolt è distribuito con la GPL-3.0 (`LICENSE`). Usa o deriva da:

| Progetto | Cosa | Licenza |
|---|---|---|
| [cpugrad](https://github.com/mikeoliphant/cpugrad) di Mike Oliphant | motore di calcolo (cpugrad e gpugrad), in `deps/cpugrad` dal nostro [fork](https://github.com/IllusionFpv/cpugrad/tree/pnam), ramo `pnam` | MIT |
| nam-cpu-trainer di Mike Oliphant | il modello A2 (`core/a2.h`) | GPL-3.0 |
| [neural-amp-modeler](https://github.com/sdatkinson/neural-amp-modeler) di Steven Atkinson | formato `.nam`, calcolo di loudness e gain, `resources/loudness_input.wav` | MIT (`resources/LICENSE.neural-amp-modeler`) |
| [neural-amp-modeler-parametric](https://github.com/phillipmself/neural-amp-modeler-parametric) di phillipmself | i NAM parametrici e HyperA2 | vedi il progetto |
| [ParaNAM Trainer](https://github.com/DLC86/paranam-trainer) di DLC86 | formato `.pnam`, regole di addestramento e dei pesi iniziali, job che Bolt sa ancora leggere | MIT |

Le dipendenze di cpugrad (NeuralAudio e le sue) hanno le loro licenze nelle rispettive cartelle.
