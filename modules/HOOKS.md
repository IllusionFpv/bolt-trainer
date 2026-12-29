# The hooks

Bolt is the engine. A function that only ParaNAM Trainer needs is a module and stays in its repository (README.md, "Modules of another
project"). In Bolt goes only what a module cannot do from outside: the hooks here, and the options that are inside the engine.
Read from ParaNAM Trainer 0.11.0 (`38ee358`).

## Hooks

| | Hook | For | State |
|---|---|---|---|
| 1 | A term added to the loss: [loss_module.h](loss_module.h) | RMS level loss (`dual_file_esr_level`) | done |
| 2 | A loss in place of the waveform loss | `segment_esr` | done; the module is to be written |
| 3 | A filter after the network: [filter_module.h](filter_module.h) | `trainable_ir_taps` | done; the module is to be written |
| 4 | Another conditioner in place of the hypernetwork: [conditioner_module.h](conditioner_module.h) | `FiLMA2 Neural`, `FiLMA2 Linear` | done; the module is to be written |

Every hook follows the rules of [README.md](README.md): with no module attached, same results to the last bit, same speed.

### 2. In place of the waveform loss

How it works: [AGENTS.md](AGENTS.md), "In place of the waveform loss". Example: [tests/modules/window_mse](../tests/modules/window_mse).
What Segment ESR needs is there: a factor for each window, the target in the kernel, `muteWeight / medianPower` for the silent captures.

### 3. A filter after the network

How it works: [AGENTS.md](AGENTS.md), "A filter after the network". Example: [tests/modules/echo](../tests/modules/echo).
What the trainable IR needs is there. The definition to follow is `paranam/trainable_ir.py`:

- a causal FIR of 2 to 8192 taps, the first fixed to 1: `Weights()` and `Context()` are both the taps minus one, and all start from 0;
- the kernel is already in cpugrad: `trainable_fir.comp`, with `OP` 0 forward, 1 gradient of the input, 2 gradient of the taps;
- on the processor a long IR wants an FFT, as `_FFTIR` does;
- `architecture` is `Sequential`: the `WaveNet`, then a `Linear` whose weights are the 1 and the taps. The length is in the model, so the module
  needs no options.

### 4. Another conditioner

How it works: [AGENTS.md](AGENTS.md), "Another conditioner". Example: [tests/modules/same_hypernet](../tests/modules/same_hypernet).
What FiLM needs is there. The definition to follow is `FilmBranch` and `Conditioner` in `paranam/fast_cpu_model.py`:

- the base is that of the Full, the Lite is made of its first 3 channels: a single parameter for both, and in `Backward()` the gradient
  of the Lite is added to that of the Full;
- the anchor at the end of the weights is reserved, all zeros: it is not a parameter, but `Export()` writes it;
- `architecture` is `FiLMA2`; neural or linear is in `config.film.conditioning` of each width.

## The names of the modules

`core/job.h` turns `dual_file_esr_level` into the module `rms_level`: the engine should not know the names of modules it does not
have. When that module moves to ParaNAM Trainer, its job asks for it like for any other, in `learning.bolt_modules`, with
`waveform_loss` set to `dual_file_esr`, and the translation goes away. In Bolt stay minimal modules, as examples and for the tests.
