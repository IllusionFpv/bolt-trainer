# The hooks

Bolt is the engine. A function that only ParaNAM Trainer needs is a module and stays in its repository (README.md, "Modules of another
project"). In Bolt goes only what a module cannot do from outside: the hooks here, and the options that are inside the engine.
Read from ParaNAM Trainer 0.11.0 (`38ee358`).

## Hooks

| | Hook | For | State |
|---|---|---|---|
| 1 | A term added to the loss: [loss_module.h](loss_module.h) | RMS level loss (`dual_file_esr_level`) | done |
| 2 | A loss in place of the waveform loss | `segment_esr` | done; the module is to be written |
| 3 | A filter after the network | `trainable_ir_taps` | to do |
| 4 | Another conditioner in place of the hypernetwork: [conditioner_module.h](conditioner_module.h) | `FiLMA2 Neural`, `FiLMA2 Linear` | done; the module is to be written |

Every hook follows the rules of [README.md](README.md): with no module attached, same results to the last bit, same speed.

### 2. In place of the waveform loss

How it works: [AGENTS.md](AGENTS.md), "In place of the waveform loss". Example: [tests/modules/window_mse](../tests/modules/window_mse).
What Segment ESR needs is there: a factor for each window, the target in the kernel, `muteWeight / medianPower` for the silent captures.

### 3. A filter after the network

A causal FIR of up to 8192 taps, the first fixed to 1, the others trained. Needed:

- a module with weights of its own, for each of Lite and Full: initial values, learning rate, place in Adam and in `checkpoint.bin`;
- forward and backward between the network and the loss, also in the validation and in the measure of the loudness;
- a longer receptive field. In Bolt it is a constant (`ReceptiveField`, 6346), used for windows, data and validation;
- its part of the exported model (a `Linear` after the network), and `bolt eval`, `stability` and `loudness` that can play it.

ParaNAM Trainer never uses it on parametric models.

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
