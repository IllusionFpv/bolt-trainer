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
| 4 | Another conditioner in place of the hypernetwork | `FiLMA2 Neural`, `FiLMA2 Linear` | to do |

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

FiLM makes the weights from the controls with an affine change of each channel, instead of the hypernetwork. Bolt computes the conditioner
on the processor (`Branch` in `core/hypernet.h`), so a module needs no kernel. Needed:

- an interface with what `Branch` does: parameters and their initial values, controls to weights, gradient of the weights to
  gradient of the parameters, which learning rate each group has;
- one set of parameters for both networks: with FiLM the Lite is the first channels of the Full, so the two gradients are summed.
  Bolt has two separate branches;
- its layout in the job, in `checkpoint.bin` and in the `.pnam`, and the same in `bolt eval` and `stability`.

## Inside the engine

No module can do these: they change something that Bolt already has.

| Option | What to do |
|---|---|
| `a2_activation`: `Fasttanh` | the activation of the network becomes a choice of the job; export and `bolt eval` too |
| `checkpoint_method`, `checkpoint_alpha`, `train_esr_every` | measure the ESR on the training captures too, and keep more than one candidate |

## The names of the modules

`core/job.h` turns `dual_file_esr_level` into the module `rms_level`: the engine should not know the names of modules it does not
have. When that module moves to ParaNAM Trainer, its job asks for it like for any other, in `learning.bolt_modules`, with
`waveform_loss` set to `dual_file_esr`, and the translation goes away. In Bolt stay minimal modules, as examples and for the tests.
