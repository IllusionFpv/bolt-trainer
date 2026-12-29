# Writing a module for Bolt

For whoever writes one, person or coding agent. [README.md](README.md) says what the modules are, [OPTIONS.md](OPTIONS.md) which options
of ParaNAM Trainer are still missing.

## Before starting

- **Work only inside the folder of your module**, `NAME/`: in Bolt's `modules/`, or in the modules folder of your own project (README.md,
  "Modules of another project"). Bolt finds it by itself. If something else in Bolt has to change, the interface is not enough: stop and
  open an issue on Bolt; the interface is changed there first, on its own.
- For a module that goes into Bolt: one for each pull request, towards the branch `modules`.
- Code taken from another project keeps its copyright line, its license and a link. Bolt is GPL-3.0-only: MIT code can come in.

## Rules that are checked

1. **Off means absent.** A job that does not ask for the module gives the same ESR and the same `checkpoint.bin` as before, to the
   last bit, at the same speed. So: no new branch, constant or buffer in the kernels and in the step of the others.
2. **Nothing is ignored in silence.** A value the module cannot do is refused by `bolt check`, with the name of its key.
3. **The definition is in one place**, the comment at the top of the class: the formula, its units, what is averaged over what, what
   happens with silent captures. If it comes from ParaNAM Trainer, the file and the version it was read from.
4. **The test does not copy the kernel.** It compares the gradients, of the GPU and of the processor, with the derivative of the loss, computed on the CPU in double.

## How a module presents itself: `Declared`

`NAME/NAME.h` defines `pnam::modules::NAME::Declared`, a [`Module`](module.h): title, one line of description, whether it is also for static
models, the options (name, limits, default, unit, description) and the function that makes it from their values. The name of the module is
that of the folder: `a-z`, `0-9` and `_`.

From there Bolt reads `training.modules.NAME` in the job, refuses wrong values and unknown options, shows the module on the screen and in
`bolt help modules`, and writes it in the metadata of the model. In a job of ParaNAM Trainer (`spec.json`) the same object goes in
`learning.bolt_modules`: `{"NAME": {"OPTION": number}}`. Options are numbers: for yes or no use 0 and 1.

## A term of the loss: `LossModule`

Interface: [loss_module.h](loss_module.h). Example to copy: [rms_level](rms_level).

At every step, for a batch of windows that all come from one capture:

| | Where | What the module does |
|---|---|---|
| 1 | CPU | `Prepare(batch, table)`: from the targets, `WordsPerWindow()` floats for each window |
| 2 | GPU | the network runs, then the waveform loss **writes** the gradient |
| 3 | GPU | the commands of `Record()`: the module **adds** its gradient |
| 4 | GPU | the MRSTFT adds its own, then the backward pass |

When the training is on the processor, `AddGradient()` takes the place of `Record()`: the same gradient in C++, one window at a time.

What to know:

- **`Record()` runs once per capture, not at every step.** The commands are kept and sent again. Whatever changes from step to step
  goes through the table; the push constants are only for what stays the same during the whole training (offsets, sizes).
- **Offsets count floats** from the start of the arena. Sample `t` of window `w` is `arena[offset + w * stride + t]`. Output and
  gradient are 32-bit even when the training is at 16.
- **One workgroup per window:** `gl_WorkGroupID.y` is the window. `Dispatch()` already puts a barrier between a kernel and the next.
- **`batch.targets` is always the whole batch.** With two GPUs each one gets its half of the table and `windows` is the half: a mean
  over the batch is computed in `Prepare()`, never in the kernel.
- **`batch.mute`:** a synthetic silent capture. A zero factor in the table leaves it out.
- **The gradient is that of the loss of the batch**, mean included. Bolt sums it over the windows and does not divide again.
- **`AddGradient()` and the kernel must agree.** Several threads call it together, each on its own window; `table` holds the numbers of
  that window only.
- The same object serves Lite, Full, both GPUs and the threads: its functions are `const` and keep nothing.

### In place of the waveform loss

With `replacesWaveform` = true at the end of `Declared`, Bolt does not compute its waveform loss: the gradient starts from zero and the
module adds its own. Example to copy: [tests/modules/window_mse](../tests/modules/window_mse), Bolt's MSE written as a module.

- One for each job, and the job must ask for `mse`: anything else is refused.
- **The target** is not in the arena. In the kernel, sample `t` of window `w` is `data[arenaWords[targetOffsets + w] + targetShift + t]`;
  the two numbers are in `LossPlaces`. On the processor it is `at.target[t]`. Every module gets them, also those that only add.
- **`batch.scale`** is the factor that Bolt's MSE would have for this capture: its level, its noise, the weight of a silent one. A module
  that does not use it says so in its definition.
- **Silent captures have no energy to divide by.** `batch.muteWeight` is the weight in the job, `batch.medianPower` the median of the mean
  squares of the real captures: `muteWeight / medianPower` is what ParaNAM Trainer puts in front of the MSE there.

## Another conditioner: `ConditionerModule`

From the controls to the weights of the network, in place of the hypernetwork. Interface: [conditioner_module.h](conditioner_module.h). Example:
[tests/modules/same_hypernet](../tests/modules/same_hypernet), Bolt's own hypernetwork through the hook (it takes the calculations from `core/`, a
real module has its own). It works on the processor, once for each step, also when the training is on the card: **no kernels**.

`Declared` has null for `makeLoss`, false for `replacesWaveform`, then the function that makes it and its `architecture`:

```cpp
inline const Module Declared = { "FiLM", "one line", false, {}, nullptr, false,
    [](std::span<const double> values, const ConditionerSource& source) -> std::unique_ptr<ConditionerModule> { ... }, "FiLMA2" };
```

| | What the module does | What Bolt does |
|---|---|---|
| Constructor | reads the weights and the `config` of each width, fills `params`; throws if it cannot do that model | takes them from the model in the job, or from the `.pnam` to play |
| `Forward()` | the weights of the network at these controls | the network, the loss, the validation, the loudness |
| `Backward()` | from the gradient of the weights to that of `params` | clipping, Adam, learning rates, `checkpoint.bin`, resuming |
| `Export()` | the weights of a width, as it read them | the `.pnam`, with its metadata |

What to know:

- **The job must ask for it** in `learning.bolt_modules`, `{"NAME": {}}`, and its template has the model of that network. Without the module, a
  network that is not a `HyperWaveNet` is refused. One for each job, only for parametric models.
- **The parameters are of both widths together**, so both are of the same epoch in the model, chosen on the Full (on the Lite if only
  that is trained).
- **`params` keep their number and their sizes.** `network` says which learning rate each one follows. They go into Adam in that order.
- **`Export()` after the constructor gives back the same weights**, to the last bit, head scale and reserved parts included: Bolt makes the module again
  from there to measure the best epoch.
- **Nothing is kept from `Forward()` to `Backward()`:** more threads may call them together. `Backward()` gets the controls again.
- **A width can be missing:** in a training there are always both, but the gradient of one that is not trained is empty; in `bolt eval` the
  source may have only one.
- **`architecture`** is what the networks of the model have in the `.pnam`. With it `bolt eval`, `stability` and `loudness` find the module by
  themselves; a Bolt built without it refuses the model.
- **The test** (`test.cpp`) compares `Backward()` with the derivative of a sum of the weights, in double, and checks `Export()`.

## A filter after the network: `FilterModule`

It turns the output of the network into the output of the model, with weights trained together with the network. Interface:
[filter_module.h](filter_module.h). Example: [tests/modules/echo](../tests/modules/echo), one weight. Only for static models, one for each job.

`Declared` has `forStatic` true, null for `makeLoss` and `makeConditioner`, then the `architecture` of its models and the function that makes it:

```cpp
inline const Module Declared = { "trainable IR", "one line", true, {}, nullptr, false, nullptr, "Sequential",
    [](std::span<const double> values, const nlohmann::json& model) -> std::unique_ptr<FilterModule> { ... } };
```

- **The job must ask for it** in `learning.bolt_modules`, `{"NAME": {}}`. Its template has the models of Lite and Full with the filter; `Split()`
  takes each one apart and `Join()` puts it back together. In a job of Bolt the model is only the network: `Split()` gives the weights to start from.
- **`Weights()` and `Context()` never change**, and are the same for Lite and Full; the values are of each one.
- **`Context()`** is how many samples it looks back. The windows of the training become longer by these, so the first validated sample too is later.
- **On the card** it needs a kernel, and `RecordBackward()` must write **all** of `inputGradient` (`frames` + `Context()` samples) and of `weightsGradient`,
  summed over the windows. The audio is always 32-bit, also in a 16-bit training.
- **On the processor** the same for one window, more threads together.
- **Its weights follow the learning rate of the network** and its decay, and go after those of the network in the checkpoint.
- **The network must be a `WaveNet`** (the A2): Bolt computes only that.
- **The test** (`test.cpp`) compares `Backward()` with the derivative and `Join()` with `Split()`; `tests/hook.py` shows how to compare the card
  with the processor.

Files of a module:

| File | What |
|---|---|
| `NAME/NAME.h` | the class and `Declared`, in the namespace `pnam::modules::NAME`. It includes `"module.h"` |
| `NAME/NAME.comp`, `NAME/NAME_*.comp` | the kernels: the name of the file is the one for `Dispatch()` and starts with that of the module. `#include "common.glsl"` gives `arena[]` |
| `NAME/test.cpp` | the test, exit code 1 if it fails; built as `NAME_test` |

After adding or removing a folder, run the build again from the start of `build.cmd` (or `cmake -S . -B build`).

For a module inside Bolt, also: a row in `modules/README.md` and `modules/OPTIONS.md`, and a training with the module on in
`tests/regression.py` (only the new case is added to `regression.json`).

## Other kinds of module

What each function of ParaNAM Trainer needs is in [HOOKS.md](HOOKS.md). If something has no interface there, do not write one inside a module: it goes in Bolt first.

## Checking

```
build.cmd BUILD [MODULES_FOLDER]                    (Linux: cmake, see README.md)
BUILD/bolt.exe help modules                         is it there?
BUILD/NAME_test                                     the gradient; needs a GPU or a software Vulkan
python tests/hook.py BUILD/bolt.exe [--cpu] [--only PART]    only for changes to the hook; build with the folder tests\modules
python tests/check_job.py BUILD/bolt.exe            then with --new, then with --train
python tests/regression.py BUILD/bolt.exe --exact   the old cases must be at 0.00% on the machine of the reference, within 1% elsewhere
BUILD/bolt.exe bench                                before and after, on the same card with nothing else running
```

In the pull request: the output of these, the speed with the module on and off, and the ESR of a real capture with and without it,
same seed and same time.
