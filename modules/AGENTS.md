# Writing a module for Bolt

For whoever writes one, person or coding agent. [README.md](README.md) says what the modules are, [OPTIONS.md](OPTIONS.md) which options
of ParaNAM Trainer are still missing.

## Before starting

- Work inside `modules/YOUR_MODULE/`. The files to touch outside it are listed below: a change anywhere else means that the interface is
  not enough. Then stop and open an issue on Bolt: the interface is changed there first, on its own.
- One module for each pull request, towards the branch `dev` of Bolt.
- Code taken from another project keeps its copyright line, its license and a link. Bolt is GPL-3.0-only: MIT code can come in.

## Rules that are checked

1. **Off means absent.** A job that does not ask for the module gives the same ESR and the same `checkpoint.bin` as before, to the
   last bit, at the same speed. So: no new branch, constant or buffer in the kernels and in the step of the others.
2. **Nothing is ignored in silence.** A value the module cannot do is refused by `bolt check`, with the name of its key.
3. **The definition is in one place**, the comment at the top of the class: the formula, its units, what is averaged over what, what
   happens with silent captures. If it comes from ParaNAM Trainer, the file and the version it was read from.
4. **The test does not copy the kernel.** It compares the gradient with the derivative of the loss, computed on the CPU in double.

## A term of the loss: `LossModule`

Interface: [loss_module.h](loss_module.h). Example to copy: [rms_level](rms_level).

At every step, for a batch of windows that all come from one capture:

| | Where | What the module does |
|---|---|---|
| 1 | CPU | `Prepare(batch, table)`: from the targets, `WordsPerWindow()` floats for each window |
| 2 | GPU | the network runs, then the waveform loss **writes** the gradient |
| 3 | GPU | the commands of `Record()`: the module **adds** its gradient |
| 4 | GPU | the MRSTFT adds its own, then the backward pass |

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
- The same object serves Lite, Full and both GPUs: `Prepare()` and `Record()` are `const` and keep nothing.

Files, in order:

| File | What |
|---|---|
| `modules/NAME/NAME.h` | the class |
| `modules/NAME/NAME.comp` | the kernel. The name of the file is the one for `Dispatch()`; `#include "common.glsl"` gives `arena[]` |
| `modules/NAME/test.cpp` | the test, exit code 1 if it fails |
| `CMakeLists.txt` | the kernel in `CPUGRAD_EXTERNAL_SHADERS` (a list, separated by `;`), the test like `rms_level_test` |
| `core/job_data.h` | the settings in `Job`, with the value that means "off" |
| `core/bolt_job.h` | the keys in `ReadTraining()`, with their limits |
| `core/modules.h` | the module, only if it is on |
| `core/job.h` | the same settings from a job of ParaNAM Trainer |
| `cli/bolt.cpp` | a row in `bolt help recipe` and one in `Recipe()` |
| `docs/job.md`, `modules/README.md`, `modules/OPTIONS.md` | the documentation |
| `tests/check_job.py` | wrong values, refused |
| `tests/regression.py`, `regression.json` | a training with the module on: only the new case is added, the others stay as they are |

## Other kinds of module

There is no interface yet for the optimizer, the activation, a filter after the network, or another conditioner (FiLM). Do not write one
inside a module: open an issue with what it needs.

## Checking

```
build.cmd BUILD                                     (Linux: cmake, see README.md)
BUILD/rms_level_test                                the gradient; needs a GPU or a software Vulkan
python tests/check_job.py BUILD/bolt.exe            then with --new, then with --train
python tests/regression.py BUILD/bolt.exe --exact   the old cases must be at 0.00% on the machine of the reference, within 1% elsewhere
BUILD/bolt.exe bench                                before and after, on the same card with nothing else running
```

In the pull request: the output of these, the speed with the module on and off, and the ESR of a real capture with and without it,
same seed and same time.
