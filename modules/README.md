# Modules

Functions that Bolt can do without. Each one is in a folder of its own and is off unless the job asks for it.

| Module | What it does |
|---|---|
| [rms_level](rms_level/rms_level.h) | loss: the level of each window must be that of the target |

In the job they are in `training.modules`: `{"rms_level": {"weight": 0.01}}`. `bolt help modules` lists those inside the program, with their
options; from the command line, `--set modules.rms_level.weight=0.01`.

A program that starts Bolt can read the same list with `bolt help modules --json`, and make its page of options from it:

```json
{"version": 1, "modules": [{"name": "rms_level", "title": "RMS level loss", "about": "...", "static": false, "replaces_waveform": false,
  "replaces_hypernetwork": false, "after_network": false,
  "options": [{"name": "weight", "min": 0, "max": 1, "default": 0.01, "unit": "", "about": "of this term in the loss"}]}]}
```

`static`: also for static models. `replaces_waveform`: in place of the waveform loss; `replaces_hypernetwork`: in place of the hypernetwork; `after_network`: a filter after the network. At most one of each for a job. `version` changes only
if today's readers would misread the list; new keys do not change it.

## Modules of another project

A module does not have to be in this repository. Bolt is built with a second folder, laid out like this one:

```
build.cmd BUILD ..\my-app\modules                        (Windows)
cmake -S . -B build -DBOLT_MODULES_DIR=/path/to/modules   (everywhere)
```

Nothing in Bolt changes. A job that asks for one of them is refused by a Bolt that was built without it.

## The rules

1. **A module that is off changes nothing:** same ESR and checkpoint to the last bit, same speed. So no options inside the kernels
   of the ordinary step: a module has kernels of its own.
2. **It depends on gpugrad and on the interface here, not on the rest of Bolt.** There are three interfaces: for the terms of the
   loss, added to the others or in place of the waveform loss, [loss_module.h](loss_module.h); in place of the hypernetwork,
   [conditioner_module.h](conditioner_module.h); after the network, [filter_module.h](filter_module.h).
3. **It comes with a test** that needs nothing else: `test.cpp` compares the gradients of the GPU and of the processor with the derivative of the loss.

How to write one: [AGENTS.md](AGENTS.md). Which options of ParaNAM Trainer are missing: [OPTIONS.md](OPTIONS.md).
