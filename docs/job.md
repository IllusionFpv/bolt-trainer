# Bolt's job: format, outputs, commands

A folder with a `job.json` and the WAVs (or a path to the WAVs). Whoever prepares the job chooses the recipe and the control
settings; Bolt trains and writes the `.pnam`, or the `.nam` of a [static model](#static-models-nam). `bolt new` prepares one from a folder of captures.

## Making a job: `bolt new FOLDER`

It writes `FOLDER/job.json`, with paths relative to the folder, and tells what it chose. It looks for, in this order:

1. **A ParaNAM Trainer project** (`capture_project.json`): controls and metadata from there; captures, delays and gains from the
   `data.json` that ParaNAM Trainer keeps next to it. The project is not modified. Only parametric projects.
   A Linear Volume is not trained: its measured curve goes into the model as it is.
2. **A ParaNAM capture dataset** (a JSON file with `"format": "paranam.capture-dataset"`, version 1). Its stimuli are not part
   of Bolt: copy `standard.wav`, `validation.wav` and so on next to it.
3. **WAVs named after their settings:** `input.wav`, the signal played through the device, and the captures:

```
input.wav
drive-0_tone-5_mode-fat.wav
drive-4.5_tone-7_mode-thin.wav
v1_drive-3_tone-2_mode-fat.wav
```

- `name-value`, separated by `_`. Only numbers = a knob, anything else = a switch. A control that never changes is left out.
- Knob range: 0..1 or 0..10 if the values fit, otherwise what the captures cover. Check it, and correct `min` and `max` if needed.
- A first part such as `v1` or `val` marks a validation. Without any, one capture in eight is set aside, away from the ends of
  the knobs; with fewer than eight, the validation is the last 9 seconds of every capture.
- Training uses the input from second 10 to 9 seconds before the end, like NAM's own inputs.
- The captures must be aligned with the input. If they are all late by the same amount, `--delay SAMPLES`.
- **A single capture**, with any name, makes a static model: no knobs, a `.nam`. It is trained from the start of the input to 9
  seconds before the end, and validated on those. NAM's own inputs begin with the same signal they end with: when the first 9
  seconds are the validation again, training starts from second 10.
- `--skip-start SECONDS` leaves out another part at the start of the input, for example the calibration signals of NAM's own input.
  It becomes the start of `train_range`, and `every` follows the new number of steps.

**In one go:** `bolt train INPUT.wav CAPTURE.wav` writes the job of a static model and trains it. The job goes in a folder named
after the capture, next to it (`my-amp.wav` → `my-amp/job.json`, `my-amp/model.nam`); the WAVs stay where they are, so do not move
one without the other. It takes the options of `bolt new`, except `--force`. The same command again resumes that job, and then only
`--epochs` and `--gpus` can change. A folder with that name that is something else is never touched: it is an error.

Whatever the source, a capture that never goes above -90 dBFS is trained as `mute`, and is listed: a knob at zero is not always
silent, so check that it is right. Silent validations are left out. Then the job goes through the same checks as `bolt check`, and
nothing is written if it cannot be trained. An existing `job.json` is only replaced with `--force`.

The recipe is ParaNAM Trainer's Default (hypernetwork 16, rank 4), Lite and Full, 32-bit, 100 epochs; `--full-only`, `--16bit`,
`--epochs N` and `--name NAME` change it. For a single capture it is ParaNAM Trainer's static recipe. For the rest of the recipe
there is `--set NAME=VALUE`, as many times as needed, with the names of `training` below (`bolt help recipe` lists them, with their
values and defaults):

```
bolt train input.wav my-amp.wav --epochs 200 --set seed=1 --set loss.spectral_weight=0.001
```

The values are written in the job, which stays the only recipe: on a job that is already there `--set` is an error, edit the file
instead. Unknown names and wrong values are refused like in any job. With another `batch` or `window`, `every` follows the new number
of steps, unless it is set too.

## Rules

1. **The job holds final values, not presets.** Preset names belong to the software that prepares the job.
2. **An unknown key is an error**, never ignored. (With a ParaNAM Trainer job, Bolt rejects the options it cannot do,
   and trains without the ones it does not know, but lists them.)
3. **Only choices are written.** Bolt works out the shape of the A2, the position of the weights and the hypernetwork targets.
4. **Portable:** paths are relative to the job, so the same folder works on a PC, Kaggle or Colab.
5. **Version:** `version` changes only if an old job would no longer be read the same way. Adding an optional key does not
   change it; an older Bolt, by rule 2, rejects it and says which key it is.

## The job: `job.json`

A real example (a TS808), shortened:

```json
{
  "format": "bolt-job",
  "version": 1,
  "model": {
    "type": "hyper-a2",
    "widths": ["lite", "full"],
    "head_scale": 0.01,
    "hypernetwork": { "hidden": [16], "rank": 4, "activation": "LeakyReLU", "dilated_convolutions": false }
  },
  "controls": [
    { "name": "Drive", "type": "knob", "min": 0, "max": 10, "default": 5, "step": 0.1 },
    { "name": "Mode", "type": "switch", "positions": ["stock", "strong", "off"], "default": 0 }
  ],
  "metadata": { "name": "Ibanez TS808 Tube Screamer", "gear_type": "pedal", "input_level_dbu": 12, "output_level_dbu": 38 },
  "data": {
    "sample_rate": 48000,
    "folder": "data",
    "input": "input.wav",
    "train_range": [10, -9],
    "validation_range": [-9, null],
    "train": [
      { "file": "t001.wav", "controls": { "Drive": 0, "Mode": "stock" }, "mute": true },
      { "file": "t002.wav", "controls": { "Drive": 0.5, "Mode": "off" } }
    ],
    "validation": [ { "file": "v001.wav", "controls": { "Drive": 1.5, "Mode": "stock" } } ]
  },
  "training": {
    "epochs": 300, "seed": 938, "batch": 16, "window": 8192, "half_precision": true,
    "network_rate": { "start": 0.004, "factor": 0.994, "every": 181.785588 },
    "hypernetwork_rate": { "start": 0.001, "factor": 0.994, "every": 181.785588 },
    "weight_decay": 4e-05,
    "clip": 1.0,
    "loss": { "waveform": "dual_file_esr", "pre_emphasis": 0.0, "raw_weight": 1.0, "floor_db": 80, "scale": 1.0,
              "spectral_weight": 0.0005 }
  }
}
```

(`Mode` was added to show a switch: the TS808 has none.)

### Meaning

| Key | Meaning |
|---|---|
| `model.widths` | networks to train: `lite`, `full` or both |
| `model.hypernetwork` | hidden layers, rank, activation (`LeakyReLU` or `ReLU`); `dilated_convolutions` = modulate those too |
| `model.activation` | optional: `LeakyReLU` (as usual) or `Fasttanh`, NAM's smooth activation, for the layers of the network. Slower: about 20% on the card, 10% on the processor. The player must support it |
| `controls` | in the order of the `.pnam`. Knob: from `min..max` to -1..1. Switch: one input per position, 0 or 1. `index` is optional (display order) |
| `metadata` | copied into the `.pnam` |
| `linear_volume` | optional: a volume that comes after the network, with the curve measured by ParaNAM Trainer (its `output_gain`). Copied into `extensions.linear_volume` of the `.pnam`; its name must not be in `controls` |
| `data.folder` | relative to the job; `--data DIR` replaces it |
| `*_range` | start and end in seconds; negative = from the end, `null` = up to the end |
| row of `train` / `validation` | optional, only where different from the common values: `input`, `range`, `delay` (samples), `input_gain_db`, `output_scale` |
| `mute` | synthetic silent capture (`train` only): no spectral part; MSE loss without a weight, or see `loss.mute_weight` |
| `*_rate` | `start · factor^⌊step / every⌋`; steps are counted from the start of training, `every` may be fractional |
| `clip` | maximum norm of the gradient over all networks together; `null` = no clipping |
| `loss.waveform` | `mse` or `dual_file_esr` (with `pre_emphasis`, `raw_weight`, `floor_db`, `scale`) |
| `loss.level_exponent` | weighs each capture by its level; absent = no. `mute_reference_level`: silent captures count as if at -18 dBFS |
| `loss.mute_weight` | optional, 0 to 100: ParaNAM Trainer 0.11's `synthetic_mute_loss_weight`. With `dual_file_esr` a silent capture is divided by the median energy of the real ones and multiplied by this; with `mse` only multiplied. Absent = plain MSE, as before |
| `loss.spectral_weight` | weight of the MRSTFT; 0 = off |
| `loss.spectral_convergence` | optional: `false` = the MRSTFT without its spectral convergence, only the log magnitude (nam-cpu-trainer's usual loss). Same speed; the ESR is usually worse |
| `half_precision` | 16-bit activations and layer gradients |
| `modules` | optional: the [modules](../modules/README.md) to turn on, with their options: `{"rms_level": {"weight": 0.01}}`. One that is not named is off; an option left out takes its default. `bolt help modules` lists those inside the program; a module it does not have is an error |

### Static models (`.nam`)

One capture, no knobs: `model.type` is `a2` instead of `hyper-a2`. What concerns controls and hypernetwork is not there (`controls`,
`model.hypernetwork`, `hypernetwork_rate`, `linear_volume`, the `controls` and `mute` of a capture), and writing it is an error:

```json
{
  "format": "bolt-job",
  "version": 1,
  "model": { "type": "a2", "widths": ["lite", "full"], "head_scale": 0.01 },
  "metadata": { "name": "My amp" },
  "data": {
    "sample_rate": 48000, "folder": ".", "input": "input.wav", "train_range": [null, -9], "validation_range": [-9, null],
    "train": [ { "file": "my-amp.wav" } ],
    "validation": [ { "file": "my-amp.wav" } ]
  },
  "training": {
    "epochs": 100, "seed": 938, "batch": 16, "window": 8192, "half_precision": false,
    "network_rate": { "start": 0.004, "factor": 0.994, "every": 66 },
    "weight_decay": 3.17e-07,
    "loss": { "waveform": "mse", "spectral_weight": 0.0005 }
  }
}
```

- `train` holds exactly one capture; `validation` can hold more. The loss is `mse`.
- `every`: ParaNAM Trainer lowers the rate once per epoch, so `bolt new` writes the steps of an epoch.
- The capture is trained at -18 dBFS whatever its level, and the model plays at the level of the capture.
- The output is `model.nam`: a `SlimmableContainer` with Lite and Full, or an ordinary `WaveNet` if only one is trained.
- Resuming with another training capture is an error: it would be another model.
- `initial_weights`: Lite then Full, each in the `.nam` order with its head scale last (14,017 values).

`bolt eval`, `bolt stability` and `bolt loudness` read these `.nam` files too, also those of other trainers if they are an A2.

### Initial weights

Bolt creates them from the `seed`, with ParaNAM Trainer's rules:

- base network and hidden layers of the hypernetwork: uniform in ±1/√(inputs), biases included (like PyTorch);
- last layer of the hypernetwork: zero. Head scale: `head_scale`;
- anchor: in the low-rank targets, normal with standard deviation 0.01, alternating (even components in U, odd ones in V);
  the rest zero.

With the same seed the weights will **not** be PyTorch's: the distribution is the same, the numbers are not. For step by step
comparisons, `"initial_weights": "weights.f32"` (optional) takes them from a file.

## Outputs, in the job folder

| File | What it contains |
|---|---|
| `model.pnam` (`model.nam` if static) | the best so far, complete with loudness and gain; rewritten when it improves |
| `checkpoint.bin` | at the end of each epoch; internal to Bolt, not part of the contract |
| `progress.json` | the state, rewritten about twice a second (always whole: written next to it, then renamed) |
| `command.json` | written by whoever is in control: `{"action": "pause"}` or `{"action": "stop"}` |
| `bolt.lock` | only while a training runs: a second `bolt train` on the same job is refused (exit code 1) and touches nothing. After a crash the job is free again, even if the file is still there |

`progress.json` keeps the names used by ParaNAM Trainer's worker: `status`, `epoch`, `epochs`, `completed_epoch`,
`train_batches`, `batches_completed`, `batch_fraction`, `iterations_per_second`, `eta`, `elapsed`, `device`, `device_name`, `best_esr`,
`esr_history`, `export`. With Bolt's job:

- On Windows a file that another program holds open cannot be replaced. Read it and close it at once. Bolt tries again for up to
  5 seconds for the final `status`, the checkpoint and the model; if the last two still cannot be written, the training fails.
- `status`: `running`, `paused`, `stopped`, `completed` or **`failed`**, with `error` (for ParaNAM jobs too).
- `version`: 1. It changes only if today's readers would misread the file; new keys do not change it. Files written before
  Bolt had it are the same as version 1.
- `device`: `vulkan` (the card) or `cpu` (the processor); `device_name` is its name.
- `on_hold`: `true` during a pause from the keyboard (`p`): the process is still there, `status` stays `running` and the file
  keeps being rewritten.
- `skipped_steps`: steps thrown away in this run because their gradient was not made of finite numbers (normally 0). After 50
  in a row the training stops with `failed`.
- `unknown_settings`: only in ParaNAM jobs, and only if there are some: the settings that Bolt does not know and left out, such as
  `advanced_training.NAME`. `bolt train` and `bolt check` print them too; in `bolt check --json` the key is always there.
- `elapsed`: seconds of training, over all the runs that resumed from one another; pauses do not count.
- `global_step` is here, and there is no `resume-0.json`.
- `uniform_weights`: how the card reads the weights. On with NVIDIA's driver, off elsewhere; `BOLT_UNIFORM_WEIGHTS=0` or `1` decides
  for any card. It only changes the speed, so it is not in the job. The model has it too, in `metadata.training`, with `bolt_version`.
- `train_full` and `train_lite` in the rows of `esr_history`, and outside of it `train_esr_full`, `train_esr_lite` and `best_train_esr`:
  only in ParaNAM jobs with `data.train_evaluation`, at the epochs where the ESR on the training captures was measured.
- `normalization` (static models only): how much the capture was scaled for the training. The `.nam` already has its level back.

**Pause and stop** are immediate: the half-done epoch is dropped. To stop at the end of an epoch, wait for `completed_epoch`
before writing the command. A command written while the captures are loading is carried out at the first step; one left over from
before the start is deleted.

**Resuming:** if `checkpoint.bin` is there, training continues from it up to `training.epochs` (the total). `model` and
`controls` must be the checkpoint's (except `default`, `step` and `index`), otherwise it is an error. Data and recipe may
change, for example to add captures. If the validations change, the best model is measured again, because its ESR can no
longer be compared.

## Commands

| Command | What it does |
|---|---|
| `bolt train JOB [--data DIR] [--epochs N] [--gpus 1\|2 \| --device cpu]` | trains, or resumes if there is a checkpoint. `--device cpu`: on the processor |
| `bolt train INPUT.wav CAPTURE.wav [--epochs N] [--gpus 1\|2 \| --device cpu] [--name NAME] [--delay SAMPLES] [--skip-start SECONDS] [--full-only] [--16bit] [--set NAME=VALUE ...]` | a static model from two WAVs: makes the job, then trains it |
| `bolt new FOLDER [--name NAME] [--epochs N] [--delay SAMPLES] [--skip-start SECONDS] [--full-only] [--16bit] [--set NAME=VALUE ...] [--force]` | writes the job of a folder of captures |
| `bolt check JOB [--data DIR] [--json]` | can the job be trained? Lists **all** the reasons why not, without using the GPU |
| `bolt watch JOB` | follows a training of another process |
| `bolt bench [--gpus 1\|2 \| --device cpu] [--seconds N] [--json]` | how fast this card (or processor) trains, in 32 and 16 bit: about 40 s, needs no job. `--seconds`: length of each of the six measurements (5) |
| `bolt eval MODEL.pnam DATA [--csv FILE] [--size full\|lite] [--all] [--data DIR] [--threads N]` | how close a finished model is to each validation (`--all`: to the training captures too), on the processor. `DATA`: a `job.json` or ParaNAM Trainer's `data.json`, or their folder |
| `bolt stability MODEL.pnam [--input WAV] [--json FILE] [--threads N]` | does the model blow up on signals it was not trained on? On the processor. `--input`: also tries two seconds of the training input, 6 dB louder |
| `bolt hypernetwork MODEL.pnam DATA [--points N] [--json FILE]` | how much of its hypernetwork the Full uses. `DATA` as for `bolt eval`: only the training positions are read, no WAV |
| `bolt loudness MODEL.pnam [MODEL.pnam ...] [--out DIR]` | loudness and gain measured again, as at the end of a training. `--out`: writes copies with the new numbers; the originals are never touched |
| `bolt help recipe` | what `--set` accepts: names, values and defaults of the recipe |
| `bolt help modules [--json]` | the [modules](../modules/README.md) inside this program, with their options. `--json`: for another program |
| `bolt --version` | version of Bolt and of the job format |

The CSV of `bolt eval` has one row per capture: `split`, `i`, `file`, the controls, `mute`, level of the model and of the capture
(`out_dbfs`, `target_dbfs`), `esr`, `level_diff_db`, and the ESR by band in Hz (`esr_0_200`, `esr_200_2000`, `esr_2000_8000`,
`esr_8000_top`). Silent captures only have the levels. Before the evaluated stretch there is silence, so the ESR differs a
little from the one shown while training, which leaves out the first 6,346 samples.

`bolt stability` tries the default controls, their corners (at most 64) and 40 random positions with the loudness test signal,
white noise, sweeps and a burst after silence, and measures the highest output of the Full. Training targets stay below 1: above 2,
or not finite, the model is unstable. The exit code is 0 in both cases; the answer is in the last line and in the JSON (`stable`,
`peak`, `input`, `controls`, and the peaks of every position).

`bolt hypernetwork` computes the hypernetwork, without audio, on 256 positions or more, and reports: the directions that explain
99% and 99.9% of the variation of each hidden layer (few out of many: it could be narrower) and of the changes of the weights
(`corrections`); the neurons almost still; how much a polynomial of the knobs explains (`explained`: close to 1 at degree 1, a small
network is enough); the size of the changes against the base weights; and, along each knob, the length of the path over that of the
straight lines between training positions (`smoothness`: 1 is straight, well above it the model wobbles between the captures).

Exit codes: 0 finished, paused or stopped (`status` tells which), 1 error, 2 wrong command, 3 invalid or unsupported job, 4 no graphics
card can train (`train` and `bench`): none, no Vulkan driver, or one without what Bolt needs.

**On the processor** (`--device cpu`) the training is the same, much slower: same loss, same order of the windows, same files. Results are not
the GPU's to the last bit, and do not depend on the number of threads: one for each physical core, or `BOLT_THREADS`. It is always at
32 bits, also when the job asks for 16. A checkpoint can go on where another one began, card or processor. `bolt bench --device cpu --json`
has `device`, `cpu` and `threads` in place of the keys about the cards, and the same `results`.

Besides keys and files, `check` finds cases that pass silently with a ParaNAM Trainer job:

- **no usable validation** (none, or all silent): the ESR is not a number and at the end there is no `.pnam`;
- **a validation shorter than the receptive field** (6,346 samples);
- **a capture with less than a batch of windows**: it would never be used.

It does not read the samples of the training captures (there can be hundreds): a real capture that is completely silent, with
`dual_file_esr`, is only found when training starts, with an error.
