# Bolt's job: format, outputs, commands

A folder with a `job.json` and the WAVs (or a path to the WAVs). Whoever prepares the job chooses the recipe and the control
settings; Bolt trains and writes the `.pnam`.

## Rules

1. **The job holds final values, not presets.** Preset names belong to the software that prepares the job.
2. **An unknown key is an error**, never ignored. (With a ParaNAM Trainer job, Bolt rejects some options it cannot do, but
   says nothing about the ones it does not know.)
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
| `controls` | in the order of the `.pnam`. Knob: from `min..max` to -1..1. Switch: one input per position, 0 or 1. `index` is optional (display order) |
| `metadata` | copied into the `.pnam` |
| `data.folder` | relative to the job; `--data DIR` replaces it |
| `*_range` | start and end in seconds; negative = from the end, `null` = up to the end |
| row of `train` / `validation` | optional, only where different from the common values: `input`, `range`, `delay` (samples), `input_gain_db`, `output_scale` |
| `mute` | synthetic silent capture (`train` only): unweighted MSE loss, no spectral part |
| `*_rate` | `start · factor^⌊step / every⌋`; steps are counted from the start of training, `every` may be fractional |
| `clip` | maximum norm of the gradient over all networks together; `null` = no clipping |
| `loss.waveform` | `mse` or `dual_file_esr` (with `pre_emphasis`, `raw_weight`, `floor_db`, `scale`) |
| `loss.level_exponent` | weighs each capture by its level; absent = no. `mute_reference_level`: silent captures count as if at -18 dBFS |
| `loss.spectral_weight` | weight of the MRSTFT; 0 = off |
| `half_precision` | 16-bit activations and layer gradients |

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
| `model.pnam` | the best so far, complete with loudness and gain; rewritten when it improves |
| `checkpoint.bin` | at the end of each epoch; internal to Bolt, not part of the contract |
| `progress.json` | the state, rewritten about twice a second (always whole: written next to it, then renamed) |
| `command.json` | written by whoever is in control: `{"action": "pause"}` or `{"action": "stop"}` |

`progress.json` keeps the names used by ParaNAM Trainer's worker: `status`, `epoch`, `epochs`, `completed_epoch`,
`train_batches`, `batches_completed`, `batch_fraction`, `iterations_per_second`, `eta`, `elapsed`, `device_name`, `best_esr`,
`esr_history`, `export`. With Bolt's job:

- `status`: `running`, `paused`, `stopped`, `completed` or **`failed`**, with `error` (for ParaNAM jobs too).
- `global_step` is here, and there is no `resume-0.json`.

**Pause and stop** are immediate: the half-done epoch is dropped. To stop at the end of an epoch, wait for `completed_epoch`
before writing the command.

**Resuming:** if `checkpoint.bin` is there, training continues from it up to `training.epochs` (the total). `model` and
`controls` must be the checkpoint's (except `default`, `step` and `index`), otherwise it is an error. Data and recipe may
change, for example to add captures. If the validations change, the best model is measured again, because its ESR can no
longer be compared.

## Commands

| Command | What it does |
|---|---|
| `bolt train JOB [--data DIR] [--epochs N] [--gpus 1\|2]` | trains, or resumes if there is a checkpoint |
| `bolt check JOB [--data DIR] [--json]` | can the job be trained? Lists **all** the reasons why not, without using the GPU |
| `bolt watch JOB` | follows a training of another process |
| `bolt --version` | version of the job format |

Exit codes: 0 finished, paused or stopped (`status` tells which), 1 error, 2 wrong command, 3 invalid or unsupported job.

Besides keys and files, `check` finds cases that pass silently with a ParaNAM Trainer job:

- **no usable validation** (none, or all silent): the ESR is not a number and at the end there is no `.pnam`;
- **a validation shorter than the receptive field** (6,346 samples);
- **a capture with less than a batch of windows**: it would never be used.

It does not read the samples of the training captures (there can be hundreds): a real capture that is completely silent, with
`dual_file_esr`, is only found when training starts, with an error.
