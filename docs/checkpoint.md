# `pnam-resume.bin`: the checkpoint of a ParaNAM Trainer job

What Bolt resumes a training from. This page is for a program that writes one, to go on with Bolt from a training started with
another engine. Converting is up to that program: Bolt only reads this format, and checks it. `checkpoint.bin`, of Bolt's own jobs, is made
in the same way but has fingerprints that only Bolt can compute: do not write that one.

If the format ever changes, the first number changes too, and Bolt goes on reading this one.

## Format

Little endian, no padding. `u64` and `f64` are single numbers; `floats` is a `u64` with how many there are, then that many float32.
Lite always comes before Full, also when only one of them is trained.

| # | What | Type | |
|---|---|---|---|
| 1 | format | `u64` | `0x32304D414E50` (the characters `PNAM02`, then two zeros) |
| 2 | fingerprint of the network | `u64` | 0: not checked |
| 3 | fingerprint of the validations | `u64` | 0: not checked |
| 4 | finished epochs | `u64` | the training goes on from the next one |
| 5 | steps done | `u64` | for the learning rates that change by step |
| 6 | steps of Adam | `u64` | without the skipped ones |
| 7 | only with a module in place of the hypernetwork (FiLM): its parameters | `floats`, one for each | in the order of the module's `params` |
| 8 | for Lite, then for Full: | | |
| | its parameters | `floats`, one for each | below; none with a module in place of the hypernetwork |
| | the ESR of the best model | `f64` | infinity: there is none yet |
| | its epoch | `u64` | 0: there is none yet |
| | its loudness and its gain | `f64`, `f64` | |
| | its weights | `floats` | below; length 0: there is none yet |
| 9 | for each **trained** parameter, in the order in which they are above: first and second moment of Adam | `floats`, `floats` | as long as the parameter |
| 10 | only if the job has `data.train_evaluation`: the choice of the best model | | below |

**The parameters of a width** are the weights of the network without the head scale, then those of the hypernetwork: weights and biases of
each layer, with the shapes of `shapes` in `fast-cpu-template.json`. They are in the order of the exported model. The width that is
not trained (`a2_flavor`) has its parameters in 8 all the same, but nothing in 9. A static model has one parameter for each width: the weights
of the network and, with a filter after it, those of the filter.

The anchor of the hypernetwork is not trained, so it is not among these: Bolt takes it from the model in `fast-cpu-template.json`. The template must be
the one the training started with.

**The weights of the best model** are a single list: the network, the head scale, the hypernetwork, its anchor. It is the part of the
`weights` of the `.pnam` that belongs to that width. For a static model: the network, the filter, then the head scale **of the template**, not
that of the `.nam`, which has the level of the capture in it.

### The choice of the best model

| What | Type | |
|---|---|---|
| mark | `u64` | `0x524553454E4152` |
| `checkpoint_method` | `u64` | 0 validation, 1 tolerance, 2 combined |
| `checkpoint_alpha` | `f64` | |
| for Lite, then for Full: | | |
| the ESR of the best model on the training captures | `f64` | NaN: not measured |
| the lowest validation ESR so far | `f64` | |
| how many candidates | `u64` | 0 with `validation` |
| for each: validation ESR, ESR on the training captures | `f64`, `f64` | |
| its epoch, loudness, gain | `u64`, `f64`, `f64` | |
| its weights | `floats` | as those of the best model |

With `validation` all of this can be left out. With the other two methods it must be there, and the method must be that of the job.

## From `resume-N.ckpt` of ParaNAM Trainer

| There | Here |
|---|---|
| `epoch`, `schedule_step` (or `step` if it is missing), `step` | 4, 5, 6 |
| `w0`, `w1`, ... | the parameters: first all those of Lite, then those of Full. With FiLM they go in 7 |
| `m#`, `v#` | 9, only of the trained widths |
| `best`, `lite_best` | the ESR of the best model of Full and of Lite; the epoch is in `history` or in `frontier` |
| the model in `member-0` | weights, loudness and gain of the best model |
| `frontier`, with the models in the folder of the candidates | the candidates |
| `history` | `esr_history` in `progress.json`: not in this file |
| `normalization` | not needed: Bolt computes it from the capture |
| `inactive_adam_steps` | not needed: in Bolt those weights stay still |

Without the best model (ESR infinity, epoch 0, no weights) the training goes on, but the first epoch becomes the best and replaces the old model.

**Members:** a job of Bolt has one training. Each member needs a folder of its own, with its `spec.json`, its template and its checkpoint.

## Checking a file

`bolt train JOB --epochs N`, with N the finished epochs of the file, reads it, prints `Resumed from epoch N` and trains nothing. It is refused if
a length is not that of the job. Bolt cannot see weights in the wrong order: check that the validation ESR of the next epoch is close to that of the last.

`tests/check_job.py`, `outside()`, reads and writes this format in Python.
