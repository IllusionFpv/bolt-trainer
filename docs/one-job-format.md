# Proposal: ParaNAM Trainer writes Bolt's own job

**Status: a proposal, nothing has changed yet.** On Bolt's side the preference is to do it before ParaNAM Trainer 0.11 comes out with Bolt.
To be agreed with ParaNAM Trainer.

## In short

Today Bolt reads two kinds of job: its own (`job.json`, [job.md](job.md)) and ParaNAM Trainer's (`spec.json` + `fast-cpu-template.json`).
Both end in the same engine. The proposal: `job.json` becomes the job of both projects. ParaNAM Trainer translates its settings into it, and in the end Bolt reads
only that.

![Today Bolt has two readers; in the proposal ParaNAM Trainer writes job.json and Bolt has one](one-job-format.svg)

## Why

- **Each side changes on its own.** Today a setting renamed or added in ParaNAM Trainer needs a change in Bolt (`LoadParanamJob` in `core/job.h`). With
  the translation in ParaNAM Trainer, Bolt changes only when the engine must do something new.
- **Nothing is left out.** In `job.json` an unknown key is an error that says where it is. In a ParaNAM Trainer job Bolt refuses the options it knows it
  cannot do, but trains without those it has never heard of. Now it names them (`unknown_settings` in `progress.json`); Bolt 0.3.2 did not, and
  trained a 0.11 job without its `synthetic_mute_loss_weight`.
- **Safer resuming.** With `job.json` a checkpoint of another network, or of other module options, is refused. With a ParaNAM Trainer job Bolt only checks
  the sizes.
- **Less to maintain:** about 300 lines of Bolt go away.

**Why before 0.11:** no ParaNAM Trainer with Bolt inside has been released, so no user has a job of today's kind made for Bolt. Bolt has to read both only while the two
are compared, and no user ever has to move from one to the other. After the release, both would have to stay for the trainings left half done.

What it costs: 0.11 comes out later; the translation has to be written and tested in ParaNAM Trainer, and the places that read Bolt's files must follow the new names.

## One job in common

`job.json` holds final values (rates, loss, captures), not the presets or the settings of one program. It is documented, has a version, and the studio and
`bolt new` write it already. A third format, new for both, would need two translations instead of one. For it to be the job of both, three
agreements:

1. **Either side can ask for a new key**, or add it to Bolt with a pull request. What it means is written in [job.md](job.md) before anyone uses it.
2. **Who does not use a key does not notice it.** New keys are optional, and without them a job trains as before. If an old job would be read in another way,
   `version` changes.
3. **Each program has a space of its own.** `metadata` is copied into the model as it is, so ParaNAM Trainer can keep its settings there, for example in
   `metadata.paranam`. Bolt does not look at them. Only `metadata.training`, `date`, `loudness` and `gain` are written by Bolt. This works today.

## What `job.json` lacks

The engine can do all of these already; only the keys are missing. All would be optional, and a job without them would train as it does today.
The names are a first idea.

| In ParaNAM Trainer | Possible key |
|---|---|
| `optimizer`: `AdamW` | `training.optimizer` |
| `branch_loss_reduction`: mean of Lite and Full | `training.widths_loss`: `sum` or `mean` |
| a learning rate that changes by epoch | `every_epochs` in place of `every`, in `network_rate` and `hypernetwork_rate` |
| `mrstft_floor_dbfs` | `training.loss.spectral_floor_db` |
| `snr_weighted_loss_normalization`, `snr_noise_powers` | `noise_power` in the row of the capture: ParaNAM Trainer goes on measuring it |
| `checkpoint_method`, `checkpoint_alpha`, `train_esr_every` | `training.best`: `method`, `alpha`, `train_esr_every` |
| `data.train_evaluation` | `data.train_check_range`, one for all the captures or in the row |

Settings that need no key, because `job.json` holds the final values: the rate presets, `fit_mrstft` (weight 0), `dual_file_esr_level` (`dual_file_esr` plus the
module `rms_level`), `deterministic_training` (nothing changes).

## To be settled

1. **Names of the files.** With `job.json` Bolt writes `model.pnam` or `model.nam`, `checkpoint.bin` and `progress.json`, all in the job folder, instead of
   `member-0/...`, `pnam-resume.bin` and `resume-0.json`. Either ParaNAM Trainer reads the new names, or it moves the files itself.
2. **Metadata of the model.** Today `advanced_training` is in `metadata.training`. With `job.json` that part has Bolt's `recipe`, and the settings of ParaNAM
   Trainer would be in its own space (third agreement): whatever reads them from a model must look in both places.
3. **Networks made by a module.** For FiLM and the trainable IR the template gives the module its starting model. In `job.json` Bolt makes the model
   itself, from the kinds it knows. A module that needs another starting model needs a place for it in the job.
4. **Initial weights.** Bolt makes them from the seed; the numbers are not those of the template. `training.initial_weights` takes them from a file, so
   the same start is possible. A training that goes on needs it too: see the next section.
5. **Name of a converted checkpoint:** see the next section.
6. **Active learning.** Each member is a job in its own folder. This is so today too.

## What it means for the migrations

The translation should start from the `spec.json` that ParaNAM Trainer already writes, just before it calls Bolt:

```
ParaNAM Trainer --> spec.json + template --> translation --> job.json --> Bolt
                    (as today)               (new)
```

So projects, queue and settings stay as they are.

| | What changes |
|---|---|
| Projects and captures | nothing |
| Jobs in the queue, not started | nothing: they are translated when they start |
| Trainings half done with the old engines | their conversion stays; besides, their `spec.json` is translated, and the checkpoint is called `checkpoint.bin` instead of `pnam-resume.bin` |
| Trainings half done with Bolt, on the development branch | `spec.json` is translated, the checkpoint gets the new name |
| Finished models | nothing |

What needs care:

- **Old jobs.** The translation must also read the `spec.json` of earlier versions, where some settings are missing. What a missing one means is in
  `LoadParanamJob` (`core/job.h`).
- **A checkpoint has weights and state, not the recipe** ([checkpoint.md](checkpoint.md)). With a setting translated wrong the training goes on without an
  error, but with another recipe. Only the test of step 3 finds it.
- **The new name of the checkpoint** works with today's Bolt. The fingerprints of `checkpoint.bin` can be computed only by Bolt: 0 is taken as "not checked",
  and the right ones are written at the next epoch.
- **`initial_weights` must come from the template of the old job**, for a parametric training that goes on. The anchor of the hypernetwork is not trained and is not
  among the parameters of the checkpoint: without it Bolt makes another one, the training goes on without an error, and it is worse.

Tried on a real training of the old engine (TS808, Lite + Full, 100 epochs), converted, for three more epochs from `spec.json` with `pnam-resume.bin` and from a
`job.json` written by hand with the same file renamed: with `initial_weights` the ESR of every epoch, the parameters and Adam are the same to the last bit.
Without, the Full at epoch 103 is at 0.0412 instead of 0.0371. For a static training only the fingerprints at 0 were tried.

**FiLM and the trainable IR** wait for point 3 above: their starting model is in the template.

## Steps

1. ParaNAM Trainer runs on Bolt with today's files, on its development branch: this is the work going on now, and it does not stop.
2. Bolt adds the missing keys. Both kinds of job are read.
3. ParaNAM Trainer writes `job.json`, at first next to today's files. **Test:** the same start, data and settings through both give the same ESR at every epoch
   and the same weights, to the last bit, on one machine. At least: parametric and static; one width and both; each loss; each way to choose the
   epoch; stopped and resumed; a converted training.
4. ParaNAM Trainer uses only `job.json`, and Bolt stops reading the other.
5. ParaNAM Trainer 0.11 comes out.

If it takes too long, 0.11 can come out after step 1: then step 4 waits until the trainings left half done no longer matter.

## Who does what

- **Bolt:** the keys, their checks and their page in `job.md`; the way for point 3.
- **ParaNAM Trainer:** the translation, the test of step 3, the names of the files.
