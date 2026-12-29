# The options of ParaNAM Trainer

What Bolt can do of the training options of ParaNAM Trainer 0.11.0 (`38ee358`: `paranam/recipes.py`, `paranam/fast_cpu_options.py`). What is missing is
refused, not ignored. A setting that is not in this version of ParaNAM Trainer is left out, and listed: `UnknownSettings()` in `core/job.h` has the known ones. The names are ParaNAM Trainer's.
Who does what, and the hooks still to be made: [HOOKS.md](HOOKS.md).

## Missing

| Option | Values Bolt refuses | What it takes |
|---|---|---|
| `waveform_loss` | `segment_esr` | a module: its hook is ready (HOOKS.md). The job asks for it in `learning.bolt_modules`, with `waveform_loss` at `mse` |
| `trainable_ir_taps` | above 0, without its module | a module: its hook is ready (HOOKS.md). The job asks for it in `learning.bolt_modules`. The player must support it too |
| FiLM (`hypernetwork_recipe`: `FiLMA2 Neural`, `FiLMA2 Linear`) | all, without its module | a module: its hook is ready (HOOKS.md). The job asks for it in `learning.bolt_modules` |

## Done as a module

| Option | Module |
|---|---|
| `waveform_loss`: `dual_file_esr_level`, `rms_level_weight`, `rms_level_min_rms_dbfs` | [rms_level](rms_level/rms_level.h) |

## In Bolt

`a2_flavor`, `a2_activation`, `hypernetwork_mode`, `hypernetwork_rank`, `hypernetwork_hidden_size`, `hypernetwork_hidden_layers`,
`condition_dilated_convolutions`, `learning_rate`, `hypernetwork_learning_rate` and their decay in steps, `ny`, batch, epochs,
`training_seed`, `weight_decay`, `gradient_clipping`, `gradient_clip_val`, `waveform_loss` (`mse`, `dual_file_esr`), `dual_pre_emphasis`,
`dual_raw_weight`, `dual_floor_db`, `waveform_loss_scale`, `rms_loss_normalization` and its exponent, `synthetic_mute_reference_rms`, `synthetic_mute_loss_weight`,
`fit_mrstft`, `mrstft_weight`, `mrstft_spectral_convergence`, `mrstft_floor_dbfs`, `deterministic_training`, all the rate presets, `optimizer`, `checkpoint_method`, `checkpoint_alpha`, `train_esr_every`, `branch_loss_reduction`, `snr_weighted_loss_normalization`, 16-bit, device `cpu` (`bolt train --device cpu`). `check_nonfinite_gradients` is always on.

`AdamW`, the mean of the networks, a rate that changes every epoch and the weights for the noise are read from a job of ParaNAM Trainer;
Bolt's own `job.json` has no key for them.
The same goes for the floor of the MRSTFT, and for the way the best epoch is chosen.

`checkpoint_method` `tolerance` and `combined` need the ESR on the end of the training captures (`data.train_evaluation`), at every epoch.
With `validation` it is only shown, every `train_esr_every` epochs, and it takes time without changing the model:
an epoch about 11% longer when it is measured (RX 7600, captures of 57 s). Without `train_evaluation` it is never measured. If the epoch of the model was not measured, it is at the end. A training
cannot go on with another `checkpoint_method` or, with `combined`, another `checkpoint_alpha`. Static models always use the validation.

`deterministic_training` changes nothing: a training repeated on the same machine, card and driver is always identical (`tests/regression.py --exact`).
On another card or driver the last bits change. The metadata of the model say if the job asked for it.

## Not for the trainer

- **They stay in the app:** active learning (each member of the ensemble is a job with its own seed), Kaggle and Colab, the choice of the
  device.
- **They change the speed, not the result:** `cudnn_benchmark`, and those of the `fast_cpu_` family for threads, tuning, transfers and
  FFT. Bolt has its own way for these; one goes in only if it makes a measured step faster.
