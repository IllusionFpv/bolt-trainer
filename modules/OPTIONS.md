# The options of ParaNAM Trainer

What Bolt can do of the training options of ParaNAM Trainer 0.11.0 (`38ee358`: `paranam/recipes.py`, `paranam/fast_cpu_options.py`). What is missing is
refused, not ignored. The names are ParaNAM Trainer's.

## Missing

| Option | Values Bolt refuses | What it takes |
|---|---|---|
| `snr_weighted_loss_normalization` | on | numbers for each capture (`core/loss.h`), no kernel; the noise is measured by the app |
| `branch_loss_reduction` | `mean` | a factor on the gradient, no kernel |
| `optimizer` | `AdamW` | `core/optimizer.h`; on the GPU cpugrad has it (`gpugrad/GpuAdam.h`) |
| `rate_preset`, `hypernetwork_rate_preset`: `manual` | parametric models | the rate changes every epoch: to be turned into steps |
| `mrstft_spectral_convergence` | `false`, in a job of ParaNAM Trainer | Bolt's own job has it (`loss.spectral_convergence`): to be compared with ParaNAM Trainer's |
| `checkpoint_method`, `checkpoint_alpha`, `train_esr_every` | all but `validation` | the ESR on the training captures too |
| `a2_activation` | `Fasttanh` | the network (cpugrad has it), export, `bolt eval` |
| `waveform_loss` | `segment_esr` | a `LossModule` in place of the waveform loss |
| `mrstft_floor_dbfs` | above -300 | a kernel of the MRSTFT: needs an interface |
| `trainable_ir_taps` | above 0 | a filter after the network (kernel in cpugrad: `trainable_fir.comp`): needs an interface, the export and a player that supports it |
| FiLM (`hypernetwork_recipe`: `FiLMA2 Neural`, `FiLMA2 Linear`) | all | another conditioner (in cpugrad: `gpugrad/GpuConditioner.h`): needs an interface, the export |
| `deterministic_training` | on | to be defined: `tests/regression.py --exact` already asks for identical trainings on one machine |
| device `cpu` | | the training on the processor |

## Done as a module

| Option | Module |
|---|---|
| `waveform_loss`: `dual_file_esr_level`, `rms_level_weight`, `rms_level_min_rms_dbfs` | [rms_level](rms_level/rms_level.h) |

## In Bolt

`a2_flavor`, `hypernetwork_mode`, `hypernetwork_rank`, `hypernetwork_hidden_size`, `hypernetwork_hidden_layers`,
`condition_dilated_convolutions`, `learning_rate`, `hypernetwork_learning_rate` and their decay in steps, `ny`, batch, epochs,
`training_seed`, `weight_decay`, `gradient_clipping`, `gradient_clip_val`, `waveform_loss` (`mse`, `dual_file_esr`), `dual_pre_emphasis`,
`dual_raw_weight`, `dual_floor_db`, `waveform_loss_scale`, `rms_loss_normalization` and its exponent, `synthetic_mute_reference_rms`, `synthetic_mute_loss_weight`,
`fit_mrstft`, `mrstft_weight`, the rate presets that count steps, 16-bit. `check_nonfinite_gradients` is always on.

## Not for the trainer

- **They stay in the app:** active learning (each member of the ensemble is a job with its own seed), Kaggle and Colab, the choice of the
  device.
- **They change the speed, not the result:** `cudnn_benchmark`, and those of the `fast_cpu_` family for threads, tuning, transfers and
  FFT. Bolt has its own way for these; one goes in only if it makes a measured step faster.
