# Bolt

A C++ trainer for parametric NAMs (HyperA2) and static ones (A2) on the GPU, with Vulkan and without PyTorch. It takes a folder
with a `job.json` and the WAVs, and writes a `.pnam` or a `.nam`. Job format, outputs and commands: [docs/job.md](docs/job.md). GPL-3.0 license; credits in
[THIRD_PARTY.md](THIRD_PARTY.md).

**A young project.** Trained so far on an AMD RX 7600 (Windows) and on NVIDIA T4 (one or two, Kaggle) and L4 (Colab), both
on Linux. On two NVIDIA cards with Windows, an RTX 3070 Laptop and an RTX 4060, only the speed was measured. Other cards with Vulkan
should work but have not been tried. The job format may still gain keys. Listen to a model before you rely on it.

```
bolt train INPUT.wav CAPTURE.wav        # a model of one capture (.nam), in one go
                                        #   --16bit: usually faster; --set NAME=VALUE: another recipe
bolt new FOLDER                         # writes the job for a folder of captures
bolt train JOB [--data WAV_FOLDER] [--epochs 100] [--gpus 2]
bolt check JOB [--json]                 # can it be trained? all the problems found, without a GPU
bolt eval MODEL.pnam JOB [--csv FILE]   # how close is a finished model to each capture? without a GPU
bolt stability MODEL.pnam               # does it blow up on loud or unusual signals? without a GPU
bolt hypernetwork MODEL.pnam JOB        # how much of its hypernetwork does it use? too wide, too narrow?
bolt loudness MODEL.pnam [--out DIR]    # loudness and gain, measured again
bolt watch JOB                          # follows a training of another process
bolt bench [--gpus 2] [--json]          # how fast is this card? needs no captures
```

## Download

**Windows:** `bolt-windows-x64.zip` from the [releases](https://github.com/IllusionFpv/bolt-trainer/releases). Unzip it and run
`bolt.exe` from a terminal: nothing to install. It needs a processor with AVX2 and a graphics driver with Vulkan. The program is not
signed, so Windows may warn you the first time. Start with `bolt bench`, which tells whether your card works and how fast it is.

**Linux:** `bolt-linux-x64.zip`, from the same page. Unzip it and run `./bolt` from a terminal. It needs an x86-64 processor with
AVX2, glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36...) and a graphics driver with Vulkan (`libvulkan.so.1`).

**Mac, to be tried:** so far it has trained only on GitHub's virtual Macs, so neither the speed on a real one nor every driver is known.
It is not in the releases yet: `bolt-macos-arm64.zip` is in the artifacts of the
[Mac workflow](https://github.com/IllusionFpv/bolt-trainer/actions/workflows/mac.yml) (you need to be signed in to GitHub). It needs an
Apple processor (not Intel) and macOS 13.3 or later. The Vulkan drivers are inside: KosmicKrisp, with macOS 26, or else MoltenVK. The
program is not signed by Apple and macOS blocks it: after unzipping, run `xattr -dr com.apple.quarantine bolt` once in the folder that
contains `bolt/`, then `cd bolt` and `./bolt bench`. `BOLT_VULKAN_DRIVER=moltenvk` in front of the command chooses the driver.

## From captures to a model

Put in a folder `input.wav`, the signal you played through the pedal, and the captures, with the knobs in their names:

```
input.wav   drive-0_tone-5.wav   drive-4.5_tone-7.wav   drive-10_tone-2.wav   ...
```

```
bolt new my-pedal        # finds the knobs, sets some captures aside for validation, writes job.json
bolt train my-pedal      # writes my-pedal/model.pnam
```

**A single capture** makes a static model: no knobs, an ordinary `.nam`. One command is enough:

```
bolt train input.wav my-amp.wav      # writes my-amp/model.nam
```

Run it again to go on after a stop, or with a higher `--epochs` to train longer. To try another recipe: `--set seed=1`,
`--set loss.spectral_weight=0.001`... `bolt help recipe` lists what can be set. `--skip-start SECONDS`
leaves out the start of the input; with NAM's own inputs Bolt already skips the part that repeats the validation.

If you captured with ParaNAM Trainer, point `bolt new` at the project folder instead: nothing to rename, and delays are already
measured, and a Linear Volume keeps its measured curve. Tried on a real project: a fuzz recorded with its Tone, Sustain and Volume.
Details: [docs/job.md](docs/job.md).

What it does: HyperA2 and static A2 (Lite, Full or both), mse and dual_file_esr losses, MRSTFT, Adam, 16-bit, choice of the best model by
validation, pause and resume. Steps whose gradient is not finite are skipped. Anything else is rejected. `train_esr` is missing from the metadata.

![Bolt training a parametric model: ESR curves of Full and Lite, speed and progress](docs/images/progress.gif)

## How fast is your card?

Without a graphics card that can train, `bolt train JOB --device cpu` uses the processor: the same training, much slower.

`bolt bench` times the same step as `bolt train`, on made-up data, in about 40 s (`--device cpu`: the processor). An RX 7600:

```
                  32-bit    16-bit
Full + Lite        128.7     190.4   (+48%)
Full               174.2     271.4   (+56%)
Lite               462.8     592.4   (+28%)
```

Close games and other programs that use the card first. `--json` is for comparing versions or cards.

## The screen

Run `bolt train` in a terminal and it shows the training live; `bolt watch JOB` opens the same screen on a training started
elsewhere. It does not need the WAVs. The drawing fills the window. Drawing runs on its own thread, so training does not wait for it. Press `v` to change view:

| View | What it shows |
|---|---|
| `progress` | the ESR of every epoch, Full in blue and Lite in orange, with the best one marked |
| `weights` | the weights that link each layer to the next: amber positive, blue negative, a white flash where they changed the most |
| `map` | all the weights, one profile per layer: positive up, negative down |
| `knobs` | a 220 Hz sine through the model as it is now, with volume and distortion: turn the knobs and see what changes |
| `net` | the hypernetwork: from the knobs to the weights, and how much each layer moves |

A static model has no knobs and no hypernetwork: `knobs` becomes `sound`, the same sine without knobs, and `net` is not there.

| `weights` | `map` |
|---|---|
| ![The weights view](docs/images/weights.gif) | ![The map view](docs/images/map.gif) |
| **`knobs`** | **`net`** |
| ![The knobs view](docs/images/knobs.gif) | ![The net view](docs/images/net.gif) |

With `r` the rocket flies along the epochs. At the end the black hole swallows it, and a pedal comes out (here the last epochs go by faster
than they did):

![The end of a training: the rocket falls into the black hole and a pedal comes out](docs/images/finish.gif)

| Key | What it does |
|---|---|
| `v` | next view |
| `r` | in `progress`: the rocket flies along the epochs, towards a black hole, out of which a pedal comes at the end, instead of across the screen |
| `s` | sounds on or off: one for a new best ESR, one for the end, and then a short guitar riff. Off at the start |
| `i` | info: the card, the precision and the whole recipe |
| `p` | pause and resume |
| `q` | stop (in `bolt watch`, just closes the screen) |
| arrows | choose a knob and turn it, in `knobs` and `net` |

The pictures need a terminal with sixel images, such as a recent Windows Terminal, xterm or foot; elsewhere the screen is
drawn with characters. When the output goes to a file, plain lines are printed instead. `PNAM_SCREEN=0` turns the screen off,
`PNAM_SIXEL=0/1` chooses characters or images, `PNAM_VIEW=0..4` sets the starting view, `PNAM_INFO=1` opens the info (`i`: card, precision, recipe),
`PNAM_ROCKET=1` starts with the rocket along the epochs, `PNAM_SOUND=1` with the sounds on. A new best is only heard if it is at least
5% better than the last one heard, and at most every 20 seconds. With the sounds on, `bolt train` closes about
5 seconds after the end, when the riff is over. On Linux the sounds need `paplay`, `pw-play` or `aplay`.

## Building

You need the Vulkan SDK. After cloning: `git submodule update --init --recursive`.

- **Windows:** Visual Studio with the C++ tools and LLVM (`C:\Program Files\LLVM`), then `.\build.cmd`: the program is
  `build\bolt.exe`. It needs a processor with AVX2 and a graphics driver with Vulkan, nothing else to install.
  `python package.py` makes the zip to give to others.
- **Linux:** CMake, Ninja, clang or g++: `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build --target bolt`.
  For a program to give to others add `-DBOLT_PORTABLE=ON`, then `python3 package.py` makes the zip.
  If the SDK does not include the loader, point to the system one: `-DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so.1`.
- **Mac:** an Apple processor, Xcode 16 or later, CMake, Ninja and the Vulkan SDK with MoltenVK and KosmicKrisp, with `VULKAN_SDK` set. Same
  commands as on Linux; `python3 package.py` puts the loader and the two drivers in the zip.

`loudness_input.wav`, next to the program, is needed for the loudness metadata: move it together with the program. The sounds of the
screen, `sound_best.wav`, `sound_finished.wav` and `sound_riff.wav`, are there too; you can put your own in their place.

## How it is made

- `cli/bolt.cpp`: commands and training loop. `cli/eval.h`: `bolt eval`. `cli/stability.h`: `bolt stability`. `cli/inspect.h`: `bolt hypernetwork`, `bolt loudness`. `cli/screen.h`, `wave.h`, `sixel.h`: the screen in the terminal.
- `core/a2.h`: the A2 on the cpugrad backend. `core/gpu_a2.h`: on the GPU, weights written at every step and gradients read
  back (in the order of `.nam` files); `Forward`/`Backward` and `Step` (a whole step in a single submission).
- `core/cpu_a2.h`: the same step on the processor (`--device cpu`), a copy of the network for each window. `tests/cpu_step.cpp` compares the two.
- `core/hypernet.h`: hypernetwork and Adam. `core/bolt_job.h`: `job.json`, its checks, model structure and initial weights.
  `core/new_job.h`: `bolt new`.
  `core/job.h`: captures, WAVs and ParaNAM Trainer's job. `core/export.h`: `.pnam`, `.nam`, loudness and gain, checkpoint.
  `core/control.h`: progress and commands (`progress.json`, `command.json`). `core/lock.h`: one training at a time per job.
- `deps/cpugrad`: a fork of cpugrad, branch `pnam`. Differences from the original: spectral convergence in the MRSTFT (three
  more kernels), waveform loss, 16-bit activations, and the work of DLC86 (`THIRD_PARTY.md`), of which Bolt uses only the
  kernels of the program in the build. How to bring in Mike's updates: [docs/cpugrad.md](docs/cpugrad.md).

**16-bit** (`half_precision`, off by default): fp16 activations and bf16 layer gradients, computed in fp32; input, output,
loss, spectra, weights and Adam stay in fp32. About +48% on an RX 7600 and +42% on an RTX 3070 Laptop (Full + Lite). It needs
`storageBuffer16BitAccess`. On a TS808 (100 epochs, 5 seeds each) the ESR of 16-bit
and 32-bit could not be told apart, for Full and for Lite: the seed moves it more. A difference below about 40% could still hide there.

**Uniform weights:** with NVIDIA's driver the convolutions read their weights from uniform buffers, which is faster there; elsewhere
they do not, because on an RX 7600 nothing changes. It is not part of the recipe: the results are the same but for rounding. `bolt bench`
and the info (`i`) say whether it is on; `BOLT_UNIFORM_WEIGHTS=0` or `1` decides for any card.

**Speed** (`bolt bench`, training steps per second, batch 16, windows of 8192 samples):

| Card | Full + Lite, 32-bit | Full + Lite, 16-bit | Full, 16-bit | Lite, 16-bit |
|---|---|---|---|---|
| AMD RX 7600 | 128 | 190 | 271 | 592 |
| NVIDIA RTX 3070 Laptop | 78 | 111 | 154 | 359 |

The bench trains with mse; with dual_file_esr, the loss of a new parametric job, the speed is the same (measured on the RX 7600).
A real parametric job with 21 captures and two knobs, Full + Lite, 16-bit: 200 epochs in 5 minutes on the RX 7600, at 189 steps per second.

**ParaNAM Trainer jobs** (`spec.json` + `fast-cpu-template.json`) can be read too, also for the static A2. They write
`member-0/model_parametric.pnam` (or `model.nam`), `pnam-resume.bin` ([format](docs/checkpoint.md)) and `resume-0.json` in the job folder. Use a copy of the
job.

## Tests

```
python tests/check_job.py build/bolt.exe            # format, initial weights, errors: no GPU needed
python tests/check_job.py build/bolt.exe --new      # bolt new
python tests/check_job.py build/bolt.exe --train    # a training of a few seconds
python tests/regression.py build/bolt.exe           # does it still learn the same way?
python tests/regression.py build/bolt.exe --exact   # and is every training, done twice, identical to the last bit?
```

The CI runs them all on every change, on a software Vulkan: `regression.py` repeats two small trainings and compares the ESR of
every epoch with `regression.json`, within 1%. If a change to the results is wanted, `--write` updates the reference. With `--exact`
each training is done twice, and ESR and checkpoint must be identical: this holds on one machine, not between different cards or
drivers. On Linux start it with `setarch -R`, because the last digits also change with the memory addresses. Speed is not checked
there: measure it with `bolt bench` on a real card, before and after.

- Against ParaNAM Trainer (with its Python): `compare_engine.py` with `a2_step` (kernels), `compare_train.py` (gradients and
  parameters), `compare_export.py` (loudness and gain), `make_static_job.py` (a static job from a pair of WAVs).
- Does a change make the ESR better? `compare_esr.py JOB OLD/bolt.exe NEW/bolt.exe --out FOLDER` trains the same job with both,
  with five seeds each, and says better, worse or not known. `--job-b` compares two recipes. It takes ten trainings: use a small
  dataset. With the same `--out`, those already done are not repeated.
- `watch_logs.py NAME=FILE.log ...`: follows a comparison between trainers live.
- In the test programs `PNAM_16BIT=1` turns 16-bit on.

## Using Bolt's code in your project

Bolt is GPL-3.0: you can use, change and redistribute its code, also in part, under the terms of that license. They include
keeping the copyright and license notices, saying that you changed the files, and giving the source under the GPL too.

If you use parts of Bolt, we also ask you to name it where your users can see it (README, credits or "about" page), with a
link and what you took. This is a request, not an extra condition of the license. For example:

> Parts of the training engine are adapted from [Bolt](https://github.com/IllusionFpv/bolt-trainer) by IllusionFpv (GPL-3.0).

Or, in a list of third-party code, with the files (name only those you used):

```markdown
- [Bolt](https://github.com/IllusionFpv/bolt-trainer) (GPL-3.0-only,
  copyright (c) 2026 IllusionFpv): parts of `YOUR_FILE` are
  adapted from Bolt's `core/a2.h` (copyright (c) 2026 Mike Oliphant),
  `core/gpu_a2.h` and `core/hypernet.h`.
```

Some of Bolt comes from other projects, such as the A2 model (`core/a2.h`), by Mike Oliphant: if you use those parts, credit
their authors too. They are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
