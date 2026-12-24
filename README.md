# Bolt

Addestratore C++ per i NAM parametrici (HyperA2) sulla GPU, con Vulkan e senza PyTorch. Prende una cartella con un `job.json`
e i WAV, e scrive un `.pnam`. Formato del job, uscite e comandi: [docs/job.md](docs/job.md). Licenza GPL-3.0; crediti in
[THIRD_PARTY.md](THIRD_PARTY.md).

```
bolt train JOB [--data CARTELLA_WAV] [--epochs 100] [--gpus 2]
bolt check JOB [--json]                 # si puo' addestrare? tutti i problemi trovati, senza scheda
bolt watch JOB                          # segue un addestramento di un altro processo
```

Sa fare: HyperA2 (Lite, Full o tutte e due), loss mse e dual_file_esr, MRSTFT, Adam, 16 bit, scelta del migliore per
validazione, pausa e ripresa. Il resto lo rifiuta. Manca `train_esr` nei metadati.

## Compilare

Serve l'SDK di Vulkan. Dopo il clone: `git submodule update --init --recursive`.

- **Windows:** Visual Studio 2022 e LLVM (`C:\Program Files\LLVM`), poi `.\build.cmd`: il programma è in `build\bolt.exe`.
- **Linux:** CMake, Ninja, clang o g++: `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build --target bolt`.
  Se l'SDK non contiene il loader, indicare quello di sistema: `-DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so.1`.

`loudness_input.wav`, accanto al programma, serve per i metadati di loudness: va spostato insieme a lui.

## Com'è fatto

- `cli/bolt.cpp`: comandi e ciclo di addestramento. `cli/schermata.h`, `onda.h`, `sixel.h`: la schermata nel terminale.
- `core/a2.h`: l'A2 sul backend di cpugrad. `core/gpu_a2.h`: sulla GPU, pesi scritti a ogni passo e gradienti riletti
  (ordine dei file `.nam`); `Forward`/`Backward` e `Step` (passo intero in un solo invio).
- `core/hypernet.h`: ipernetwork e Adam. `core/bolt_job.h`: `job.json`, il suo controllo, struttura del modello e pesi
  iniziali. `core/job.h`: catture, WAV e il job di ParaNAM. `core/export.h`: `.pnam`, `.nam`, loudness e gain, checkpoint.
  `core/control.h`: avanzamento e comandi (`progress.json`, `command.json`).
- `deps/cpugrad`: fork di cpugrad, ramo `pnam`. Le differenze dall'originale: convergenza spettrale nella MRSTFT (tre
  kernel in più), loss sulla forma d'onda, attivazioni a 16 bit.

**16 bit** (`half_precision`, spento di serie): attivazioni in fp16 e gradienti di strato in bf16, conti in fp32; ingresso,
uscita, loss, spettri, pesi e Adam restano in fp32. Circa +45% su RX 7600 (125 → 182 it/s, Full + Lite). Serve
`storageBuffer16BitAccess`. Il Lite a 16 bit non è ancora verificato.

**Job del ParaNAM Trainer** (`spec.json` + `fast-cpu-template.json`): si leggono ancora, anche per l'A2 statico, e scrivono
nella cartella del job `member-0/model_parametric.pnam` (o `model.nam`), `pnam-resume.bin` e `resume-0.json`. Usare una copia
del job. Vale anche la forma di prima, `bolt JOB --dati ...`.

## Prove

```
python tests/check_job.py build/bolt.exe               # formato, pesi iniziali, errori: senza scheda
python tests/check_job.py build/bolt.exe --addestra    # un addestramento di pochi secondi
```

- Contro il ParaNAM Trainer (col suo Python): `compare_engine.py` con `a2_step` (kernel), `compare_train.py` (gradienti e
  parametri), `compare_export.py` (loudness e gain), `make_static_job.py` (job statico da una coppia di WAV).
- `a2_bench`: it/s. `guarda.py NOME=FILE.log ...`: segue dal vivo un confronto tra trainer.
- Nei programmi di prova `PNAM_16BIT=1` accende i 16 bit.
