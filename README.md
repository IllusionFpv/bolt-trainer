# Trainer Bolt

(Si chiamava «snello» fino al 2026-12-23; `motore = "snello"` nei file già scritti si legge ancora.)

Addestratore C++ per i NAM parametrici (HyperA2), senza torch: `docs/studio.md`, "Trainer Bolt". GPL-3.0-only (il modello
A2 viene da nam-cpu-trainer di Mike Oliphant); `deps/cpugrad` è MIT.

- `core/a2.h`: l'A2 sul backend di cpugrad. `core/gpu_a2.h`: sulla GPU, pesi scritti a ogni passo e gradienti riletti
  (ordine dei file `.nam`); `Forward`/`Backward` e `Step` (passo intero in un solo invio, MSE + MRSTFT).
- `tests/`: `a2_step` + `compare_engine.py` (contro il motore Vulkan del ParaNAM Trainer, col suo Python), `a2_bench` (it/s).

Serve: Visual Studio 2022, LLVM (`C:\Program Files\LLVM`), Vulkan SDK.

```
git submodule update --init --recursive
trainer\build.cmd                       # in %USERPROFILE%\vstomp_lavoro\trainer\build
python trainer\tests\compare_engine.py %USERPROFILE%\vstomp_lavoro\trainer\build\a2_step.exe
%USERPROFILE%\vstomp_lavoro\trainer\build\a2_bench.exe 1000
```

**cpugrad è modificato**: la MRSTFT sulla GPU ha anche la convergenza spettrale (tre kernel in più). La modifica sta in
`patches/cpugrad-pnam.patch`; dopo un clone: `git -C trainer/deps/cpugrad apply ../../patches/cpugrad-pnam.patch`.
Non ancora in un fork (serve il via dell'utente) né proposta a monte.

- `core/hypernet.h` (ipernetwork e Adam come nel worker), `core/job.h` (spec.json + template + WAV), `core/export.h`
  (.pnam, .nam, loudness e gain, checkpoint), `cli/bolt.cpp`.
- `core/bolt_job.h`: il job di Bolt (`job.json`, formato in `docs/bolt-formato.md`), il suo controllo, struttura del modello e
  pesi iniziali. `tests/check_job.py`: le prove, senza scheda; con `--addestra` anche un addestramento di pochi secondi.
- `tests/compare_train.py` (gradienti e parametri contro il worker), `tests/compare_export.py` (loudness e gain),
  `tests/make_static_job.py` (job statico da una coppia di WAV, con la ricetta dell'app).
- `tests/guarda.py NOME=FILE.log ...`: durante un confronto, epoca, velocità ed ESR di ogni trainer, ogni secondo.

```
bolt train JOB [--data CARTELLA_WAV] [--epochs 100] [--gpus 2]
bolt check JOB [--json]                 # si puo' addestrare? tutti i problemi trovati, senza scheda
bolt watch JOB                          # segue un addestramento di un altro processo
python trainer\tests\check_job.py bolt.exe [--addestra]
python trainer\tests\compare_train.py bolt.exe CARTELLA_JOB CARTELLA_WAV
```

JOB e' una cartella con `job.json`, oppure con il job di ParaNAM (`spec.json`), che vale ancora anche nella forma di prima
(`bolt JOB --dati ...`; il programma si chiamava `pnam_train`). Con `job.json` scrive li' `model.pnam`, `checkpoint.bin` e
`progress.json`. Col job di ParaNAM scrive in CARTELLA_JOB: `member-0/model_parametric.pnam` (o `model.nam`) e `pnam-resume.bin` (riprende da lì): usare una
copia del job, non quello di ParaNAM.

Avanzamento e comandi (`core/control.h`): scrive `progress.json` e `resume-0.json` e legge `command.json`
({"action": "pause" | "stop"}), come il worker di ParaNAM; l'epoca a metà si butta. Nello studio:
`vforge set A/D 'addestramento.motore="bolt"'` (sul PC il job lo scrive `vforge pack` e lo lancia
`scripts/train_pc/bolt_job.py`; in cloud lo prepara ancora `vulkan_job.py --bolt`).

**16 bit** (spento di serie): con l'opzione «16 bit» della ricetta (`fast_cpu_vulkan_16bit` nel job) attivazioni in fp16 e
gradienti di strato in bf16, conti in fp32: circa +45% (ds1a, RX 7600: 125 → 182 it/s). Serve `storageBuffer16BitAccess`.
Ingresso, uscita, loss, spettri, pesi e Adam restano in fp32. I kernel a 16 bit sono gli stessi sorgenti compilati con
`-DHALF`. Nei programmi di prova si accende con `PNAM_16BIT=1` (`compare_engine.py` usa soglie più larghe). Sul TS808, solo Full,
200 epoche: ESR 0,0088, identico rivalutando il modello a 32 bit; il Lite a 16 bit non è ancora verificato.

**Colab e Kaggle**: `scripts/colab/vulkan_cloud.py` compila `bolt` sul kernel (`pack_bolt.py` fa lo zip dei
sorgenti); solo compilazione, per prova: `python vulkan_cloud.py --compila trainer_bolt.zip CARTELLA`. Su Linux va
indicato il loader di sistema (`libvulkan.so.1`), perché l'SDK scaricato non lo contiene. Non ancora provato in cloud.

Sa fare: HyperA2 e A2 statico (packed), loss mse e dual_file_esr, Adam, scelta del migliore per validazione. Il resto lo
rifiuta. Manca: creazione dei pesi iniziali (oggi dal template di
ParaNAM), `train_esr` nei metadati. `resources/loudness_input.wav` viene da neural-amp-modeler (MIT).

