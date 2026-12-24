# Il job di Bolt: formato, uscite, comandi

Una cartella con `job.json` e i WAV (o un percorso ai WAV). Chi prepara il job sceglie ricetta e posizioni; Bolt addestra
e scrive il `.pnam`.

## Regole

1. **Il job contiene valori finali, non preset.** "Default", "Studio", "A2 Slower" li conosce chi prepara il job.
2. **Una chiave sconosciuta è un errore**, non si ignora. (Col job di ParaNAM Bolt rifiuta alcune opzioni che non sa fare,
   ma tace su quelle che non conosce.)
3. **Si scrive solo ciò che si sceglie.** Forma dell'A2, posizione dei pesi e bersagli dell'ipernetwork li ricava Bolt.
4. **Portabile:** percorsi relativi al job, così la stessa cartella va su PC, Kaggle e Colab.
5. **Versione:** `version` cambia solo se un job vecchio non si legge più allo stesso modo. Aggiungere una chiave
   facoltativa non la cambia; un Bolt più vecchio, per la regola 2, la rifiuta dicendo quale.

## Il job: `job.json`

Un esempio vero (un TS808), accorciato:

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
    { "name": "Mode", "type": "switch", "positions": ["stock", "forte", "off"], "default": 0 }
  ],
  "metadata": { "name": "Ibanez TS808 Tube Screamer", "gear_type": "pedal", "input_level_dbu": 12, "output_level_dbu": 38 },
  "data": {
    "sample_rate": 48000,
    "folder": "dati",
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

(`Mode` è aggiunto per mostrare un interruttore: il TS808 non ne ha.)

### Significato

| Chiave | Significato |
|---|---|
| `model.widths` | reti da addestrare: `lite`, `full` o tutte e due |
| `model.hypernetwork` | strati nascosti, rango, attivazione (`LeakyReLU` o `ReLU`); `dilated_convolutions` = modula anche quelle |
| `controls` | nell'ordine del `.pnam`. Manopola: da `min..max` a -1..1. Interruttore: un ingresso per posizione, 0 o 1. `index` facoltativo (ordine mostrato) |
| `metadata` | copiato nel `.pnam` |
| `data.folder` | relativa al job; `--data CARTELLA` la sostituisce |
| `*_range` | inizio e fine in secondi; negativi = dalla fine, `null` = fino in fondo |
| riga di `train` / `validation` | facoltativi, solo se diversi dal comune: `input`, `range`, `delay` (campioni), `input_gain_db`, `output_scale` |
| `mute` | muta sintetica (solo `train`): loss MSE non pesata, senza parte spettrale |
| `*_rate` | `start · factor^⌊passo / every⌋`; il passo conta da inizio addestramento, `every` può avere decimali |
| `clip` | norma massima del gradiente su tutte le reti assieme; `null` = niente taglio |
| `loss.waveform` | `mse` o `dual_file_esr` (con `pre_emphasis`, `raw_weight`, `floor_db`, `scale`) |
| `loss.level_exponent` | pesa ogni cattura col suo livello (ricetta Studio: 2); assente = no. `mute_reference_level`: le mute contano come a -18 dBFS |
| `loss.spectral_weight` | peso della MRSTFT; 0 = spenta |
| `half_precision` | attivazioni e gradienti di strato a 16 bit |

### Pesi iniziali

Li crea Bolt dal `seed`, con le regole del ParaNAM Trainer:

- rete di base e strati nascosti dell'ipernetwork: uniforme in ±1/√(ingressi), bias compresi (come PyTorch);
- ultimo strato dell'ipernetwork: zero. Scala di testa: `head_scale`;
- ancora: nei bersagli a basso rango, normale con deviazione 0,01, alternata (componenti pari in U, dispari in V); il resto zero.

A parità di seme i pesi **non** saranno quelli di PyTorch: uguale la distribuzione, non i numeri. Per i confronti passo per
passo, `"initial_weights": "pesi.f32"` (facoltativo) li prende da un file.

## Uscite, nella cartella del job

| File | Cosa contiene |
|---|---|
| `model.pnam` | il migliore finora, completo di loudness e gain; riscritto quando migliora |
| `checkpoint.bin` | a fine epoca; formato interno di Bolt, non fa parte del contratto |
| `progress.json` | stato, riscritto circa due volte al secondo (sempre intero: file accanto e rinomina) |
| `command.json` | lo scrive chi comanda: `{"action": "pause"}` o `{"action": "stop"}` |

`progress.json` tiene i nomi di prima, quelli del worker di ParaNAM: `status`, `epoch`, `epochs`, `completed_epoch`,
`train_batches`, `batches_completed`, `batch_fraction`, `iterations_per_second`, `eta`, `elapsed`, `device_name`, `best_esr`,
`esr_history`, `export`. Col job di Bolt cambia questo:

- `status`: `running`, `paused`, `stopped`, `completed` e il nuovo **`failed`**, con `error` (vale anche per i job di ParaNAM).
- `global_step` entra qui, e `resume-0.json` sparisce.

**Pausa e arresto** sono immediati: l'epoca a metà si butta. Chi vuole fermarsi a fine epoca aspetta `completed_epoch`
prima di scrivere il comando.

**Ripresa:** se c'è `checkpoint.bin` si continua da lì fino a `training.epochs` (totali). `model` e `controls` devono essere
quelli del checkpoint (tranne `default`, `step` e `index`), altrimenti errore. Dati e ricetta possono cambiare, come
nei dataset estesi. Se cambiano le validazioni il migliore si rimisura, perché il suo ESR non è più confrontabile.

## Comandi

| Comando | Prima (ancora letto) |
|---|---|
| `bolt train JOB [--data DIR] [--epochs N] [--gpus 2]` | `pnam_train JOB --dati ... --epochs ...`, `PNAM_GPU=2` |
| `bolt check JOB [--json]` | non c'è |
| `bolt watch JOB` | `pnam_train --guarda JOB` |
| `bolt --version` | non c'è |

`check` non usa la scheda e dice se il job si può addestrare, elencando **tutti** i motivi per cui no. Codici d'uscita: 0
finito, in pausa o fermato (quale lo dice `status`), 1 errore, 2 comando sbagliato, 3 job non valido o non supportato.

Oltre a chiavi e file, `check` trova casi che col job di ParaNAM passano in silenzio:

- **nessuna validazione utile** (vuote o tutte mute): l'ESR non è un numero e a fine corsa manca il `.pnam`;
- **validazione più corta del campo ricettivo** (6.346 campioni);
- **cattura con meno di un batch di finestre**: non viene mai usata.

Non legge i campioni delle catture di addestramento (centinaia di file): una cattura vera del tutto silenziosa con
`dual_file_esr` si scopre solo al lancio, con un errore.
