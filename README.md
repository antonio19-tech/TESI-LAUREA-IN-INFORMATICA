# Parkinson Disease: classificazione dalla scrittura a mano

Codice della tesi **"Segmentazione di serie temporali per l'analisi dell'handwriting nei pazienti con morbo di Parkinson"** (Università degli Studi di Bari "Aldo Moro", A.A. 2025/2026).

Il progetto classifica pazienti con malattia di Parkinson (PD) e persone sane a partire dai segnali registrati da una tavoletta grafica mentre scrivono e disegnano. Confronta diverse rappresentazioni dei dati e diverse architetture di deep learning, con una valutazione rigorosa a livello di paziente.

## Idea in breve

Ogni registrazione è una serie temporale multivariata (posizione, pressione, inclinazione della penna). Il lavoro mette a confronto tre rappresentazioni dei dati:

| Rappresentazione | Descrizione |
|---|---|
| **Serie grezza** | La sequenza completa di un paziente, ridotta in lunghezza (downsampling) |
| **Segmenti a finestra fissa** | Finestre scorrevoli (128 campioni) classificate una per una e poi aggregate per paziente |
| **Segmenti HMM** | La serie viene divisa da un modello di Markov nascosto (HMM gaussiano) in tratti omogenei, che corrispondono a gesti diversi della scrittura |

| Modello | File |
|---|---|
| CNN 1D (su serie e segmenti) | `src/model/vanilla_cnn1D.py` |
| Mamba (modello a stati, scritto in PyTorch puro) | `src/model/mamba_sequence_classifier.py` |
| CNN 1D + Mamba (la CNN codifica ogni segmento, Mamba legge la sequenza di segmenti) | `src/model/cnn_mamba_classifier.py` |

La configurazione finale della tesi segmenta con l'HMM **solo il training set** e fa classificare alla CNN 1D la registrazione completa di ciascun paziente.

## Dataset

Si usa il dataset pubblico **PaHaW** (*Parkinson's Disease Handwriting Database*, Drotár et al., 2016): pazienti con Parkinson e controlli sani che eseguono 8 compiti di scrittura e disegno (spirale, lettere, parole, frase). Per ogni campione la tavoletta registra 7 grandezze: coordinate `x` e `y`, tempo, stato del pulsante, azimut, altitudine e pressione.

I dati **non sono inclusi** nel repository (la cartella `data/` è ignorata da Git). Vanno scaricati separatamente e posizionati così:

```
data/PaHaW/
├── PaHaW_files/corpus_PaHaW.xlsx    # metadati e diagnosi
└── PaHaW_public/                    # file .svc dei pazienti
```

I percorsi si cambiano in `config/general.yaml`.

## Struttura del repository

```
config/            parametri degli esperimenti (YAML)
  general.yaml       percorsi, seed (11)
  preprocessing/     esclusione di pazienti
  model/             iperparametri e lista degli esperimenti
src/
  data/              lettura dei file .svc, dataset PyTorch
  preprocess/        serie temporali, segmenti, segmentazione HMM
  model/             CNN 1D, Mamba, CNN+Mamba
  metrics/           accuracy, F1, AUC, precision, recall, specificità
  run/
    preprocess/      costruzione dei dataset
    model/           pipeline di addestramento e valutazione
    reporting/       salvataggio dei risultati in CSV/JSON
  notebooks/         un notebook per ciascun esperimento
  explainability_out/  esempi di stati HMM e parametri
experiments/       risultati: metriche per fold e riassunti
segmentazione_hmm_task8/   esempio di segmentazione HMM per paziente
tests/             test automatici
```

## Valutazione

- **Cross-validation a 5 fold stratificata e per paziente**: le registrazioni dello stesso paziente non finiscono mai contemporaneamente in training e validazione.
- **Normalizzazione calcolata solo sul training** di ogni fold, e salvata insieme ai risultati.
- **Segmentazione HMM addestrata solo sul training** e variante di controllo con validazione segmentata o intera (`train seg - val seg` / `train seg - val no`).
- Metriche: accuracy, F1, AUC, precision, recall, specificità; per ogni esperimento si salvano storia di addestramento, metriche del miglior epoch e riassunto dei fold.
- Seed fisso (`11`) per la riproducibilità.

I risultati di tutte le prove stanno in `experiments/`, in una cartella per ogni combinazione di modello, compito e segnale.

## Spiegabilità

Per capire su cosa si basa il classificatore ci sono due strumenti:

- **Grad-CAM** e **attribuzione delle feature** (`src/run/model/run_gradcam_explainer.py`, `run_feature_attribution.py`);
- **visualizzazione degli stati dell'HMM** sulla traiettoria, in `src/explainability_out/` e `segmentazione_hmm_task8/`.

## Come usarlo

Requisiti: Python 3.12 o superiore. Si consiglia una GPU per addestrare le reti.

```bash
git clone https://github.com/antonio19-tech/pdCLONE.git
cd pdCLONE
python -m venv .venv
.venv\Scripts\activate        # Windows (su Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Poi, con i dati al loro posto:

1. apri uno dei notebook in `src/notebooks/` (per esempio `timeseries + cnn.ipynb` per il caso più semplice, oppure `hmm_cnn(train seg - val no).ipynb` per la configurazione finale);
2. esegui le celle dall'inizio: il notebook legge i parametri da `config/`, costruisce i dataset, addestra i modelli sui 5 fold e scrive i risultati in `experiments/`.

Il dispositivo (`cuda:0`, `cuda:1`) e il numero di epoche si cambiano in `config/model/`.

I test si lanciano dalla radice del progetto con:

```bash
pytest
```

## Stato del lavoro

Il codice documenta una ricerca in corso di consolidamento. Alcune scelte (iperparametri, compito, segnali, configurazione dell'HMM) sono state riviste per essere selezionate solo sui fold di training tramite grid search. Alcuni notebook rappresentano studi ablativi, non la metodologia finale.

## Licenza

Rilasciato con licenza [MIT](LICENSE).
