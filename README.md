# SIDD Image Denoising Project

Progetto universitario di Machine Learning e Deep Learning — Università Kore di Enna.

Il progetto implementa un **Convolutional Denoising Autoencoder (CDAE)** in PyTorch per ridurre il rumore reale delle immagini del dataset SIDD (Smartphone Image Denoising Dataset).

## Obiettivo

Ricostruire un'immagine pulita a partire da un'immagine rumorosa, preservando per quanto possibile struttura, colori e dettagli. L'addestramento utilizza coppie noisy/ground truth: l'immagine rumorosa costituisce l'input e quella pulita il target di ricostruzione.

## Dataset

Viene utilizzata la versione **SIDD Small sRGB Only**, con 160 coppie di immagini RGB:

- `NOISY_SRGB_010.PNG`: input rumoroso;
- `GT_SRGB_010.PNG`: ground truth.

Il dataset non è incluso nel repository.

### Download del dataset

- [Sito ufficiale del dataset SIDD](https://abdokamel.github.io/sidd/)
- [Download alternativo — SIDD_Small_sRGB_Only.zip (6,2 GB)](https://drive.google.com/file/d/16d9dUdWpsEilmpBjfmH6rBg3IvSo-aSB/view?usp=sharing)

Il collegamento alternativo rende disponibile lo stesso archivio utilizzato nell'esperimento, senza necessità di autenticazione. Il download originale dal sito ufficiale non risultava funzionante al momento della verifica del 19 dicembre 2026.

Google Drive potrebbe segnalare che il file è troppo grande per la scansione antivirus. Per avviare il download, selezionare «Scarica comunque».

**Riferimento bibliografico:** Abdelrahman Abdelhamed, Stephen Lin, Michael S. Brown, *A High-Quality Denoising Dataset for Smartphone Cameras*, IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2018.

Il dataset è attribuito ai rispettivi autori. Per le condizioni di utilizzo e redistribuzione, consultare la licenza riportata sul sito ufficiale e conservare gli avvisi di copyright e il testo della licenza originale.

Estrarre il dataset nella seguente struttura:

```text
SIDD-progetto/
└── dataset/
    └── SIDD_Small_sRGB_Only/
        └── Data/
            └── <cartella campione>/
                ├── NOISY_SRGB_010.PNG
                └── GT_SRGB_010.PNG
```

Il percorso predefinito è gestito da `config.py`; può essere sostituito mediante la variabile d'ambiente `SIDD_DATASET_PATH`.

### Suddivisione dei dati

Lo split viene effettuato in `split_dataset()` in `train.py`, prima dell'estrazione delle patch, raggruppando le immagini per identificativo della scena. Il seed è 42. Le proporzioni 80/10/10 si riferiscono alle scene, non direttamente al numero di immagini.

| Subset | Scene | Coppie | Percentuale immagini |
|---|---|---:|---:|
| Training | 001, 002, 003, 005, 006, 007, 009, 010 | 125 | 78.12% |
| Validation | 004 | 15 | 9.38% |
| Test | 008 | 20 | 12.50% |

Le scene sono disgiunte, evitando che fotografie della stessa scena compaiano in subset differenti. Gli indici vengono salvati in `outputs/split_indices.pth` e riutilizzati durante la valutazione.

### Preparazione dei dati

Durante ogni epoca vengono estratte 8 patch casuali RGB da 128 × 128 pixel per ciascuna coppia di training, usando le stesse coordinate per input e target. I pixel sono normalizzati nell'intervallo [0, 1]. Le 1000 coppie di patch vengono precaricate in RAM a ogni epoca, riducendo le ripetute decodifiche delle immagini PNG. Il DataLoader mescola le patch e le organizza in batch da 8.

Validation e test utilizzano invece le immagini complete, senza ridimensionamento.

## Architettura del modello

Il modello `DenoisingAutoencoder`, definito in `model_classes/autoencoder.py`, è un autoencoder convoluzionale undercomplete, privo di connessioni residuali tra input e output.

```text
Input RGB        3 × 128 × 128
      ↓ Encoder
Conv2d + ReLU   32 × 64 × 64
Conv2d + ReLU   64 × 32 × 32
Conv2d + ReLU  128 × 16 × 16
      ↓ Spazio latente
      ↓ Decoder
ConvTranspose2d + ReLU  64 × 32 × 32
ConvTranspose2d + ReLU  32 × 64 × 64
ConvTranspose2d + Sigmoid 3 × 128 × 128
      ↓
Output RGB       3 × 128 × 128
```

Le convoluzioni utilizzano kernel 3 × 3, stride 2 e padding 1; le convoluzioni trasposte utilizzano anche output padding 1. La Sigmoid finale mantiene i valori nell'intervallo [0, 1].

Il tensore latente contiene 32.768 elementi rispetto ai 49.152 dell'input: una riduzione del 33,33% del numero di elementi. Il modello ha **186.371 parametri addestrabili**.

### Ricostruzione delle immagini complete

`reconstruction.py` suddivide l'immagine in patch da 128 × 128 con stride 96 (sovrapposizione di 32 pixel nelle regioni regolari). Le patch vengono elaborate in batch e ricomposte mediando le predizioni nelle zone sovrapposte. Le posizioni ai bordi sono gestite in modo da coprire tutta l'immagine. L'output conserva la risoluzione originale.

## Addestramento

| Parametro | Valore |
|---|---|
| Framework | PyTorch |
| GPU dell'esperimento | NVIDIA Tesla T4 (Google Colab) |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 8 |
| Patch per immagine per epoca | 8 |
| Patch per epoca | 1000 |
| Batch per epoca | 125 |
| Epoche massime | 50 |
| Early Stopping patience | 10 |
| Random seed | 42 |

La funzione obiettivo è:

```text
Loss = 0.5 * MSE + 0.5 * L1
```

La MSE penalizza quadraticamente gli errori, mentre la L1 misura l'errore assoluto medio. Dopo ogni epoca viene calcolata la loss sulle immagini complete del validation set. Il modello con validation loss minima viene salvato separatamente dall'ultimo checkpoint.

Il checkpoint contiene lo stato del modello, dell'ottimizzatore, lo storico delle loss, lo split, il contatore di early stopping e gli stati dei generatori casuali utilizzati. Se presente, permette di riprendere l'addestramento dall'epoca successiva all'ultima salvata.

### Risultati dell'addestramento

| Indicatore | Valore |
|---|---:|
| Epoche effettive | 34 |
| Migliore epoca | 24 |
| Training loss iniziale | 0.057120 |
| Training loss finale | 0.007444 |
| Validation loss iniziale | 0.017166 |
| Validation loss finale | 0.006537 |
| Migliore validation loss | 0.006083 |

L'early stopping è intervenuto all'epoca 34, dopo 10 epoche consecutive senza miglioramento della validation loss. Per il test sono stati utilizzati i pesi dell'epoca 24.

![Curve di training e validation](outputs/training_validation_loss.png)

## Valutazione

`evaluate.py` carica i pesi migliori e gli indici del test set salvati durante il training. Le metriche vengono calcolate su tutti i pixel di ciascuna immagine, confrontando sia l'input rumoroso sia l'output ricostruito con la stessa ground truth. I risultati complessivi sono medie per immagine, con uguale peso per ogni fotografia.

- **MSE (Mean Squared Error):** errore quadratico medio; minore è migliore.
- **PSNR (Peak Signal-to-Noise Ratio):** rapporto espresso in dB, calcolato a partire dalla MSE e dal valore massimo del segnale (1 per immagini normalizzate); maggiore è migliore.
- **SSIM (Structural Similarity Index):** similarità strutturale, calcolata considerando i canali RGB; valori più vicini a 1 indicano maggiore similarità.

### Risultati quantitativi

Risultati sulle 20 immagini complete del test set:

| Metrica | Noisy | Denoised | Variazione |
|---|---:|---:|---:|
| MSE | 0.003829 | 0.001289 | −66.34% circa |
| PSNR | 26.467438 dB | 29.862746 dB | +3.395308 dB |
| SSIM | 0.567453 | 0.644585 | +0.077132 |

Il PSNR migliora in 16 immagini su 20 (80%) e diminuisce nelle restanti 4. Le metriche medie indicano un miglioramento complessivo, non uniforme su tutti i campioni.

I risultati per ogni fotografia sono disponibili in [`outputs/test_metrics.csv`](outputs/test_metrics.csv).

### Risultati qualitativi

Lo script seleziona automaticamente il campione con il maggiore incremento del PSNR, quello con incremento più vicino alla media e quello con il minore incremento.

| Caso | PSNR noisy | PSNR denoised | Variazione approssimata |
|---|---:|---:|---:|
| Migliore | 21.16 dB | 31.02 dB | +9.86 dB |
| Peggiore | 31.90 dB | 25.30 dB | −6.60 dB |

![Confronto tra immagini noisy, denoised e ground truth](outputs/comparison_examples.png)

### Limiti e sviluppi futuri

L'analisi visiva di una regione ingrandita del caso migliore mostra una riduzione del rumore cromatico accompagnata da una perdita di dettagli fini (oversmoothing). Alcune immagini inizialmente poco rumorose subiscono inoltre un peggioramento del PSNR. La compressione latente e la funzione obiettivo sono possibili fattori, ma non sono stati isolati sperimentalmente.

Validation e test contengono una sola scena ciascuno: i risultati non dimostrano una generalizzazione a tutte le tipologie di immagini. Possibili sviluppi futuri comprendono una valutazione su più scene indipendenti, il confronto con filtri tradizionali di denoising e lo studio di architetture e loss orientate alla conservazione dei dettagli. Tali esperimenti non sono inclusi nei risultati riportati.

## Struttura del repository

```text
SIDD-progetto/
├── data_classes/
│   ├── __init__.py
│   └── sidd_dataset.py
├── model_classes/
│   ├── __init__.py
│   └── autoencoder.py
├── outputs/
│   ├── comparison_examples.png
│   ├── denoising_autoencoder.pth
│   ├── loss_history.pth
│   ├── split_indices.pth
│   ├── test_metrics.csv
│   └── training_validation_loss.png
├── .gitattributes
├── .gitignore
├── check_dataset.py
├── config.py
├── evaluate.py
├── reconstruction.py
├── requirements.txt
├── test.py
├── train.py
└── README.md
```

`dataset/`, `venv/`, il checkpoint di ripresa e le tre ricostruzioni a risoluzione originale sono esclusi dal versionamento. Le ricostruzioni possono essere rigenerate tramite `evaluate.py`.

## Installazione ed esecuzione

Clonare il repository:

```bash
git clone https://github.com/matteofailla/SIDD-progetto.git
cd SIDD-progetto
```

Creare un ambiente virtuale:

```bash
python -m venv venv
```

Attivarlo su Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Su Linux/macOS:

```bash
source venv/bin/activate
```

Installare le dipendenze:

```bash
pip install -r requirements.txt
```

Le dipendenze principali sono PyTorch, torchvision, NumPy, Pillow, Matplotlib, scikit-image e tqdm. Per l'addestramento è consigliata una GPU CUDA con una versione compatibile di PyTorch. Gli script selezionano automaticamente CUDA quando disponibile, altrimenti CPU.

### 1. Controllo del dataset

Dopo aver scaricato e posizionato il dataset, eseguire:

```bash
python check_dataset.py
```

Verificare il caricamento delle 160 coppie e le dimensioni delle immagini e delle patch.

### 2. Valutazione del modello già addestrato

Il repository include i pesi migliori e lo split dell'esperimento. Non è necessario ripetere il training per effettuare la valutazione:

```bash
python -u test.py
```
Il file test.py costituisce il punto di ingresso per la valutazione, in conformità al template universitario, e richiama la funzione evaluate() definita in evaluate.py, che può essere eseguito anche direttamente.
Lo script genera il CSV delle metriche, il confronto visivo e le tre immagini ricostruite a risoluzione originale.

### 3. Nuovo addestramento o ripresa

Prima di un nuovo esperimento, conservare una copia della cartella `outputs/`: gli script possono sovrascrivere i risultati pubblicati. Per partire da zero, assicurarsi che `outputs/training_checkpoint.pth` non sia presente (spostarlo in una cartella di backup se necessario).

```bash
python -u train.py
```

Se il checkpoint è presente, lo script riprende automaticamente dall'ultima epoca salvata, rispettando il contatore di early stopping. Al termine, eseguire nuovamente `evaluate.py`.

### Google Colab

L'esperimento è stato condotto su Google Colab con GPU Tesla T4. Per replicarlo, selezionare un runtime GPU, clonare il repository, rendere disponibile il dataset nel percorso previsto e avviare gli script dalla directory del progetto. È consigliato conservare `outputs/` su Google Drive, ad esempio mediante un collegamento simbolico, per mantenere i checkpoint anche dopo la disconnessione del runtime. Poiché il repository contiene già una cartella `outputs/`, prima di creare il collegamento simbolico occorre conservarne una copia e spostarla, evitando di sovrascrivere eventuali risultati già presenti su Drive.

## Riproducibilità

Lo split è generato con seed 42 e salvato su disco; la valutazione riutilizza gli stessi indici e le immagini complete. Il seed e gli stati casuali salvati favoriscono la riproducibilità, ma non garantiscono risultati identici bit per bit su hardware o versioni software differenti.

Versioni delle principali librerie nell'ambiente Colab dell'esperimento: PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, NumPy 2.4.6, Pillow 13.0.0, Matplotlib 3.10.0, scikit-image 0.25.2, tqdm 4.67.3. Il file `requirements.txt` elenca le dipendenze senza vincolarle a queste versioni.

## Output

| File | Descrizione |
|---|---|
| `denoising_autoencoder.pth` | Pesi del modello migliore |
| `split_indices.pth` | Indici dei tre subset |
| `loss_history.pth` | Storico numerico delle loss |
| `training_validation_loss.png` | Curve di apprendimento |
| `test_metrics.csv` | Metriche per immagine |
| `comparison_examples.png` | Confronto qualitativo |
| `training_checkpoint.pth` | Stato di ripresa, conservato localmente |
| `denoised_migliore.png`, `denoised_medio.png`, `denoised_peggiore.png` | Ricostruzioni complete, conservate localmente |
