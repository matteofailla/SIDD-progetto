# SIDD Image Denoising Project

Progetto di Machine Learning e Deep Learning per la riduzione del rumore presente in immagini reali.

Il progetto utilizza il dataset **SIDD (Smartphone Image Denoising Dataset)** e implementa una rete neurale convoluzionale residuale per trasformare immagini rumorose (*noisy*) in immagini denoised, utilizzando le corrispondenti immagini *ground truth* come riferimento.

## Obiettivo del progetto

L'obiettivo è sviluppare e valutare un modello di **image denoising** capace di ridurre il rumore presente nelle immagini mantenendo il più possibile i dettagli e la struttura dell'immagine originale.

Il problema viene affrontato in modo supervisionato: per ogni immagine rumorosa viene utilizzata la corrispondente immagine pulita (*ground truth*) come target.

Il modello utilizzato è una **Residual Convolutional Neural Network (CNN)**. Invece di ricostruire completamente l'immagine attraverso una rappresentazione compressa, la rete apprende una correzione da applicare direttamente all'immagine rumorosa:

```text
output = noisy_image + learned_correction
```

Questo approccio permette di preservare maggiormente le informazioni spaziali dell'immagine.

## Dataset

Il progetto utilizza **SIDD Small sRGB**, contenente coppie di immagini:

- `NOISY_SRGB_010.PNG`: immagine con rumore;
- `GT_SRGB_010.PNG`: corrispondente immagine Ground Truth.

Nel progetto vengono utilizzati **160 campioni**.

Le immagini vengono elaborate attraverso patch RGB di dimensione:

```text
3 x 128 x 128
```

Durante il training vengono estratte patch casuali nella stessa posizione dall'immagine noisy e dalla relativa ground truth.

Per validation e test viene invece utilizzata una patch centrale, rendendo la valutazione deterministica.

Il dataset viene suddiviso in:

- Training set: 128 campioni (80%)
- Validation set: 16 campioni (10%)
- Test set: 16 campioni (10%)

Lo split viene generato utilizzando un seed fisso pari a `42` e gli indici vengono salvati in `outputs/split_indices.pth`.

### Posizionamento del dataset

Il dataset non è incluso nel repository e deve essere scaricato separatamente.

Il dataset può essere scaricato dalla pagina di download del progetto SIDD:

[SIDD Dataset - Download Page](http://130.63.97.225/share/download_benchmark.html)

Per questo progetto viene utilizzata la versione **SIDD Small sRGB Only**.

Una volta scaricato, il dataset deve essere posizionato all'interno della cartella del progetto utilizzando la seguente struttura:

```text
SIDD-progetto/
└── dataset/
    └── SIDD_Small_sRGB_Only/
        └── Data/
```

All'interno della cartella `Data` devono essere presenti le cartelle dei singoli campioni SIDD.

Il percorso del dataset viene gestito automaticamente dal file `config.py`.

Di default viene utilizzato:

```text
dataset/SIDD_Small_sRGB_Only/Data
```

È inoltre possibile utilizzare il dataset da una posizione differente impostando la variabile d'ambiente:

```text
SIDD_DATASET_PATH
```

La cartella `dataset/` è esclusa dal versionamento tramite `.gitignore`, quindi le immagini del dataset non vengono caricate nel repository.

## Struttura del progetto

```text
SIDD-progetto/
│
├── data_classes/
│   ├── __init__.py
│   └── sidd_dataset.py
│
├── dataset/
│   └── SIDD_Small_sRGB_Only/
│       └── Data/
│
├── model_classes/
│   ├── __init__.py
│   └── autoencoder.py
│
├── outputs/
│   ├── comparison_examples.png
│   ├── denoising_autoencoder.pth
│   ├── loss_history.pth
│   ├── split_indices.pth
│   └── training_validation_loss.png
│
├── .gitignore
├── check_dataset.py
├── config.py
├── evaluate.py
├── README.md
├── requirements.txt
└── train.py
```

La cartella `dataset/` e l'ambiente virtuale `venv/` sono presenti localmente ma vengono esclusi dal repository attraverso `.gitignore`.

## Configurazione

Il file `config.py` centralizza i principali percorsi utilizzati dal progetto.

La directory principale viene individuata automaticamente a partire dalla posizione di `config.py`.

Il percorso predefinito del dataset è:

```text
dataset/SIDD_Small_sRGB_Only/Data
```

mentre tutti i risultati prodotti dagli script vengono salvati nella cartella:

```text
outputs/
```

Questa configurazione evita l'utilizzo di percorsi assoluti specifici del computer e rende il codice più facilmente portabile.

## Modello

Il modello è una rete convoluzionale residuale composta da una sequenza di layer `Conv2d` e funzioni di attivazione `ReLU`.

La rete mantiene la stessa risoluzione spaziale durante tutta l'elaborazione e produce una correzione RGB con le stesse dimensioni dell'immagine di input.

L'output finale viene calcolato come:

```python
correction = self.features(x)
output = x + correction
output = torch.clamp(output, min=0.0, max=1.0)
```

Il modello apprende quindi una correzione dell'immagine rumorosa invece di ricostruire l'intera immagine da una rappresentazione compressa.

Il `clamp` garantisce che i valori dei pixel rimangano nell'intervallo `[0, 1]`.

## Training

Il modello viene addestrato utilizzando:

- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 8
- Epochs: 5
- Random seed: 42

La funzione di loss combina **Mean Squared Error (MSE)** e **L1 Loss**:

```text
Loss = 0.5 * MSE + 0.5 * L1
```

La MSE penalizza maggiormente gli errori pixel-wise più elevati, mentre la L1 Loss fornisce una misura più robusta dell'errore assoluto.

Il modello con la validation loss più bassa viene salvato automaticamente in:

```text
outputs/denoising_autoencoder.pth
```

Lo storico delle loss viene salvato in:

```text
outputs/loss_history.pth
```

Le curve di training e validation vengono salvate in:

```text
outputs/training_validation_loss.png
```

## Metriche di valutazione

Le prestazioni vengono valutate sul test set utilizzando tre metriche:

- **MSE (Mean Squared Error)**: misura l'errore quadratico medio tra l'immagine e la Ground Truth. Valori più bassi indicano risultati migliori.
- **PSNR (Peak Signal-to-Noise Ratio)**: misura la qualità della ricostruzione rispetto alla Ground Truth. Valori più alti indicano risultati migliori.
- **SSIM (Structural Similarity Index)**: misura la similarità strutturale tra le immagini. Valori più vicini a 1 indicano maggiore similarità.

Le metriche vengono calcolate sia sulle immagini rumorose originali sia sulle immagini prodotte dal modello.

Questo permette di confrontare direttamente la qualità dell'immagine **prima e dopo il denoising**.

## Risultati

Risultati medi ottenuti sui **16 campioni del test set**:

| Metrica | Immagine Noisy | Immagine Denoised |
|---------|---------------:|------------------:|
| MSE | 0.002059 | 0.001196 |
| PSNR | 29.37 dB | 31.27 dB |
| SSIM | 0.6646 | 0.7441 |

Il modello produce quindi:

- riduzione dell'MSE di circa il **42%**;
- incremento del PSNR di circa **1.91 dB**;
- incremento dell'SSIM di circa **0.0794**.

I risultati mostrano quindi un miglioramento medio delle immagini rispetto all'input rumoroso.

Il comportamento non è tuttavia uniforme su tutti i campioni. Per analizzare anche questa variabilità, `evaluate.py` seleziona automaticamente tre esempi sulla base della variazione del PSNR:

- **miglior caso**: campione con il maggiore incremento di PSNR;
- **caso medio**: campione con incremento di PSNR più vicino al miglioramento medio;
- **caso peggiore**: campione con il minore incremento di PSNR.

Nei risultati ottenuti:

| Caso | PSNR Noisy | PSNR Denoised | Variazione |
|------|-----------:|---------------:|-----------:|
| Migliore | 27.65 dB | 31.30 dB | +3.64 dB |
| Medio | 32.60 dB | 34.49 dB | +1.89 dB |
| Peggiore | 35.55 dB | 33.25 dB | -2.29 dB |

Nel caso peggiore il PSNR diminuisce, mostrando che il modello non migliora necessariamente ogni singolo campione, nonostante il miglioramento complessivo ottenuto sul test set.

La visualizzazione dei tre casi viene salvata in:

```text
outputs/comparison_examples.png
```

## Installazione

È consigliato utilizzare un ambiente virtuale Python.

### 1. Creazione dell'ambiente virtuale

```bash
python -m venv venv
```

### 2. Attivazione su Windows

```bash
venv\Scripts\activate
```

### 3. Installazione delle dipendenze

```bash
pip install -r requirements.txt
```

Le principali librerie utilizzate sono:

- PyTorch
- torchvision
- NumPy
- Pillow
- Matplotlib
- scikit-image
- tqdm

Le versioni utilizzate per il progetto sono specificate nel file `requirements.txt`.

## Esecuzione

Prima di eseguire gli script, assicurarsi che il dataset sia disponibile nel percorso:

```text
dataset/SIDD_Small_sRGB_Only/Data
```

oppure che sia stata configurata la variabile d'ambiente `SIDD_DATASET_PATH`.

### 1. Controllo del dataset

Eseguire:

```bash
python check_dataset.py
```

Lo script verifica:

- il corretto caricamento del dataset;
- il numero di campioni disponibili;
- le dimensioni delle patch;
- la corrispondenza visiva tra una patch noisy e la relativa Ground Truth.

Con il dataset utilizzato nel progetto l'output atteso comprende:

```text
Numero totale campioni: 160
Shape immagine rumorosa: torch.Size([3, 128, 128])
Shape immagine pulita: torch.Size([3, 128, 128])
```

### 2. Training

Eseguire:

```bash
python train.py
```

Durante il training vengono salvati:

- il modello con la migliore validation loss;
- gli indici dello split train/validation/test;
- lo storico delle loss;
- il grafico delle loss di training e validation.

### 3. Valutazione

Eseguire:

```bash
python evaluate.py
```

Lo script carica il modello addestrato e utilizza gli stessi indici del test set salvati durante il training.

Vengono quindi calcolate MSE, PSNR e SSIM prima e dopo il denoising e viene generata una visualizzazione contenente il miglior caso, il caso medio e il caso peggiore.

## Riproducibilità

Per rendere lo split dei dati riproducibile viene utilizzato un random seed fisso:

```text
seed = 42
```

Gli indici utilizzati per training, validation e test vengono salvati in:

```text
outputs/split_indices.pth
```

`evaluate.py` carica questi indici invece di generare un nuovo split, garantendo che la valutazione venga effettuata sullo stesso test set utilizzato nell'esperimento.

Le patch utilizzate per validation e test sono inoltre centrali e non casuali, in modo da rendere deterministica la selezione delle regioni valutate.

## Output principali

I principali file prodotti dal progetto sono:

```text
outputs/denoising_autoencoder.pth
outputs/split_indices.pth
outputs/loss_history.pth
outputs/training_validation_loss.png
outputs/comparison_examples.png
```

In particolare:

- `denoising_autoencoder.pth`: pesi del miglior modello;
- `split_indices.pth`: indici dello split train/validation/test;
- `loss_history.pth`: storico numerico delle loss;
- `training_validation_loss.png`: andamento delle loss durante il training;
- `comparison_examples.png`: confronto visivo tra immagini noisy, denoised e Ground Truth.