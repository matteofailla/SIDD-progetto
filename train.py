import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config import DATASET_ROOT, OUTPUT_DIR
from data_classes.sidd_dataset import SIDDDataset
from model_classes.autoencoder import DenoisingAutoencoder


# =========================
# CONFIGURAZIONE
# =========================

PATCH_SIZE = 128
BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 0.001

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

RANDOM_SEED = 42

OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_PATH = (
    OUTPUT_DIR /
    "denoising_autoencoder.pth"
)

SPLIT_PATH = (
    OUTPUT_DIR /
    "split_indices.pth"
)

LOSS_PLOT_PATH = (
    OUTPUT_DIR /
    "training_validation_loss.png"
)

LOSS_HISTORY_PATH = (
    OUTPUT_DIR /
    "loss_history.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# =========================
# FUNZIONE TRAIN
# =========================

def train():

    print("Device utilizzato:", DEVICE)

    # =====================================================
    # 1. CREAZIONE DEI DATASET
    # =====================================================

    # Dataset utilizzato per il training.
    #
    # random_crop=True:
    # ad ogni accesso viene scelta una patch casuale
    # dall'immagine originale.
    #
    # Questo permette al modello di vedere zone diverse
    # della stessa immagine durante le varie epoche.
    train_base_dataset = SIDDDataset(
        DATASET_ROOT,
        patch_size=PATCH_SIZE,
        random_crop=True
    )

    # Dataset utilizzato per validation e test.
    #
    # random_crop=False:
    # viene utilizzata sempre la patch centrale.
    #
    # In questo modo la valutazione è deterministica
    # e riproducibile.
    eval_base_dataset = SIDDDataset(
        DATASET_ROOT,
        patch_size=PATCH_SIZE,
        random_crop=False
    )

    total_size = len(
        train_base_dataset
    )

    # =====================================================
    # 2. SPLIT TRAIN / VALIDATION / TEST
    # =====================================================

    train_size = int(
        TRAIN_RATIO * total_size
    )

    val_size = int(
        VAL_RATIO * total_size
    )

    # Il resto viene assegnato
    # automaticamente al test set.
    test_size = (
        total_size
        - train_size
        - val_size
    )

    # Generatore con seed fisso.
    #
    # In questo modo lo split sarà
    # sempre uguale a ogni esecuzione.
    generator = (
        torch.Generator()
        .manual_seed(RANDOM_SEED)
    )

    indices = torch.randperm(
        total_size,
        generator=generator
    ).tolist()

    train_indices = (
        indices[:train_size]
    )

    val_indices = (
        indices[
            train_size:
            train_size + val_size
        ]
    )

    test_indices = (
        indices[
            train_size + val_size:
        ]
    )

    # =====================================================
    # 3. SALVATAGGIO DELLO SPLIT
    # =====================================================

    # Salviamo gli indici dei tre subset.
    #
    # evaluate.py utilizzerà esattamente
    # lo stesso test set.
    torch.save(
        {
            "train": train_indices,
            "validation": val_indices,
            "test": test_indices
        },
        SPLIT_PATH
    )

    # =====================================================
    # 4. CREAZIONE DEI SUBSET
    # =====================================================

    train_dataset = Subset(
        train_base_dataset,
        train_indices
    )

    val_dataset = Subset(
        eval_base_dataset,
        val_indices
    )

    print(
        "Campioni totali:",
        total_size
    )

    print(
        "Campioni training:",
        len(train_dataset)
    )

    print(
        "Campioni validation:",
        len(val_dataset)
    )

    print(
        "Campioni test:",
        test_size
    )

    # =====================================================
    # 5. DATALOADER
    # =====================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # =====================================================
    # 6. MODELLO
    # =====================================================

    model = (
        DenoisingAutoencoder()
        .to(DEVICE)
    )

    # =====================================================
    # 7. LOSS FUNCTIONS
    # =====================================================

    mse_loss = nn.MSELoss()
    l1_loss = nn.L1Loss()

    # La loss complessiva sarà:
    #
    # 0.5 * MSE
    # +
    # 0.5 * L1
    #
    # MSE penalizza maggiormente gli errori
    # pixel-wise più grandi.
    #
    # L1 è più robusta e può aiutare
    # a preservare meglio i dettagli.
    #
    # La combinazione cerca quindi
    # un compromesso tra le due.

    # =====================================================
    # 8. OTTIMIZZATORE
    # =====================================================

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Migliore validation loss trovata.
    best_val_loss = float("inf")

    # =====================================================
    # 9. LISTE PER SALVARE LA STORIA DEL TRAINING
    # =====================================================

    train_loss_history = []
    val_loss_history = []

    # =====================================================
    # 10. TRAINING
    # =====================================================

    for epoch in range(EPOCHS):

        # -------------------------
        # TRAINING MODE
        # -------------------------

        model.train()

        train_loss = 0.0

        progress_bar = tqdm(
            train_loader,
            desc=(
                f"Epoch "
                f"{epoch + 1}/{EPOCHS} "
                f"- Training"
            )
        )

        for noisy_imgs, clean_imgs in progress_bar:

            noisy_imgs = noisy_imgs.to(
                DEVICE
            )

            clean_imgs = clean_imgs.to(
                DEVICE
            )

            # Elimina i gradienti
            # calcolati nell'iterazione precedente.
            optimizer.zero_grad()

            # -------------------------
            # FORWARD PASS
            # -------------------------

            outputs = model(
                noisy_imgs
            )

            # -------------------------
            # CALCOLO LOSS
            # -------------------------

            loss = (
                0.5 *
                mse_loss(
                    outputs,
                    clean_imgs
                )
                +
                0.5 *
                l1_loss(
                    outputs,
                    clean_imgs
                )
            )

            # -------------------------
            # BACKPROPAGATION
            # -------------------------

            loss.backward()

            # -------------------------
            # AGGIORNAMENTO DEI PESI
            # -------------------------

            optimizer.step()

            # Sommiamo la loss del batch.
            train_loss += (
                loss.item()
            )

            # Aggiorniamo la barra di progresso.
            progress_bar.set_postfix(
                {
                    "loss":
                    f"{loss.item():.6f}"
                }
            )

        # Loss media di training
        avg_train_loss = (
            train_loss /
            len(train_loader)
        )

        # =================================================
        # 11. VALIDATION
        # =================================================

        # Passiamo il modello
        # in modalità valutazione.
        model.eval()

        val_loss = 0.0

        # Durante la validation
        # non dobbiamo calcolare gradienti.
        with torch.no_grad():

            for noisy_imgs, clean_imgs in val_loader:

                noisy_imgs = noisy_imgs.to(
                    DEVICE
                )

                clean_imgs = clean_imgs.to(
                    DEVICE
                )

                # Forward pass
                outputs = model(
                    noisy_imgs
                )

                # Stessa loss utilizzata
                # durante il training.
                loss = (
                    0.5 *
                    mse_loss(
                        outputs,
                        clean_imgs
                    )
                    +
                    0.5 *
                    l1_loss(
                        outputs,
                        clean_imgs
                    )
                )

                val_loss += (
                    loss.item()
                )

        # Loss media di validation
        avg_val_loss = (
            val_loss /
            len(val_loader)
        )

        # =================================================
        # 12. SALVATAGGIO DELLA STORIA
        # =================================================

        train_loss_history.append(
            avg_train_loss
        )

        val_loss_history.append(
            avg_val_loss
        )

        # =================================================
        # 13. STAMPA RISULTATI EPOCA
        # =================================================

        print(
            f"Epoch "
            f"[{epoch + 1}/{EPOCHS}] "
            f"Train Loss: "
            f"{avg_train_loss:.6f} "
            f"Val Loss: "
            f"{avg_val_loss:.6f}"
        )

        # =================================================
        # 14. SALVATAGGIO DEL MODELLO MIGLIORE
        # =================================================

        if avg_val_loss < best_val_loss:

            best_val_loss = (
                avg_val_loss
            )

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print(
                "Miglior modello salvato."
            )

    # =====================================================
    # 15. SALVATAGGIO DELLA STORIA DELLE LOSS
    # =====================================================

    torch.save(
        {
            "train_loss":
            train_loss_history,

            "validation_loss":
            val_loss_history
        },
        LOSS_HISTORY_PATH
    )

    # =====================================================
    # 16. GRAFICO TRAIN / VALIDATION LOSS
    # =====================================================

    epochs_range = range(
        1,
        EPOCHS + 1
    )

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        epochs_range,
        train_loss_history,
        label="Training Loss"
    )

    plt.plot(
        epochs_range,
        val_loss_history,
        label="Validation Loss"
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Loss"
    )

    plt.title(
        "Training e Validation Loss"
    )

    plt.legend()

    plt.grid(
        True
    )

    plt.tight_layout()

    plt.savefig(
        LOSS_PLOT_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    # =====================================================
    # 17. FINE TRAINING
    # =====================================================

    print(
        "\nTraining completato."
    )

    print(
        "Miglior Validation Loss:",
        f"{best_val_loss:.6f}"
    )

    print(
        "Modello salvato in:",
        MODEL_PATH
    )

    print(
        "Split salvato in:",
        SPLIT_PATH
    )

    print(
        "Storia delle loss salvata in:",
        LOSS_HISTORY_PATH
    )

    print(
        "Grafico loss salvato in:",
        LOSS_PLOT_PATH
    )


if __name__ == "__main__":
    train()