import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

from config import DATASET_ROOT, OUTPUT_DIR
from data_classes.sidd_dataset import SIDDDataset
from model_classes.autoencoder import DenoisingAutoencoder


# =========================
# CONFIGURAZIONE
# =========================

PATCH_SIZE = 128

MODEL_PATH = (
    OUTPUT_DIR /
    "denoising_autoencoder.pth"
)

SPLIT_PATH = (
    OUTPUT_DIR /
    "split_indices.pth"
)

OUTPUT_IMAGE_PATH = (
    OUTPUT_DIR /
    "comparison_examples.png"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# =========================
# FUNZIONE DI CONVERSIONE
# =========================

def tensor_to_image(tensor):
    """
    Converte un tensore PyTorch
    con forma [C, H, W]
    in un array NumPy
    con forma [H, W, C].
    """

    tensor = tensor.detach().cpu()

    image = (
        tensor
        .permute(1, 2, 0)
        .numpy()
    )

    return image


# =========================
# FUNZIONE PER CALCOLARE
# LE METRICHE DI UN CAMPIONE
# =========================

def compute_metrics(
    clean_np,
    noisy_np,
    denoised_np,
    noisy_mse,
    denoised_mse
):

    noisy_psnr = peak_signal_noise_ratio(
        clean_np,
        noisy_np,
        data_range=1.0
    )

    denoised_psnr = peak_signal_noise_ratio(
        clean_np,
        denoised_np,
        data_range=1.0
    )

    noisy_ssim = structural_similarity(
        clean_np,
        noisy_np,
        channel_axis=2,
        data_range=1.0
    )

    denoised_ssim = structural_similarity(
        clean_np,
        denoised_np,
        channel_axis=2,
        data_range=1.0
    )

    return {
        "noisy_mse": noisy_mse,
        "denoised_mse": denoised_mse,
        "noisy_psnr": noisy_psnr,
        "denoised_psnr": denoised_psnr,
        "noisy_ssim": noisy_ssim,
        "denoised_ssim": denoised_ssim,
        "psnr_improvement": (
            denoised_psnr -
            noisy_psnr
        ),
        "ssim_improvement": (
            denoised_ssim -
            noisy_ssim
        )
    }


# =========================
# FUNZIONE EVALUATE
# =========================

def evaluate():

    print(
        "Device utilizzato:",
        DEVICE
    )

    # =====================================================
    # 1. DATASET DI VALUTAZIONE
    # =====================================================

    dataset = SIDDDataset(
        DATASET_ROOT,
        patch_size=PATCH_SIZE,
        random_crop=False
    )

    # =====================================================
    # 2. CONTROLLO FILE
    # =====================================================

    if not SPLIT_PATH.exists():

        raise FileNotFoundError(
            "File split_indices.pth "
            "non trovato. "
            "Esegui prima train.py."
        )

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Modello non trovato. "
            "Esegui prima train.py."
        )

    # =====================================================
    # 3. CARICAMENTO DELLO SPLIT
    # =====================================================

    split_indices = torch.load(
        SPLIT_PATH,
        map_location="cpu"
    )

    test_indices = (
        split_indices["test"]
    )

    print(
        "Campioni test:",
        len(test_indices)
    )

    # =====================================================
    # 4. CARICAMENTO DEL MODELLO
    # =====================================================

    model = (
        DenoisingAutoencoder()
        .to(DEVICE)
    )

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )
    )

    model.eval()

    criterion = nn.MSELoss()

    # =====================================================
    # 5. LISTE PER LE METRICHE
    # =====================================================

    noisy_mse_values = []
    noisy_psnr_values = []
    noisy_ssim_values = []

    denoised_mse_values = []
    denoised_psnr_values = []
    denoised_ssim_values = []

    # In questa lista salviamo
    # i risultati di ogni singolo campione.
    sample_results = []

    # =====================================================
    # 6. VALUTAZIONE SU TUTTO IL TEST SET
    # =====================================================

    with torch.no_grad():

        for index in test_indices:

            # -------------------------
            # CARICAMENTO CAMPIONE
            # -------------------------

            noisy_img, clean_img = dataset[
                index
            ]

            noisy_input = (
                noisy_img
                .unsqueeze(0)
                .to(DEVICE)
            )

            clean_input = (
                clean_img
                .unsqueeze(0)
                .to(DEVICE)
            )

            # -------------------------
            # DENOISING
            # -------------------------

            denoised_input = model(
                noisy_input
            )

            # -------------------------
            # MSE
            # -------------------------

            noisy_mse = criterion(
                noisy_input,
                clean_input
            ).item()

            denoised_mse = criterion(
                denoised_input,
                clean_input
            ).item()

            # -------------------------
            # RIMOZIONE DIMENSIONE BATCH
            # -------------------------

            denoised_img = (
                denoised_input
                .squeeze(0)
            )

            # -------------------------
            # CONVERSIONE NUMPY
            # -------------------------

            noisy_np = tensor_to_image(
                noisy_img
            )

            denoised_np = tensor_to_image(
                denoised_img
            )

            clean_np = tensor_to_image(
                clean_img
            )

            # -------------------------
            # METRICHE
            # -------------------------

            metrics = compute_metrics(
                clean_np,
                noisy_np,
                denoised_np,
                noisy_mse,
                denoised_mse
            )

            # -------------------------
            # SALVATAGGIO METRICHE GLOBALI
            # -------------------------

            noisy_mse_values.append(
                metrics["noisy_mse"]
            )

            noisy_psnr_values.append(
                metrics["noisy_psnr"]
            )

            noisy_ssim_values.append(
                metrics["noisy_ssim"]
            )

            denoised_mse_values.append(
                metrics["denoised_mse"]
            )

            denoised_psnr_values.append(
                metrics["denoised_psnr"]
            )

            denoised_ssim_values.append(
                metrics["denoised_ssim"]
            )

            # -------------------------
            # SALVATAGGIO RISULTATO CAMPIONE
            # -------------------------

            sample_results.append(
                {
                    "dataset_index": index,
                    "noisy": noisy_np,
                    "denoised": denoised_np,
                    "clean": clean_np,
                    **metrics
                }
            )

    # =====================================================
    # 7. MEDIA DELLE METRICHE
    # =====================================================

    avg_noisy_mse = np.mean(
        noisy_mse_values
    )

    avg_noisy_psnr = np.mean(
        noisy_psnr_values
    )

    avg_noisy_ssim = np.mean(
        noisy_ssim_values
    )

    avg_denoised_mse = np.mean(
        denoised_mse_values
    )

    avg_denoised_psnr = np.mean(
        denoised_psnr_values
    )

    avg_denoised_ssim = np.mean(
        denoised_ssim_values
    )

    # =====================================================
    # 8. MIGLIORAMENTI MEDI
    # =====================================================

    mse_improvement = (
        avg_noisy_mse -
        avg_denoised_mse
    )

    psnr_improvement = (
        avg_denoised_psnr -
        avg_noisy_psnr
    )

    ssim_improvement = (
        avg_denoised_ssim -
        avg_noisy_ssim
    )

    # =====================================================
    # 9. STAMPA RISULTATI GLOBALI
    # =====================================================

    print(
        "\n=============================="
    )

    print(
        "RISULTATI TEST SET"
    )

    print(
        "=============================="
    )

    print(
        "\nPRIMA DEL DENOISING"
    )

    print(
        f"MSE medio:  "
        f"{avg_noisy_mse:.6f}"
    )

    print(
        f"PSNR medio: "
        f"{avg_noisy_psnr:.2f} dB"
    )

    print(
        f"SSIM medio: "
        f"{avg_noisy_ssim:.4f}"
    )

    print(
        "\nDOPO IL DENOISING"
    )

    print(
        f"MSE medio:  "
        f"{avg_denoised_mse:.6f}"
    )

    print(
        f"PSNR medio: "
        f"{avg_denoised_psnr:.2f} dB"
    )

    print(
        f"SSIM medio: "
        f"{avg_denoised_ssim:.4f}"
    )

    print(
        "\nMIGLIORAMENTO"
    )

    print(
        f"Riduzione MSE: "
        f"{mse_improvement:.6f}"
    )

    print(
        f"Aumento PSNR: "
        f"{psnr_improvement:.2f} dB"
    )

    print(
        f"Aumento SSIM: "
        f"{ssim_improvement:.4f}"
    )

    # =====================================================
    # 10. SELEZIONE DEI TRE CASI
    # =====================================================

    # Miglior caso:
    # massimo incremento di PSNR.
    best_sample = max(
        sample_results,
        key=lambda x:
        x["psnr_improvement"]
    )

    # Peggior caso:
    # minimo incremento di PSNR.
    worst_sample = min(
        sample_results,
        key=lambda x:
        x["psnr_improvement"]
    )

    # Caso medio:
    # campione il cui miglioramento
    # è più vicino al miglioramento medio.
    average_sample = min(
        sample_results,
        key=lambda x:
        abs(
            x["psnr_improvement"]
            -
            psnr_improvement
        )
    )

    # =====================================================
    # 11. STAMPA DEI TRE CASI
    # =====================================================

    selected_samples = [
        (
            "Miglior caso",
            best_sample
        ),
        (
            "Caso medio",
            average_sample
        ),
        (
            "Caso peggiore",
            worst_sample
        )
    ]

    print(
        "\n=============================="
    )

    print(
        "ESEMPI SELEZIONATI"
    )

    print(
        "=============================="
    )

    for name, sample in selected_samples:

        print(
            f"\n{name}"
        )

        print(
            "Indice dataset:",
            sample["dataset_index"]
        )

        print(
            f"PSNR: "
            f"{sample['noisy_psnr']:.2f} "
            f"-> "
            f"{sample['denoised_psnr']:.2f} dB"
        )

        print(
            f"Miglioramento PSNR: "
            f"{sample['psnr_improvement']:+.2f} dB"
        )

        print(
            f"SSIM: "
            f"{sample['noisy_ssim']:.4f} "
            f"-> "
            f"{sample['denoised_ssim']:.4f}"
        )

        print(
            f"Miglioramento SSIM: "
            f"{sample['ssim_improvement']:+.4f}"
        )

    # =====================================================
    # 12. VISUALIZZAZIONE
    # =====================================================

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(14, 13)
    )

    plt.subplots_adjust(
        top=0.88,
        hspace=0.65,
        wspace=0.25
    )

    for row, (
        case_name,
        sample
    ) in enumerate(
        selected_samples
    ):

        # -------------------------
        # NOISY
        # -------------------------

        axes[row, 0].imshow(
            sample["noisy"]
        )

        axes[row, 0].set_title(
            f"{case_name} - Noisy\n"
            f"PSNR: "
            f"{sample['noisy_psnr']:.2f} dB\n"
            f"SSIM: "
            f"{sample['noisy_ssim']:.4f}"
        )

        # -------------------------
        # DENOISED
        # -------------------------

        axes[row, 1].imshow(
            sample["denoised"]
        )

        axes[row, 1].set_title(
            f"Denoised\n"
            f"PSNR: "
            f"{sample['denoised_psnr']:.2f} dB\n"
            f"SSIM: "
            f"{sample['denoised_ssim']:.4f}"
        )

        # -------------------------
        # CLEAN
        # -------------------------

        axes[row, 2].imshow(
            sample["clean"]
        )

        axes[row, 2].set_title(
            "Clean / Ground Truth"
        )

        # Rimuoviamo gli assi
        for column in range(3):

            axes[row, column].axis(
                "off"
            )

    # =====================================================
    # 13. TITOLO GENERALE
    # =====================================================

    plt.suptitle(
        (
            "Denoising sul test set\n"
            f"PSNR medio: "
            f"{avg_noisy_psnr:.2f} → "
            f"{avg_denoised_psnr:.2f} dB   |   "
            f"SSIM medio: "
            f"{avg_noisy_ssim:.4f} → "
            f"{avg_denoised_ssim:.4f}"
        ),
        fontsize=16,
        y=0.97
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.92],
        h_pad=3.0,
        w_pad=2.0
    )

    # =====================================================
    # 14. SALVATAGGIO IMMAGINE
    # =====================================================

    plt.savefig(
        OUTPUT_IMAGE_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print(
        "\nImmagine confronto salvata in:",
        OUTPUT_IMAGE_PATH
    )


if __name__ == "__main__":
    evaluate()