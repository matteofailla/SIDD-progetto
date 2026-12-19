"""Valutazione del CDAE sulle immagini complete del test set."""
import csv
import numpy as np
import matplotlib.pyplot as plt
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from config import DATASET_ROOT, OUTPUT_DIR
from data_classes.sidd_dataset import SIDDDataset
from model_classes.autoencoder import DenoisingAutoencoder
from reconstruction import reconstruct_image
from train import PATCH_SIZE, INFERENCE_STRIDE, BATCH_SIZE, DEVICE

MODEL_PATH = OUTPUT_DIR / 'denoising_autoencoder.pth'
SPLIT_PATH = OUTPUT_DIR / 'split_indices.pth'


def tensor_to_image(tensor):
    return tensor.detach().cpu().permute(1, 2, 0).numpy()


def compute_metrics(clean, noisy, denoised):
    """Confronta input e output con lo stesso target pulito, su tutti i pixel."""
    target = tensor_to_image(clean)
    metrics = {}
    for name, image in [('noisy', noisy), ('denoised', denoised)]:
        prediction = tensor_to_image(image)
        metrics[f'{name}_mse'] = (image - clean).square().mean().item()
        metrics[f'{name}_psnr'] = peak_signal_noise_ratio(target, prediction, data_range=1.0)
        metrics[f'{name}_ssim'] = structural_similarity(target, prediction, data_range=1.0, channel_axis=2)
    metrics['psnr_improvement'] = metrics['denoised_psnr'] - metrics['noisy_psnr']
    return metrics


@torch.no_grad()
def evaluate():
    # Recupera esattamente lo split salvato durante il training.
    split = torch.load(SPLIT_PATH, map_location='cpu', weights_only=True)
    base = SIDDDataset(DATASET_ROOT, full_image=True)
    groups = [split[k] for k in ('train', 'validation', 'test')]
    a, b, c = map(set, groups)
    if (any(len(g) != len(set(g)) for g in groups) or a & b or a & c or b & c
            or a | b | c != set(range(len(base))) or not c):
        raise ValueError('Split incompatibile con il dataset.')
    dataset = SIDDDataset(DATASET_ROOT, full_image=True, sample_indices=split['test'])
    model = DenoisingAutoencoder().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    print(f'Device: {DEVICE} | Immagini test: {len(dataset)}')
    rows = []
    for i in range(len(dataset)):
        noisy, clean = dataset[i]
        denoised = reconstruct_image(model, noisy, DEVICE, PATCH_SIZE, INFERENCE_STRIDE, BATCH_SIZE)
        metrics = compute_metrics(clean, noisy, denoised)
        rows.append({'index': split['test'][i], 'sample': dataset.samples[i][0].parent.name, **metrics})
        print(f"{i+1}/{len(dataset)}: PSNR {metrics['noisy_psnr']:.2f} -> {metrics['denoised_psnr']:.2f} dB")
        del noisy, clean, denoised

    # Media per immagine: ogni fotografia ha lo stesso peso.
    for metric in ('mse', 'psnr', 'ssim'):
        before = np.mean([r[f'noisy_{metric}'] for r in rows])
        after = np.mean([r[f'denoised_{metric}'] for r in rows])
        print(f'{metric.upper()}: {before:.6f} -> {after:.6f}')
    with (OUTPUT_DIR / 'test_metrics.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Seleziona gli esempi in base alla variazione del PSNR.
    gains = np.array([r['psnr_improvement'] for r in rows])
    # Gestisce anche PSNR infinito nel caso di ricostruzione perfetta.
    finite = np.flatnonzero(np.isfinite(gains))
    average = int(finite[np.argmin(abs(gains[finite] - gains[finite].mean()))]) if len(finite) else 0
    selected = [('Migliore', int(np.nanargmax(gains)) if not np.isnan(gains).all() else 0),
                ('Medio', average), ('Peggiore', int(np.nanargmin(gains)) if not np.isnan(gains).all() else 0)]
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    # Ricalcola solo gli esempi selezionati per non conservare tutto il test in RAM.
    for row, (label, i) in enumerate(selected):
        noisy, clean = dataset[i]
        denoised = reconstruct_image(model, noisy, DEVICE, PATCH_SIZE, INFERENCE_STRIDE, BATCH_SIZE)
        for col, (title, image) in enumerate([('Noisy', noisy), ('Denoised', denoised), ('Ground Truth', clean)]):
            axes[row, col].imshow(tensor_to_image(image))
            axes[row, col].set_title(f'{label} - {title}')
            axes[row, col].axis('off')
        # Salva anche il risultato completo, senza ridimensionamento.
        plt.imsave(OUTPUT_DIR / f'denoised_{label.lower()}.png', tensor_to_image(denoised).clip(0, 1))
        del noisy, clean, denoised
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'comparison_examples.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    evaluate()
