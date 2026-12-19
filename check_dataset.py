"""Controllo preliminare del dataset, senza addestrare il modello."""
import matplotlib.pyplot as plt
import torch
from config import DATASET_ROOT
from data_classes.sidd_dataset import SIDDDataset


def check_dataset():
    # Una coppia originale per indice, senza crop o resize.
    full = SIDDDataset(DATASET_ROOT, full_image=True)
    # Otto accessi casuali alla prima coppia, come nel training.
    patches = SIDDDataset(DATASET_ROOT, patch_size=128, random_crop=True,
                          patches_per_image=8, sample_indices=[0])
    print('Percorso:', DATASET_ROOT)
    print('Numero coppie originali:', len(full))
    print('Prima cartella:', full.samples[0][0].parent.name)
    print('Patch disponibili per la prima coppia:', len(patches))
    noisy, clean = full[0]
    noisy_patch, clean_patch = patches[0]

    for name, a, b in [('Immagine completa', noisy, clean),
                       ('Patch', noisy_patch, clean_patch)]:
        print(f'{name}: noisy={tuple(a.shape)}, GT={tuple(b.shape)}')
        for tensor in (a, b):
            if tensor.ndim != 3 or tensor.shape[0] != 3:
                raise ValueError('Atteso tensore RGB [3,H,W].')
            if not torch.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() > 1:
                raise ValueError('Valori non validi: atteso intervallo [0,1].')
        if a.shape != b.shape:
            raise ValueError('Dimensioni noisy e GT differenti.')
    if noisy_patch.shape != (3, 128, 128):
        raise ValueError('Dimensioni patch non valide.')

    # CHW -> HWC per Matplotlib. Il grafico non modifica i tensori.
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, tensor, title in zip(axes.flat,
            (noisy, clean, noisy_patch, clean_patch),
            ('Noisy completa', 'Ground Truth completa', 'Noisy patch', 'Ground Truth patch')):
        ax.imshow(tensor.permute(1, 2, 0).numpy())
        ax.set_title(title)
        ax.axis('off')
    plt.tight_layout()
    plt.show()
    print('Controlli sul primo campione superati.')


if __name__ == '__main__':
    check_dataset()
