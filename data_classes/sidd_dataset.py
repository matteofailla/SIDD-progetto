
from pathlib import Path
import random

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm


class SIDDDataset(Dataset):
    """Coppie SIDD: patch casuali per training, immagini intere
    per validation/test.

    Le patch di training possono essere precaricate in RAM
    all'inizio di ogni epoca.
    """

    def __init__(self, root_dir, patch_size=128, random_crop=True,
                 patches_per_image=1, full_image=False, sample_indices=None):

        self.root_dir = Path(root_dir)
        self.patch_size = patch_size
        self.random_crop = random_crop
        self.full_image = full_image
        self.patches_per_image = patches_per_image

        self.cached_noisy = None
        self.cached_clean = None

        if patch_size < 1 or patches_per_image < 1:
            raise ValueError(
                'patch_size e patches_per_image devono essere positivi.'
            )

        if full_image and patches_per_image != 1:
            raise ValueError(
                'Per immagini intere usare patches_per_image=1.'
            )

        if not full_image and not random_crop and patches_per_image != 1:
            raise ValueError(
                'Le patch multiple richiedono random_crop=True.'
            )

        if not self.root_dir.is_dir():
            raise FileNotFoundError(
                f'Cartella dataset non trovata: {self.root_dir}'
            )

        # Ordinamento stabile delle coppie originali.
        all_samples = []

        for folder in sorted(self.root_dir.iterdir()):
            if folder.is_dir():
                noisy = folder / 'NOISY_SRGB_010.PNG'
                clean = folder / 'GT_SRGB_010.PNG'

                if noisy.is_file() and clean.is_file():
                    all_samples.append((noisy, clean))

        if not all_samples:
            raise RuntimeError('Nessuna coppia NOISY/GT trovata.')

        # Selezione delle immagini prima della generazione delle patch.
        if sample_indices is None:
            sample_indices = list(range(len(all_samples)))

        self.sample_indices = list(sample_indices)

        if len(set(self.sample_indices)) != len(self.sample_indices):
            raise ValueError('Indici duplicati nel subset.')

        if any(i < 0 or i >= len(all_samples)
               for i in self.sample_indices):
            raise IndexError('Indice campione non valido.')

        self.samples = [
            all_samples[i] for i in self.sample_indices
        ]

        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.samples) * self.patches_per_image

    def _load_pair(self, sample_index):
        """Carica una coppia originale noisy/clean."""

        noisy_path, clean_path = self.samples[sample_index]

        with Image.open(noisy_path) as img:
            noisy_img = img.convert('RGB')

        with Image.open(clean_path) as img:
            clean_img = img.convert('RGB')

        if noisy_img.size != clean_img.size:
            raise ValueError(
                f'Dimensioni NOISY/GT diverse: {noisy_path.parent}'
            )

        return noisy_img, clean_img

    def _extract_patch(self, noisy_img, clean_img):
        """Estrae due patch utilizzando le stesse coordinate."""

        width, height = noisy_img.size

        if width < self.patch_size or height < self.patch_size:
            raise ValueError('Immagine troppo piccola.')

        if self.random_crop:
            left = random.randint(0, width - self.patch_size)
            top = random.randint(0, height - self.patch_size)
        else:
            left = (width - self.patch_size) // 2
            top = (height - self.patch_size) // 2

        box = (
            left,
            top,
            left + self.patch_size,
            top + self.patch_size
        )

        noisy_patch = noisy_img.crop(box)
        clean_patch = clean_img.crop(box)

        return (
            self.to_tensor(noisy_patch),
            self.to_tensor(clean_patch)
        )

    def prepare_epoch(self):
        """Genera e precarica in RAM tutte le patch di un'epoca.

        Ogni coppia originale viene caricata una sola volta.
        Le patch vengono rigenerate a ogni chiamata.
        """

        if self.full_image:
            raise RuntimeError(
                'prepare_epoch() è riservato al dataset di training.'
            )

        if not self.random_crop:
            raise RuntimeError(
                'prepare_epoch() richiede random_crop=True.'
            )

        # Elimina le patch dell'epoca precedente.
        self.clear_cache()

        total_patches = len(self)

        shape = (
            total_patches,
            3,
            self.patch_size,
            self.patch_size
        )

        # Preallocazione dei tensori in RAM.
        noisy_cache = torch.empty(shape, dtype=torch.float32)
        clean_cache = torch.empty(shape, dtype=torch.float32)

        patch_index = 0

        for sample_index in tqdm(
            range(len(self.samples)),
            desc='Preparazione patch'
        ):

            # Una sola decodifica per ciascuna immagine.
            noisy_img, clean_img = self._load_pair(sample_index)

            for _ in range(self.patches_per_image):

                noisy_patch, clean_patch = self._extract_patch(
                    noisy_img,
                    clean_img
                )

                noisy_cache[patch_index].copy_(noisy_patch)
                clean_cache[patch_index].copy_(clean_patch)

                patch_index += 1

            del noisy_img, clean_img

        self.cached_noisy = noisy_cache
        self.cached_clean = clean_cache

        print(f'Patch precaricate in RAM: {total_patches}')

    def clear_cache(self):
        """Libera le patch precaricate."""

        self.cached_noisy = None
        self.cached_clean = None

    def __getitem__(self, index):

        if not 0 <= index < len(self):
            raise IndexError('Indice dataset non valido.')

        # Training ottimizzato: accesso diretto alle patch in RAM.
        if self.cached_noisy is not None:
            return (
                self.cached_noisy[index],
                self.cached_clean[index]
            )

        # Modalità originale, mantenuta per compatibilità.
        sample_index = index // self.patches_per_image

        noisy_img, clean_img = self._load_pair(sample_index)

        # Validation/test: immagini a risoluzione originale.
        if self.full_image:
            return (
                self.to_tensor(noisy_img),
                self.to_tensor(clean_img)
            )

        return self._extract_patch(noisy_img, clean_img)
