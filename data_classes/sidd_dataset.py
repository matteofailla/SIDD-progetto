from pathlib import Path
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class SIDDDataset(Dataset):
    """Coppie SIDD: patch casuali per training, immagini intere per test/validation.

    sample_indices contiene gli indici delle coppie ORIGINALI, prima di
    moltiplicare il numero di accessi per patches_per_image.
    """

    def __init__(self, root_dir, patch_size=128, random_crop=True,
                 patches_per_image=1, full_image=False, sample_indices=None):
        self.root_dir = Path(root_dir)
        self.patch_size = patch_size
        self.random_crop = random_crop
        self.full_image = full_image
        self.patches_per_image = patches_per_image

        if patch_size < 1 or patches_per_image < 1:
            raise ValueError('patch_size e patches_per_image devono essere positivi.')
        if full_image and patches_per_image != 1:
            raise ValueError('Per immagini intere usare patches_per_image=1.')
        if not full_image and not random_crop and patches_per_image != 1:
            raise ValueError('Le patch multiple richiedono random_crop=True.')
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f'Cartella dataset non trovata: {self.root_dir}')

        # Ordinamento stabile: gli indici identificano sempre le stesse coppie.
        all_samples = []
        for folder in sorted(self.root_dir.iterdir()):
            if folder.is_dir():
                noisy = folder / 'NOISY_SRGB_010.PNG'
                clean = folder / 'GT_SRGB_010.PNG'
                if noisy.is_file() and clean.is_file():
                    all_samples.append((noisy, clean))
        if not all_samples:
            raise RuntimeError('Nessuna coppia NOISY/GT trovata.')

        # Selezione delle immagini PRIMA di creare accessi multipli alle patch.
        if sample_indices is None:
            sample_indices = list(range(len(all_samples)))
        self.sample_indices = list(sample_indices)
        if len(set(self.sample_indices)) != len(self.sample_indices):
            raise ValueError('Indici duplicati nel subset.')
        if any(i < 0 or i >= len(all_samples) for i in self.sample_indices):
            raise IndexError('Indice campione non valido.')
        self.samples = [all_samples[i] for i in self.sample_indices]
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        # In training ogni coppia viene visitata più volte per epoca.
        return len(self.samples) * self.patches_per_image

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError('Indice dataset non valido.')
        # Esempio: con 4 patch, gli indici 0,1,2,3 usano la prima coppia.
        sample_index = index // self.patches_per_image
        noisy_path, clean_path = self.samples[sample_index]
        with Image.open(noisy_path) as img:
            noisy_img = img.convert('RGB')
        with Image.open(clean_path) as img:
            clean_img = img.convert('RGB')

        if noisy_img.size != clean_img.size:
            raise ValueError(f'Dimensioni NOISY/GT diverse: {noisy_path.parent}')

        # Validation/test: nessun crop e nessun ridimensionamento.
        if self.full_image:
            return self.to_tensor(noisy_img), self.to_tensor(clean_img)

        width, height = noisy_img.size
        if width < self.patch_size or height < self.patch_size:
            raise ValueError(f'Immagine troppo piccola: {noisy_path.parent}')

        if self.random_crop:
            left = random.randint(0, width - self.patch_size)
            top = random.randint(0, height - self.patch_size)
        else:
            # Modalità centrale mantenuta per compatibilità con il vecchio codice.
            left = (width - self.patch_size) // 2
            top = (height - self.patch_size) // 2

        # Stesse coordinate per input rumoroso e target pulito.
        box = (left, top, left + self.patch_size, top + self.patch_size)
        noisy_patch = noisy_img.crop(box)
        clean_patch = clean_img.crop(box)
        return self.to_tensor(noisy_patch), self.to_tensor(clean_patch)
