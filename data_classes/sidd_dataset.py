from pathlib import Path
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class SIDDDataset(Dataset):
    """
    Dataset PyTorch per SIDD Small sRGB.

    Ogni cartella del dataset contiene una coppia di immagini:
    - NOISY_SRGB_010.PNG -> immagine rumorosa, input del modello
    - GT_SRGB_010.PNG    -> immagine pulita, target desiderato

    Invece di ridimensionare l'intera immagine,
    viene estratta una patch quadrata dalla stessa posizione
    sia nell'immagine NOISY sia nell'immagine CLEAN.
    """

    def __init__(self, root_dir, patch_size=128, random_crop=True):
        """
        root_dir:
            percorso della cartella Data del dataset SIDD.

        patch_size:
            dimensione della patch quadrata estratta
            dall'immagine originale.

        random_crop:
            True  -> posizione casuale della patch.
            False -> patch centrale, utile per validation/test.
        """

        self.root_dir = Path(root_dir)
        self.patch_size = patch_size
        self.random_crop = random_crop
        self.samples = []

        if not self.root_dir.exists():
            raise FileNotFoundError(
                f"Cartella dataset non trovata: {self.root_dir}"
            )

        # Cerca tutte le coppie NOISY / CLEAN
        for folder in sorted(self.root_dir.iterdir()):
            if folder.is_dir():

                noisy_path = folder / "NOISY_SRGB_010.PNG"
                clean_path = folder / "GT_SRGB_010.PNG"

                if noisy_path.exists() and clean_path.exists():
                    self.samples.append(
                        (noisy_path, clean_path)
                    )

        if len(self.samples) == 0:
            raise RuntimeError(
                "Nessuna coppia NOISY/GT trovata. "
                "Controlla il percorso del dataset e i nomi dei file."
            )

        # Converte immagini PIL in tensori PyTorch
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        """
        Restituisce il numero totale di coppie noisy/clean trovate.
        """
        return len(self.samples)

    def __getitem__(self, index):
        """
        Restituisce una coppia:

        noisy_patch:
            patch rumorosa trasformata in tensore.

        clean_patch:
            stessa zona dell'immagine pulita trasformata in tensore.
        """

        noisy_path, clean_path = self.samples[index]

        # Apertura immagini originali
        noisy_img = Image.open(noisy_path).convert("RGB")
        clean_img = Image.open(clean_path).convert("RGB")

        # Controllo che noisy e clean abbiano la stessa dimensione
        if noisy_img.size != clean_img.size:
            raise ValueError(
                f"Dimensioni diverse tra NOISY e GT nel campione {index}: "
                f"{noisy_img.size} vs {clean_img.size}"
            )

        width, height = noisy_img.size

        # Controllo che l'immagine sia abbastanza grande
        if width < self.patch_size or height < self.patch_size:
            raise ValueError(
                f"Immagine troppo piccola per una patch "
                f"{self.patch_size}x{self.patch_size}. "
                f"Dimensione immagine: {width}x{height}"
            )

        # -----------------------------------------
        # SCELTA DELLA POSIZIONE DELLA PATCH
        # -----------------------------------------

        if self.random_crop:
            # Training:
            # posizione casuale ad ogni accesso al campione
            left = random.randint(
                0,
                width - self.patch_size
            )

            top = random.randint(
                0,
                height - self.patch_size
            )

        else:
            # Validation / test:
            # prendiamo sempre la patch centrale
            left = (
                width - self.patch_size
            ) // 2

            top = (
                height - self.patch_size
            ) // 2

        right = left + self.patch_size
        bottom = top + self.patch_size

        # -----------------------------------------
        # STESSO CROP SU NOISY E CLEAN
        # -----------------------------------------

        noisy_patch = noisy_img.crop(
            (left, top, right, bottom)
        )

        clean_patch = clean_img.crop(
            (left, top, right, bottom)
        )

        # Conversione in tensor
        noisy_patch = self.to_tensor(noisy_patch)
        clean_patch = self.to_tensor(clean_patch)

        return noisy_patch, clean_patch