import matplotlib.pyplot as plt

from config import DATASET_ROOT
from data_classes.sidd_dataset import SIDDDataset


# Creazione dataset
# random_crop=False -> usa sempre la patch centrale
dataset = SIDDDataset(
    DATASET_ROOT,
    patch_size=128,
    random_crop=False
)


# Numero totale campioni
print("Numero totale campioni:", len(dataset))


# Prendiamo il primo esempio
noisy_img, clean_img = dataset[0]


# Shape dei tensori
print("Shape immagine rumorosa:", noisy_img.shape)
print("Shape immagine pulita:", clean_img.shape)


# Convertiamo da Tensor [C, H, W]
# a immagine [H, W, C] per Matplotlib
noisy_img = noisy_img.permute(1, 2, 0).numpy()
clean_img = clean_img.permute(1, 2, 0).numpy()


# Visualizzazione
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(noisy_img)
axes[0].set_title("NOISY PATCH")
axes[0].axis("off")

axes[1].imshow(clean_img)
axes[1].set_title("CLEAN PATCH")
axes[1].axis("off")

plt.tight_layout()
plt.show()