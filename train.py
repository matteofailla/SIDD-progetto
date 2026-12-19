import os
import random
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from reconstruction import reconstruct_image
from config import DATASET_ROOT, OUTPUT_DIR
from data_classes.sidd_dataset import SIDDDataset
from model_classes.autoencoder import DenoisingAutoencoder

# Configurazione
PATCH_SIZE = 128
BATCH_SIZE = 8
PATCHES_PER_IMAGE = 8
INFERENCE_STRIDE = 96
EPOCHS = 50
PATIENCE = 10
LEARNING_RATE = 0.001
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10
RANDOM_SEED = 42

# Nomi compatibili con evaluate.py: conservare prima i vecchi output.
MODEL_PATH = OUTPUT_DIR / 'denoising_autoencoder.pth'
SPLIT_PATH = OUTPUT_DIR / 'split_indices.pth'
LOSS_HISTORY_PATH = OUTPUT_DIR / 'loss_history.pth'
LOSS_PLOT_PATH = OUTPUT_DIR / 'training_validation_loss.png'
CHECKPOINT_PATH = OUTPUT_DIR / 'training_checkpoint.pth'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def split_dataset(samples):
    """Split per scena sulle coppie originali, prima del crop."""
    if abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) > 1e-8:
        raise ValueError('Le proporzioni devono sommare a 1.')

    # Il secondo campo del nome della cartella identifica la scena SIDD.
    groups = {}
    for index, (noisy_path, clean_path) in enumerate(samples):
        fields = noisy_path.parent.name.split('_')
        if len(fields) != 7 or not fields[1].isdigit():
            raise ValueError(f'Nome cartella SIDD non valido: {noisy_path.parent}')
        groups.setdefault(fields[1], []).append(index)

    scenes = sorted(groups)
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    order = torch.randperm(len(scenes), generator=generator).tolist()
    scenes = [scenes[i] for i in order]
    n_train = int(TRAIN_RATIO * len(scenes))
    n_val = int(VAL_RATIO * len(scenes))
    if min(n_train, n_val, len(scenes) - n_train - n_val) == 0:
        raise ValueError('Numero di scene insufficiente per lo split.')
    scene_split = {
        'train': scenes[:n_train],
        'validation': scenes[n_train:n_train + n_val],
        'test': scenes[n_train + n_val:]
    }
    split = {name: sorted(i for scene in selected for i in groups[scene])
             for name, selected in scene_split.items()}

    # Controllo indipendente degli indici e delle scene effettive.
    a, b, c = map(set, split.values())
    if a & b or a & c or b & c or (a | b | c) != set(range(len(samples))):
        raise RuntimeError('Split degli indici non valido.')
    scene_sets = [{samples[i][0].parent.name.split('_')[1] for i in indices}
                  for indices in split.values()]
    a, b, c = scene_sets
    if a & b or a & c or b & c or (a | b | c) != set(groups):
        raise RuntimeError('Split delle scene non valido.')
    for name, selected in scene_split.items():
        print(f'{name}: scene {sorted(selected)}; '
              f'{len(split[name])}/{len(samples)} immagini '
              f'({100 * len(split[name]) / len(samples):.2f}%)')
    return split

def save_checkpoint(state):
    """Salva il checkpoint tramite un file temporaneo."""
    temp_path = CHECKPOINT_PATH.with_suffix('.tmp')

    torch.save(state, temp_path)
    os.replace(temp_path, CHECKPOINT_PATH)


def load_checkpoint(model, optimizer):
    """Ripristina lo stato dell'ultimo addestramento salvato."""
    if not CHECKPOINT_PATH.exists():
        return None

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location='cpu',
        weights_only=True
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    random.setstate(checkpoint['python_random_state'])
    torch.set_rng_state(checkpoint['torch_random_state'])

    if DEVICE.type == 'cuda' and checkpoint['cuda_random_state'] is not None:
        torch.cuda.set_rng_state_all(checkpoint['cuda_random_state'])

    print(f"Checkpoint caricato: epoca {checkpoint['epoch']}")

    return checkpoint

def train():
    # Seed per crop casuali, inizializzazione e shuffle.
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if DEVICE.type == 'cuda':
        torch.cuda.manual_seed_all(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print('Device utilizzato:', DEVICE)
    if DEVICE.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(0))
    else:
        print('ATTENZIONE: GPU non disponibile; training su CPU.')

    # Split sulle coppie originali, prima di moltiplicare le patch.
    base = SIDDDataset(DATASET_ROOT, full_image=True)
    split = split_dataset(base.samples)
    torch.save(split, SPLIT_PATH)
    train_dataset = SIDDDataset(DATASET_ROOT, patch_size=PATCH_SIZE,
                                random_crop=True,
                                patches_per_image=PATCHES_PER_IMAGE,
                                sample_indices=split['train'])
    val_dataset = SIDDDataset(DATASET_ROOT, full_image=True,
                              sample_indices=split['validation'])
    for name, indices in split.items():
        print(f'{name}: {len(indices)} immagini')
    print(f'Patch di training per epoca: {len(train_dataset)}')
    # Il test non viene usato nel training. Validation: una foto alla volta.
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    model = DenoisingAutoencoder().to(DEVICE)
    mse_loss = nn.MSELoss()
    l1_loss = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_val_loss = float('inf')
    best_epoch = 0
    epochs_without_improvement = 0
    train_history, val_history = [], []
    start_epoch = 1

    # Ripristino dell'addestramento, se esiste un checkpoint
    checkpoint = load_checkpoint(model, optimizer)

    if checkpoint is not None:
        if checkpoint['split'] != split:
            raise RuntimeError('Lo split non coincide con quello del checkpoint.')

        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['best_val_loss']
        best_epoch = checkpoint['best_epoch']
        epochs_without_improvement = checkpoint['epochs_without_improvement']
        train_history = checkpoint['train_history']
        val_history = checkpoint['val_history']

        print(f'Ripresa del training dall\'epoca {start_epoch}')
    else:
        print('Nuovo addestramento: partenza dall\'epoca 1.')

    for epoch in range(start_epoch, EPOCHS + 1):
        if epochs_without_improvement >= PATIENCE:
            print('Early stopping già raggiunto.')
            break
        # Genera nuove patch casuali, caricando ogni coppia una sola volta.
        train_dataset.prepare_epoch()
        model.train()
        train_loss = 0.0
        for noisy, clean in tqdm(train_loader, desc=f'Epoch {epoch}/{EPOCHS}'):
            noisy, clean = noisy.to(DEVICE), clean.to(DEVICE)
            optimizer.zero_grad()
            output = model(noisy)
            loss = 0.5 * mse_loss(output, clean) + 0.5 * l1_loss(output, clean)
            loss.backward()
            optimizer.step()
            # Media pesata per numero di campioni, anche con batch finale ridotto.
            train_loss += loss.item() * noisy.size(0)
        avg_train_loss = train_loss / len(train_dataset)
        train_dataset.clear_cache()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for noisy, clean in val_loader:
                # Le immagini complete restano in RAM; solo le patch vanno in GPU.
                output = reconstruct_image(model, noisy.squeeze(0), DEVICE,
                                           PATCH_SIZE, INFERENCE_STRIDE, BATCH_SIZE)
                target = clean.squeeze(0)
                loss = 0.5 * mse_loss(output, target) + 0.5 * l1_loss(output, target)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_dataset)
        train_history.append(avg_train_loss)
        val_history.append(avg_val_loss)
        print(f'Epoch {epoch}: Train Loss {avg_train_loss:.6f} | Val Loss {avg_val_loss:.6f}')

        # Se la validation migliora, salviamo i pesi e azzeriamo il contatore.
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), MODEL_PATH)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # Salvataggio dello storico a ogni epoca.
        torch.save({
            'train_loss': train_history,
            'validation_loss': val_history,
            'best_epoch': best_epoch
        }, LOSS_HISTORY_PATH)

        # Salvataggio del checkpoint per riprendere il training.
        save_checkpoint({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch,
            'epochs_without_improvement': epochs_without_improvement,
            'train_history': train_history,
            'val_history': val_history,
            'split': split,
            'python_random_state': random.getstate(),
            'torch_random_state': torch.get_rng_state(),
            'cuda_random_state': (
                torch.cuda.get_rng_state_all()
                if DEVICE.type == 'cuda' else None
            )
        })

        print(f'Checkpoint salvato: epoca {epoch}')

        if epochs_without_improvement >= PATIENCE:
            print('Early stopping: nessun miglioramento della validation loss.')
            break

    epochs_range = range(1, len(train_history) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, train_history, label='Training Loss')
    plt.plot(epochs_range, val_history, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training e Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_PATH, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Training completato. Migliore epoca: {best_epoch}, validation loss: {best_val_loss:.6f}')
    print('Modello salvato in:', MODEL_PATH)


if __name__ == '__main__':
    train()
