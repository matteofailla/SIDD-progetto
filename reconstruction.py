"""Ricostruzione a risoluzione originale con patch sovrapposte."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def reconstruct_image(model, image, device, patch_size=128, stride=96, batch_size=8):
    """Riceve un tensore CPU [3,H,W]; restituisce [3,H,W] su CPU."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError('Atteso un tensore RGB [3,H,W].')
    if not 0 < stride <= patch_size or patch_size % 8 or batch_size < 1:
        raise ValueError('Parametri delle patch non validi.')
    image = image.cpu()
    _, h, w = image.shape
    padded = F.pad(image.unsqueeze(0), (0, max(0, patch_size-w),
                   0, max(0, patch_size-h)), mode='replicate').squeeze(0)
    _, hp, wp = padded.shape

    def starts(length):
        positions = list(range(0, length-patch_size+1, stride))
        if positions[-1] != length-patch_size:
            positions.append(length-patch_size)
        return positions

    coords = [(y,x) for y in starts(hp) for x in starts(wp)]
    result = torch.zeros_like(padded)
    counts = torch.zeros((1,hp,wp), dtype=padded.dtype)
    # Solo un piccolo batch di patch viene trasferito sulla GPU.
    for i in range(0, len(coords), batch_size):
        group = coords[i:i+batch_size]
        patches = torch.stack([padded[:,y:y+patch_size,x:x+patch_size]
                               for y,x in group]).to(device)
        predictions = model(patches).cpu()
        for prediction, (y,x) in zip(predictions, group):
            result[:,y:y+patch_size,x:x+patch_size] += prediction
            counts[:,y:y+patch_size,x:x+patch_size] += 1
    # Media delle predizioni nelle zone sovrapposte; rimozione del padding.
    return (result / counts)[:, :h, :w].contiguous()
