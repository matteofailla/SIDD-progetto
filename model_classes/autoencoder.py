import torch
import torch.nn as nn


class DenoisingAutoencoder(nn.Module):
    """Autoencoder convoluzionale per il denoising di patch RGB 128x128."""

    def __init__(self):
        super().__init__()

        # ENCODER: riduzione progressiva della risoluzione spaziale.
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),  # [32, 64, 64]
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),  # [64, 32, 32]
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU()   # [128, 16, 16]: bottleneck
        )

        # DECODER: ricostruzione della risoluzione originale.
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2,
                               padding=1, output_padding=1),
            nn.ReLU(),  # [64, 32, 32]
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2,
                               padding=1, output_padding=1),
            nn.ReLU(),  # [32, 64, 64]
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2,
                               padding=1, output_padding=1),
            nn.Sigmoid()  # [3, 128, 128], valori tra 0 e 1
        )

    def forward(self, x):
        # L'encoder produce la rappresentazione latente z.
        z = self.encoder(x)
        # Il decoder ricostruisce l'immagine a partire da z.
        output = self.decoder(z)
        return output


if __name__ == "__main__":
    model = DenoisingAutoencoder()
    model.eval()
    test_input = torch.rand(1, 3, 128, 128)

    with torch.no_grad():
        latent = model.encoder(test_input)
        test_output = model(test_input)

    print("Input shape:", test_input.shape)
    print("Bottleneck shape:", latent.shape)
    print("Output shape:", test_output.shape)
    print("Valore minimo output:", test_output.min().item())
    print("Valore massimo output:", test_output.max().item())

    assert latent.shape == (1, 128, 16, 16)
    assert test_output.shape == test_input.shape
    assert torch.isfinite(test_output).all()
    assert (test_output >= 0).all() and (test_output <= 1).all()
    print("Test del modello superato.")