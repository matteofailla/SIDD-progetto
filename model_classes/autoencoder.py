import torch
import torch.nn as nn


class DenoisingAutoencoder(nn.Module):
    """
    Rete convoluzionale residuale per image denoising.

    Invece di ricostruire completamente l'immagine da zero,
    la rete impara una correzione da applicare all'immagine rumorosa.

    Output finale:
        denoised = noisy + correction

    La risoluzione spaziale viene mantenuta costante
    durante tutta la rete.
    """

    def __init__(self):
        super(DenoisingAutoencoder, self).__init__()

        # =================================================
        # FEATURE EXTRACTION
        # =================================================

        self.features = nn.Sequential(

            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=64,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=32,
                out_channels=3,
                kernel_size=3,
                padding=1
            )
        )

    def forward(self, x):

        # =================================================
        # 1. PREDIZIONE DELLA CORREZIONE
        # =================================================

        correction = self.features(x)

        # =================================================
        # 2. RESIDUAL CONNECTION
        # =================================================

        # La rete non ricostruisce tutta l'immagine.
        # Impara soltanto una correzione da applicare
        # all'immagine rumorosa originale.
        output = x + correction

        # =================================================
        # 3. LIMITAZIONE INTERVALLO PIXEL
        # =================================================

        # Le immagini convertite con ToTensor()
        # hanno valori nell'intervallo [0, 1].
        #
        # Clamp evita valori negativi
        # o superiori a 1.
        output = torch.clamp(
            output,
            min=0.0,
            max=1.0
        )

        return output


# =========================================================
# TEST DEL MODELLO
# =========================================================

if __name__ == "__main__":

    model = DenoisingAutoencoder()

    test_input = torch.rand(
        1,
        3,
        128,
        128
    )

    test_output = model(
        test_input
    )

    print(
        "Input shape:",
        test_input.shape
    )

    print(
        "Output shape:",
        test_output.shape
    )

    print(
        "Valore minimo output:",
        test_output.min().item()
    )

    print(
        "Valore massimo output:",
        test_output.max().item()
    )