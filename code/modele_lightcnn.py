# -----------------------------------------------------------------------------
# PRDA ENSEM (Lorraine INP) - Classification des bruits respiratoires pediatriques
# Base : SPRSound / BioCAS 2022 (SJTU-YONGFU-RESEARCH-GRP)
# Fichier : modele_lightcnn.py
# Auteure : Ibtissam EDDADSI - ENSEM Nancy, ISN Systemes Autonomes, 2026-2027
# -----------------------------------------------------------------------------
"""LightCNN de Chen et al. pour une image 224x224 a 3 canaux.

L'article decrit quatre convolutions (32 filtres de 81, puis 64 de 49,
96 de 25 et 96 de 9), chacune suivie d'une normalisation et d'un
max-pooling a fenetre de 4, puis deux couches denses separees par un
dropout de 0,0325. La figure 3 met aussi une BatchNorm apres la
premiere convolution.

Quatre pooling de pas 4 ne tiennent pas dans 224 : apres trois pooling
il reste une carte 3x3, plus petite que la fenetre de 4. Le dernier
pooling prend donc cette carte entiere (fenetre 3). La premiere couche
dense a 96 unites, le nombre de canaux laisse par la derniere
convolution : l'article n'en donne pas d'autre largeur.
"""

from __future__ import annotations

from torch import nn


def _bloc(entree: int, sortie: int, noyau: int, fenetre: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(entree, sortie, noyau, padding=noyau // 2, bias=False),
        nn.BatchNorm2d(sortie),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=fenetre, stride=fenetre),
    )


class LightCNN(nn.Module):
    def __init__(self, classes: int = 2) -> None:
        super().__init__()
        self.tronc = nn.Sequential(
            _bloc(3, 32, 81, 4),
            _bloc(32, 64, 49, 4),
            _bloc(64, 96, 25, 4),
            _bloc(96, 96, 9, 3),
        )
        self.tete = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.0325),
            nn.Linear(96, classes),
        )

    def forward(self, images):
        return self.tete(self.tronc(images))


def lightcnn_binaire() -> nn.Module:
    return LightCNN(classes=2)
