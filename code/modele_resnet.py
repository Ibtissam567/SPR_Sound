# -----------------------------------------------------------------------------
# PRDA ENSEM (Lorraine INP) - Classification des bruits respiratoires pediatriques
# Base : SPRSound / BioCAS 2022 (SJTU-YONGFU-RESEARCH-GRP)
# Fichier : modele_resnet.py
# Auteure : Ibtissam EDDADSI - ENSEM Nancy, ISN Systemes Autonomes, 2026-2027
# -----------------------------------------------------------------------------
"""ResNet18 pre-entraine sur ImageNet, regle pour sain contre anormal.

Chen utilise ce reseau sur une STFT. Le depot ICBHI reconstruisait un
ResNet18 a la main sur des images 75x50, parce que sa base n'est pas
SPRSound. Ici la derniere couche est remplacee. Deux sorties pour sain contre
anormal, trois quand la mauvaise qualite est une classe a part.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def resnet18_binaire(pretrained: bool = True, classes: int = 2) -> nn.Module:
    poids = ResNet18_Weights.DEFAULT if pretrained else None
    reseau = resnet18(weights=poids)
    reseau.fc = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(reseau.fc.in_features, classes))
    return reseau


def poids_classes(labels: list[int], classes: int = 2) -> torch.Tensor:
    """Poids inversement proportionnels a la racine du nombre d'exemples.

    C'est le reglage de Chen pour que la classe anormale, moins nombreuse,
    ne disparaisse pas dans la perte. La somme des poids vaut le nombre
    de classes.
    """
    comptes = torch.bincount(torch.tensor(labels, dtype=torch.long), minlength=classes).float()
    poids = 1.0 / comptes.clamp_min(1.0).sqrt()
    return poids / poids.sum() * float(classes)
