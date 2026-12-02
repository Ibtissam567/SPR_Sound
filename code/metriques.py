# -----------------------------------------------------------------------------
# PRDA ENSEM (Lorraine INP) - Classification des bruits respiratoires pediatriques
# Base : SPRSound / BioCAS 2022 (SJTU-YONGFU-RESEARCH-GRP)
# Fichier : metriques.py
# Auteure : Ibtissam EDDADSI - ENSEM Nancy, ISN Systemes Autonomes, 2026-2027
# -----------------------------------------------------------------------------
"""Scores du challenge BioCAS 2022, tache binaire.

La sensibilite compte les evenements anormaux reconnus.
La specificite compte les evenements normaux reconnus.
"""

from __future__ import annotations

import torch


def scores_binaire(vrais: torch.Tensor, predits: torch.Tensor) -> dict[str, float]:
    vrais = vrais.detach().cpu().view(-1).long()
    predits = predits.detach().cpu().view(-1).long()
    vrais_positifs = int(((predits == 1) & (vrais == 1)).sum())
    faux_negatifs = int(((predits == 0) & (vrais == 1)).sum())
    vrais_negatifs = int(((predits == 0) & (vrais == 0)).sum())
    faux_positifs = int(((predits == 1) & (vrais == 0)).sum())

    sensibilite = vrais_positifs / max(1, vrais_positifs + faux_negatifs)
    specificite = vrais_negatifs / max(1, vrais_negatifs + faux_positifs)
    moyenne = 0.5 * (sensibilite + specificite)
    if sensibilite + specificite == 0:
        harmonique = 0.0
    else:
        harmonique = 2 * sensibilite * specificite / (sensibilite + specificite)
    score = 0.5 * (moyenne + harmonique)
    exactitude = float((predits == vrais).float().mean()) if vrais.numel() else 0.0
    return {
        "sensibilite": sensibilite,
        "specificite": specificite,
        "score_moyen": moyenne,
        "score_harmonique": harmonique,
        "score": score,
        "exactitude": exactitude,
        "nombre": int(vrais.numel()),
    }
