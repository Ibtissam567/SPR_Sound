# -----------------------------------------------------------------------------
# PRDA ENSEM (Lorraine INP) - Classification des bruits respiratoires pediatriques
# Base : SPRSound / BioCAS 2022 (SJTU-YONGFU-RESEARCH-GRP)
# Fichier : donnees_2022.py
# Auteure : Ibtissam EDDADSI - ENSEM Nancy, ISN Systemes Autonomes, 2026-2027
# -----------------------------------------------------------------------------
"""Evenements respiratoires de SPRSound 2022, prets pour un ResNet.

Le depot ICBHI decoupe des cycles dans des fichiers .txt. Ici la source est
BioCAS2022 : un .wav et un .json du meme nom. L'etiquette d'un evenement
Normal devient sain (0). Toute autre etiquette devient anormale (1).
C'est la tache 1-1 du challenge 2022.

Le train officiel reste le train. Le test officiel reste separe en inter
et intra. La validation est un groupe d'enfants du train, jamais du test.
"""

from __future__ import annotations

import json
import os
import random
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

BASE = Path(
    os.environ.get(
        "SPRSOUND_2022",
        str(Path(__file__).resolve().parents[1] / "donnees" / "BioCAS2022"),
    )
)
FREQUENCE = 4000
N_FFT = 256
FENETRE = 80  # 20 ms a 4 kHz, comme la STFT de Chen
PAS = 40  # 10 ms
TAILLE_IMAGE = 224

GROUPES = {
    "train": ("train2022_json", "train2022_wav"),
    "inter": ("test2022_json/inter_test_json", "test2022_wav"),
    "intra": ("test2022_json/intra_test_json", "test2022_wav"),
}


def indexer() -> list[dict]:
    lignes = []
    for groupe, (dossier_json, dossier_wav) in GROUPES.items():
        for chemin in sorted((BASE / dossier_json).glob("*.json")):
            contenu = json.loads(chemin.read_text(encoding="utf-8"))
            audio = BASE / dossier_wav / f"{chemin.stem}.wav"
            if not audio.exists():
                continue
            patient = chemin.stem.split("_", 1)[0]
            for indice, evenement in enumerate(contenu.get("event_annotation", [])):
                debut = float(evenement["start"])
                fin = float(evenement["end"])
                if fin <= debut:
                    continue
                lignes.append(
                    {
                        "groupe": groupe,
                        "patient": patient,
                        "audio": str(audio),
                        "debut_ms": debut,
                        "fin_ms": fin,
                        "type": str(evenement.get("type", "")),
                        "label": 0 if evenement.get("type") == "Normal" else 1,
                        "indice": indice,
                    }
                )
    return lignes


def repartir_patients(lignes_train: list[dict], part_validation: float = 0.1, graine: int = 2022) -> tuple[set[str], set[str]]:
    """90 % des enfants du train pour apprendre, 10 % pour surveiller.

    Le tirage est fait dans chaque classe majoritaire de l'enfant, pour
    garder des sons anormaux dans la validation.
    """
    majorite: dict[str, int] = {}
    for ligne in lignes_train:
        patient = ligne["patient"]
        if ligne["label"] == 1:
            majorite[patient] = 1
        else:
            majorite.setdefault(patient, 0)

    alea = random.Random(graine)
    validation: set[str] = set()
    for classe in (0, 1):
        enfants = [patient for patient, etiquette in majorite.items() if etiquette == classe]
        alea.shuffle(enfants)
        nombre = max(1, round(part_validation * len(enfants)))
        validation.update(enfants[:nombre])
    apprentissage = set(majorite) - validation
    return apprentissage, validation


@lru_cache(maxsize=16)
def _audio_4k(chemin: str) -> torch.Tensor:
    with wave.open(chemin, "rb") as audio:
        frequence = audio.getframerate()
        canaux = audio.getnchannels()
        largeur = audio.getsampwidth()
        brut = audio.readframes(audio.getnframes())
    if largeur == 2:
        echantillons = np.frombuffer(brut, dtype="<i2").astype(np.float32) / 32768.0
    elif largeur == 4:
        echantillons = np.frombuffer(brut, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"largeur d'echantillon non geree : {largeur} dans {chemin}")
    if canaux > 1:
        echantillons = echantillons.reshape(-1, canaux).mean(axis=1)
    signal = torch.from_numpy(echantillons.copy())
    if frequence != FREQUENCE:
        facteur = frequence // FREQUENCE
        if facteur >= 2 and frequence % FREQUENCE == 0:
            reste = signal.numel() % facteur
            if reste:
                signal = signal[:-reste]
            signal = signal.view(-1, facteur).mean(dim=1)
        else:
            nouveau = int(round(signal.numel() * FREQUENCE / frequence))
            signal = torch.nn.functional.interpolate(
                signal.view(1, 1, -1), size=nouveau, mode="linear", align_corners=False
            ).view(-1)
    return signal.contiguous()


def spectrogramme(ligne: dict) -> torch.Tensor:
    signal = _audio_4k(ligne["audio"])
    debut = int(round(ligne["debut_ms"] / 1000 * FREQUENCE))
    fin = int(round(ligne["fin_ms"] / 1000 * FREQUENCE))
    debut = max(0, min(debut, signal.numel()))
    fin = max(debut + 1, min(fin, signal.numel()))
    extrait = signal[debut:fin]
    if extrait.numel() < FENETRE:
        extrait = torch.nn.functional.pad(extrait, (0, FENETRE - extrait.numel()))

    transformee = torch.stft(
        extrait,
        n_fft=N_FFT,
        hop_length=PAS,
        win_length=FENETRE,
        window=torch.hann_window(FENETRE),
        return_complex=True,
    )
    puissance = transformee.abs().square()
    db = 10.0 * torch.log10(puissance.clamp_min(1e-10))
    bas = torch.quantile(db, 0.05)
    haut = torch.quantile(db, 0.95)
    image = ((db - bas) / (haut - bas).clamp_min(1e-6)).clamp(0, 1)
    image = image.unsqueeze(0).unsqueeze(0)
    image = torch.nn.functional.interpolate(image, size=(TAILLE_IMAGE, TAILLE_IMAGE), mode="bilinear", align_corners=False)
    image = image.squeeze(0).repeat(3, 1, 1)
    moyenne = torch.tensor([0.485, 0.456, 0.406], dtype=image.dtype)[:, None, None]
    ecart = torch.tensor([0.229, 0.224, 0.225], dtype=image.dtype)[:, None, None]
    return (image - moyenne) / ecart


class Evenements2022(Dataset):
    def __init__(self, lignes: list[dict]):
        self.lignes = lignes

    def __len__(self) -> int:
        return len(self.lignes)

    def __getitem__(self, indice: int):
        ligne = self.lignes[indice]
        return spectrogramme(ligne), ligne["label"]
