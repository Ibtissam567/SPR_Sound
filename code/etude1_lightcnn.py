# -----------------------------------------------------------------------------
# PRDA ENSEM (Lorraine INP) - Classification des bruits respiratoires pediatriques
# Base : SPRSound / BioCAS 2022 (SJTU-YONGFU-RESEARCH-GRP)
# Fichier : etude1_lightcnn.py
# Auteure : Ibtissam EDDADSI - ENSEM Nancy, ISN Systemes Autonomes, 2026-2027
# -----------------------------------------------------------------------------
"""Etude 1, le LightCNN de Chen, sur STFT, Mel puis Wav2vec.

Memes regles que les trois ResNet18 : Poor Quality retire des deux
cotes, lot 32 si la memoire du GPU le permet, Adam 1e-3, perte ponderee,
20 epoques, arret si la validation ne baisse plus pendant 10 epoques.
Les images deja calculees sont relues, pas recalculees.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

import etude1_resnet as base
from etude1_resnet import (
    EPOQUES,
    FEATURES,
    GRAINE,
    TAILLE,
    ImagesMemoire,
    contexte_precision,
    creer_scaler,
    ecrire_json,
    evaluer,
    indexer,
    lire_suivi,
    log,
    mesures_utiles,
    plateforme,
    regler_appareil,
    regler_chemins,
    resoudre_donnees,
    resoudre_sortie,
)
from donnees_2022 import repartir_patients
from modele_lightcnn import lightcnn_binaire
from modele_resnet import poids_classes


def charger_images(feature: str, lignes: list[dict]) -> torch.Tensor:
    dossier = base.CACHE / feature
    manquants = [ligne for ligne in lignes if not (dossier / f"{ligne['stem']}.pt").exists()]
    if manquants:
        log(f"cache {feature} incomplet, {len(manquants)} images a calculer")
        return base.construire_images(feature, lignes)
    pile = torch.empty(len(lignes), 3, TAILLE, TAILLE, dtype=torch.float16)
    for indice, ligne in enumerate(lignes):
        pile[indice] = torch.load(dossier / f"{ligne['stem']}.pt", weights_only=True)
        if indice % 500 == 0:
            log(f"cache {feature} {indice + 1}/{len(lignes)}")
    log(f"cache {feature} pret {len(lignes)}")
    return pile


def chemin_reprise(feature: str) -> Path:
    return base.SORTIE / "modeles" / f"etude1_{feature}_lightcnn_reprise.pt"


def chemin_modele(feature: str) -> Path:
    return base.SORTIE / "modeles" / f"etude1_{feature}_lightcnn.pt"


def deposer_poids(etat: dict, epoque: int, feature: str) -> None:
    dossier = base.SORTIE / "modeles"
    dossier.mkdir(parents=True, exist_ok=True)
    torch.save({"etat": etat, "epoque": epoque, "feature": feature, "classifieur": "lightcnn"}, chemin_modele(feature))


def lot_qui_tient(perte: nn.Module) -> int:
    if base.APPAREIL.type != "cuda":
        return base.LOT
    for lot in (32, 16, 8, 4):
        reseau = lightcnn_binaire().to(base.APPAREIL)
        optimiseur = torch.optim.Adam(reseau.parameters(), lr=1e-3)
        try:
            images = torch.randn(lot, 3, TAILLE, TAILLE, device=base.APPAREIL)
            labels = torch.randint(0, 2, (lot,), device=base.APPAREIL)
            optimiseur.zero_grad(set_to_none=True)
            cout = perte(reseau(images), labels)
            cout.backward()
            del images, labels, cout, reseau, optimiseur
            torch.cuda.empty_cache()
            return lot
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            log(f"lot {lot} trop grand pour le LightCNN")
            del reseau, optimiseur
            torch.cuda.empty_cache()
    raise RuntimeError("le LightCNN ne tient dans aucun lot essaye")


def entrainer_une(feature: str, lignes: list[dict], images: torch.Tensor, groupes: dict[str, list[int]]) -> dict:
    debut = base.maintenant()
    chrono = __import__("time").perf_counter()
    fiche = {
        "nom": f"{feature}_lightcnn",
        "feature": feature,
        "classifieur": "lightcnn",
        "statut": "started",
        "appareil": str(base.APPAREIL),
        "lot": base.LOT,
        "precision": "32",
        "debut": debut,
        "fin": None,
        "duree_s": None,
        "apprentissage": len(groupes["apprentissage"]),
        "validation": len(groupes["validation"]),
        "test": None,
        "inter": None,
        "intra": None,
        "epoques_faites": 0,
        "erreur": None,
    }
    labels = [ligne["label"] for ligne in lignes]
    chargeur_train = DataLoader(
        ImagesMemoire(images, labels, groupes["apprentissage"]),
        batch_size=base.LOT,
        shuffle=True,
        num_workers=0,
        drop_last=True,
        pin_memory=base.APPAREIL.type == "cuda",
        generator=torch.Generator().manual_seed(GRAINE),
    )
    chargeur_validation = DataLoader(
        ImagesMemoire(images, labels, groupes["validation"]),
        batch_size=base.LOT,
        shuffle=False,
        num_workers=0,
        pin_memory=base.APPAREIL.type == "cuda",
    )
    reseau = lightcnn_binaire().to(base.APPAREIL)
    poids = poids_classes([labels[i] for i in groupes["apprentissage"]]).to(base.APPAREIL)
    perte = nn.CrossEntropyLoss(weight=poids)
    optimiseur = torch.optim.Adam(reseau.parameters(), lr=1e-3)
    scaler = creer_scaler()
    meilleure_perte = float("inf")
    patience = 0
    meilleur_etat = None
    meilleure_epoque = 0
    depart = 1
    reprise_chemin = chemin_reprise(feature)
    if reprise_chemin.exists():
        reprise = torch.load(reprise_chemin, map_location="cpu", weights_only=False)
        reseau.load_state_dict(reprise["etat"])
        reseau.to(base.APPAREIL)
        optimiseur.load_state_dict(reprise["optimiseur"])
        for etat in optimiseur.state.values():
            for cle, valeur in etat.items():
                if torch.is_tensor(valeur):
                    etat[cle] = valeur.to(base.APPAREIL)
        depart = int(reprise["epoque"]) + 1
        meilleure_perte = float(reprise["meilleure_perte"])
        patience = int(reprise["patience"])
        meilleur_etat = reprise["meilleur_etat"]
        meilleure_epoque = int(reprise["meilleure_epoque"])
        log(f"lightcnn {feature} reprise a l'epoque {depart}")
    try:
        for epoque in range(depart, EPOQUES + 1):
            reseau.train()
            for lot_images, lot_labels in chargeur_train:
                lot_images = lot_images.to(base.APPAREIL, non_blocking=True)
                lot_labels = lot_labels.to(base.APPAREIL, non_blocking=True).long()
                optimiseur.zero_grad(set_to_none=True)
                with contexte_precision():
                    cout = perte(reseau(lot_images), lot_labels)
                if not torch.isfinite(cout):
                    raise RuntimeError(f"perte non finie a l'epoque {epoque}")
                if scaler is None:
                    cout.backward()
                    optimiseur.step()
                else:
                    scaler.scale(cout).backward()
                    scaler.step(optimiseur)
                    scaler.update()
            mesures, cout_validation = evaluer(reseau, chargeur_validation, perte)
            fiche["epoques_faites"] = epoque
            log(
                f"lightcnn {feature} epoque {epoque}  perte {cout_validation:.4f}  "
                f"SE {mesures['sensibilite']:.3f}  SP {mesures['specificite']:.3f}  "
                f"acc {mesures['exactitude']:.3f}"
            )
            if cout_validation < meilleure_perte - 1e-4:
                meilleure_perte = cout_validation
                patience = 0
                meilleure_epoque = epoque
                meilleur_etat = {cle: valeur.detach().cpu().clone() for cle, valeur in reseau.state_dict().items()}
                deposer_poids(meilleur_etat, meilleure_epoque, feature)
            else:
                patience += 1
            reprise_chemin.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "etat": {cle: valeur.detach().cpu() for cle, valeur in reseau.state_dict().items()},
                    "optimiseur": optimiseur.state_dict(),
                    "epoque": epoque,
                    "meilleure_perte": meilleure_perte,
                    "patience": patience,
                    "meilleur_etat": meilleur_etat,
                    "meilleure_epoque": meilleure_epoque,
                },
                reprise_chemin,
            )
            if patience >= base.PATIENCE:
                log(f"lightcnn {feature} arret anticipe a l'epoque {epoque}")
                break
        if meilleur_etat is None:
            raise RuntimeError("aucun etat sauvegarde")
        reseau.load_state_dict(meilleur_etat)
        reseau.to(base.APPAREIL)
        tests = {
            nom: DataLoader(
                ImagesMemoire(images, labels, groupes[nom]),
                batch_size=base.LOT,
                shuffle=False,
                pin_memory=base.APPAREIL.type == "cuda",
            )
            for nom in ("test", "inter", "intra")
        }
        for nom, chargeur in tests.items():
            mesures, _ = evaluer(reseau, chargeur)
            fiche[nom] = mesures_utiles(mesures)
            log(
                f"lightcnn {feature} {nom}  SE {mesures['sensibilite']:.3f}  "
                f"SP {mesures['specificite']:.3f}  acc {mesures['exactitude']:.3f}"
            )
        deposer_poids(meilleur_etat, meilleure_epoque, feature)
        fiche["statut"] = "finished"
        fiche["meilleure_epoque"] = meilleure_epoque
        fiche["poids"] = str(chemin_modele(feature))
    except Exception as exc:
        fiche["statut"] = "failed"
        fiche["erreur"] = str(exc)
        log(f"lightcnn {feature} echec {exc}")
        log(traceback.format_exc())
    fiche["fin"] = base.maintenant()
    fiche["duree_s"] = round(__import__("time").perf_counter() - chrono, 1)
    return fiche


def main() -> None:
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument("--donnees", default=None)
    analyseur.add_argument("--sortie", default=None)
    analyseur.add_argument("--precision", choices=("32", "mixte"), default="32")
    arguments = analyseur.parse_args()
    regler_chemins(resoudre_sortie(arguments.sortie))
    dossier = resoudre_donnees(arguments.donnees)
    base.etude_2022.BASE = dossier
    regler_appareil(arguments.precision)
    lignes, exclus = indexer()
    if exclus < 150:
        raise SystemExit(f"effectif inattendu, Poor Quality exclus {exclus}")
    train = [ligne for ligne in lignes if ligne["groupe"] == "train"]
    enfants_train, enfants_validation = repartir_patients(train, graine=GRAINE)
    index = {nom: [] for nom in ("apprentissage", "validation", "inter", "intra", "test")}
    for position, ligne in enumerate(lignes):
        if ligne["groupe"] == "train" and ligne["patient"] in enfants_train:
            index["apprentissage"].append(position)
        elif ligne["groupe"] == "train" and ligne["patient"] in enfants_validation:
            index["validation"].append(position)
        elif ligne["groupe"] in ("inter", "intra"):
            index[ligne["groupe"]].append(position)
            index["test"].append(position)
    poids = poids_classes([lignes[i]["label"] for i in index["apprentissage"]])
    lot = lot_qui_tient(nn.CrossEntropyLoss(weight=poids.to(base.APPAREIL)))
    base.LOT = lot
    log(
        f"lightcnn plateforme {plateforme()}  appareil {base.APPAREIL}  lot {lot}  "
        f"donnees {dossier}  sortie {base.SORTIE}"
    )
    log(
        f"poor quality exclus {exclus}  "
        f"apprentissage {len(index['apprentissage'])}  "
        f"validation {len(index['validation'])}  "
        f"inter {len(index['inter'])}  intra {len(index['intra'])}"
    )
    suivi = lire_suivi()
    suivi["lightcnn"] = "lance"
    suivi["plateforme"] = plateforme()
    suivi["appareil"] = str(base.APPAREIL)
    suivi["precision"] = "32"
    suivi["epoques_max"] = EPOQUES
    finis = {
        run["feature"]
        for run in suivi.get("runs", [])
        if run.get("statut") == "finished" and run.get("classifieur") == "lightcnn"
    }
    ecrire_json(base.SUIVI, suivi)
    for feature in FEATURES:
        if feature in finis:
            log(f"lightcnn {feature} deja termine")
            continue
        log(f"debut lightcnn {feature}")
        images = charger_images(feature, lignes)
        fiche = entrainer_une(feature, lignes, images, index)
        suivi["runs"] = [
            run
            for run in suivi["runs"]
            if not (run.get("feature") == feature and run.get("classifieur") == "lightcnn")
        ]
        suivi["runs"].append(fiche)
        ecrire_json(base.SUIVI, suivi)
        del images
        if base.APPAREIL.type == "cuda":
            torch.cuda.empty_cache()
        log(
            f"fin lightcnn {feature} statut {fiche['statut']} "
            f"duree_s {fiche['duree_s']} poids {fiche.get('poids')}"
        )
        if fiche["statut"] != "finished":
            sys.exit(1)


if __name__ == "__main__":
    main()
