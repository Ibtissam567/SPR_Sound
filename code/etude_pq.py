# -----------------------------------------------------------------------------
# PRDA ENSEM (Lorraine INP) - Classification des bruits respiratoires pediatriques
# Base : SPRSound / BioCAS 2022 (SJTU-YONGFU-RESEARCH-GRP)
# Fichier : etude_pq.py
# Auteure : Ibtissam EDDADSI - ENSEM Nancy, ISN Systemes Autonomes, 2026-2027
# -----------------------------------------------------------------------------
"""Etudes 2 et 3 : ou placer les enregistrements Poor Quality.

Etude 2 : l'apprentissage et la validation sont ceux de l'etude 1.
Les Poor Quality du test officiel sont evalues a part. Le reseau reste
binaire, il ne les a jamais vus.

Etude 3 : ces enregistrements suivent le meme decoupage par enfant que
l'etude 1, dans l'apprentissage, la validation et le test. Le reseau a
trois sorties : sain, anormal, mauvaise qualite.

Les images STFT, Mel et Wav2vec deja ecrites dans le cache sont relues.
Seuls les fichiers absents du cache sont calcules : l'etude 1 a saute
les Poor Quality avant d'ecrire le cache, donc ces enregistrements-la
manquent encore. Les poids ne recouvrent pas ceux de l'etude 1.
"""

from __future__ import annotations

import argparse
import sys
import traceback

import torch
from torch import nn
from torch.utils.data import DataLoader

import etude1_resnet as base
import etude_2022
from donnees_2022 import repartir_patients
from etude1_lightcnn import charger_images
from etude1_resnet import (
    EPOQUES,
    FEATURES,
    GRAINE,
    TAILLE,
    ImagesMemoire,
    contexte_precision,
    creer_scaler,
    ecrire_json,
    log,
    mesures_utiles,
    plateforme,
    regler_appareil,
    regler_chemins,
    resoudre_donnees,
    resoudre_sortie,
)
from etude_2022 import categorie, fichiers_json, lire_nom, wav_du_json
from metriques import scores_binaire
from modele_lightcnn import LightCNN
from modele_resnet import poids_classes, resnet18_binaire


def indexer_tout() -> list[dict]:
    lignes = []
    for groupe, chemin in fichiers_json():
        contenu = __import__("json").loads(chemin.read_text(encoding="utf-8"))
        famille = categorie(str(contenu.get("record_annotation", "")))
        if famille not in ("sain", "anormal", "mauvaise qualite"):
            continue
        audio = wav_du_json(groupe, chemin.stem)
        if not audio.exists():
            continue
        info = lire_nom(chemin.stem)
        label = {"sain": 0, "anormal": 1, "mauvaise qualite": 2}[famille]
        lignes.append(
            {
                "groupe": groupe,
                "patient": info["patient"],
                "audio": str(audio),
                "stem": chemin.stem,
                "label": label,
            }
        )
    return lignes


def decouper(lignes: list[dict], etude: int) -> dict[str, list[int]]:
    """Meme graine et memes enfants de validation que l'etude 1."""
    train_clinique = [ligne for ligne in lignes if ligne["groupe"] == "train" and ligne["label"] != 2]
    enfants_train, enfants_validation = repartir_patients(train_clinique, graine=GRAINE)
    index = {nom: [] for nom in ("apprentissage", "validation", "inter", "intra", "test", "pq")}
    for position, ligne in enumerate(lignes):
        mauvaise = ligne["label"] == 2
        if ligne["groupe"] == "train":
            if etude == 2 and mauvaise:
                continue
            if ligne["patient"] in enfants_validation:
                index["validation"].append(position)
            else:
                index["apprentissage"].append(position)
        elif ligne["groupe"] in ("inter", "intra"):
            if etude == 2 and mauvaise:
                index["pq"].append(position)
            else:
                index[ligne["groupe"]].append(position)
                index["test"].append(position)
    return index


def scores_jeu(vrais: torch.Tensor, predits: torch.Tensor, classes: int) -> dict:
    if classes == 2:
        return scores_binaire(vrais, predits)
    vrais = vrais.detach().cpu().view(-1).long()
    predits = predits.detach().cpu().view(-1).long()
    positif = vrais == 1
    pred_pos = predits == 1
    vrais_positifs = int((pred_pos & positif).sum())
    faux_negatifs = int((~pred_pos & positif).sum())
    vrais_negatifs = int((~pred_pos & ~positif).sum())
    faux_positifs = int((pred_pos & ~positif).sum())
    sensibilite = vrais_positifs / max(1, vrais_positifs + faux_negatifs)
    specificite = vrais_negatifs / max(1, vrais_negatifs + faux_positifs)
    exactitude = float((predits == vrais).float().mean()) if vrais.numel() else 0.0
    mauvaise = vrais == 2
    rappel_pq = int(((predits == 2) & mauvaise).sum()) / max(1, int(mauvaise.sum()))
    return {
        "sensibilite": sensibilite,
        "specificite": specificite,
        "exactitude": exactitude,
        "nombre": int(vrais.numel()),
        "rappel_pq": rappel_pq,
    }


def evaluer(reseau: nn.Module, chargeur: DataLoader, classes: int, perte: nn.Module | None = None):
    reseau.eval()
    vrais = []
    predits = []
    total = 0.0
    nombre = 0
    with torch.no_grad():
        for images, labels in chargeur:
            images = images.to(base.APPAREIL, non_blocking=True)
            labels = labels.to(base.APPAREIL, non_blocking=True).long()
            with contexte_precision():
                logits = reseau(images)
                if perte is not None:
                    total += float(perte(logits, labels)) * int(labels.numel())
                    nombre += int(labels.numel())
            vrais.append(labels.cpu())
            predits.append(logits.argmax(dim=1).cpu())
    mesures = scores_jeu(torch.cat(vrais), torch.cat(predits), classes)
    return mesures, (total / nombre if nombre else 0.0)


def part_pq(reseau: nn.Module, chargeur: DataLoader) -> dict:
    """Ce que le reseau binaire repond sur des Poor Quality jamais appris."""
    reseau.eval()
    predits = []
    with torch.no_grad():
        for images, _labels in chargeur:
            images = images.to(base.APPAREIL, non_blocking=True)
            with contexte_precision():
                predits.append(reseau(images).argmax(dim=1).cpu())
    if not predits:
        return {"nombre": 0, "part_anormale": 0.0, "part_saine": 0.0}
    tout = torch.cat(predits)
    return {
        "nombre": int(tout.numel()),
        "part_anormale": float((tout == 1).float().mean()),
        "part_saine": float((tout == 0).float().mean()),
    }


def fabriquer(classifieur: str, classes: int) -> nn.Module:
    if classifieur == "resnet18":
        return resnet18_binaire(classes=classes)
    return LightCNN(classes=classes)


def lot_lightcnn(classes: int, perte: nn.Module) -> int:
    if base.APPAREIL.type != "cuda":
        return base.LOT
    for lot in (32, 16, 8, 4):
        reseau = LightCNN(classes=classes).to(base.APPAREIL)
        optimiseur = torch.optim.Adam(reseau.parameters(), lr=1e-3)
        try:
            images = torch.randn(lot, 3, TAILLE, TAILLE, device=base.APPAREIL)
            labels = torch.randint(0, classes, (lot,), device=base.APPAREIL)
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


def chemin_modele(etude: int, feature: str, classifieur: str) -> Path:
    return base.SORTIE / "modeles" / f"etude{etude}_{feature}_{classifieur}.pt"


def chemin_reprise(etude: int, feature: str, classifieur: str) -> Path:
    return base.SORTIE / "modeles" / f"etude{etude}_{feature}_{classifieur}_reprise.pt"


def chargeur(images, labels, indices, melange: bool) -> DataLoader:
    return DataLoader(
        ImagesMemoire(images, labels, indices),
        batch_size=base.LOT,
        shuffle=melange,
        num_workers=0,
        drop_last=melange,
        pin_memory=base.APPAREIL.type == "cuda",
        generator=torch.Generator().manual_seed(GRAINE) if melange else None,
    )


def entrainer(etude: int, feature: str, classifieur: str, classes: int, lignes, images, groupes) -> dict:
    debut = base.maintenant()
    chrono = __import__("time").perf_counter()
    fiche = {
        "nom": f"etude{etude}_{feature}_{classifieur}",
        "etude": etude,
        "feature": feature,
        "classifieur": classifieur,
        "classes": classes,
        "statut": "started",
        "appareil": str(base.APPAREIL),
        "lot": base.LOT,
        "precision": "32",
        "debut": debut,
        "fin": None,
        "duree_s": None,
        "apprentissage": len(groupes["apprentissage"]),
        "validation": len(groupes["validation"]),
        "epoques_faites": 0,
        "erreur": None,
    }
    labels = [ligne["label"] for ligne in lignes]
    labels_train = [labels[i] for i in groupes["apprentissage"]]
    reseau = fabriquer(classifieur, classes).to(base.APPAREIL)
    poids = poids_classes(labels_train, classes=classes).to(base.APPAREIL)
    perte = nn.CrossEntropyLoss(weight=poids)
    optimiseur = torch.optim.Adam(reseau.parameters(), lr=1e-3)
    scaler = creer_scaler()
    meilleure_perte = float("inf")
    patience = 0
    meilleur_etat = None
    meilleure_epoque = 0
    depart = 1
    reprise_chemin = chemin_reprise(etude, feature, classifieur)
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
        log(f"etude{etude} {classifieur} {feature} reprise a l'epoque {depart}")
    prefixe = f"etude{etude} {classifieur} {feature}"
    try:
        for epoque in range(depart, EPOQUES + 1):
            reseau.train()
            for lot_images, lot_labels in chargeur(images, labels, groupes["apprentissage"], True):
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
            mesures, cout_validation = evaluer(
                reseau, chargeur(images, labels, groupes["validation"], False), classes, perte
            )
            fiche["epoques_faites"] = epoque
            log(
                f"{prefixe} epoque {epoque}  perte {cout_validation:.4f}  "
                f"SE {mesures['sensibilite']:.3f}  SP {mesures['specificite']:.3f}  "
                f"acc {mesures['exactitude']:.3f}"
            )
            if cout_validation < meilleure_perte - 1e-4:
                meilleure_perte = cout_validation
                patience = 0
                meilleure_epoque = epoque
                meilleur_etat = {cle: valeur.detach().cpu().clone() for cle, valeur in reseau.state_dict().items()}
                deposer(meilleur_etat, meilleure_epoque, etude, feature, classifieur)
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
                log(f"{prefixe} arret anticipe a l'epoque {epoque}")
                break
        if meilleur_etat is None:
            raise RuntimeError("aucun etat sauvegarde")
        reseau.load_state_dict(meilleur_etat)
        reseau.to(base.APPAREIL)
        noms = ("test", "inter", "intra")
        for nom in noms:
            mesures, _ = evaluer(reseau, chargeur(images, labels, groupes[nom], False), classes)
            fiche[nom] = mesures_utiles(mesures)
            if "rappel_pq" in mesures:
                fiche[nom]["rappel_pq"] = round(float(mesures["rappel_pq"]), 4)
            suite = ""
            if "rappel_pq" in mesures:
                suite = f"  rappel_pq {mesures['rappel_pq']:.3f}"
            log(
                f"{prefixe} {nom}  SE {mesures['sensibilite']:.3f}  "
                f"SP {mesures['specificite']:.3f}  acc {mesures['exactitude']:.3f}{suite}"
            )
        if groupes["pq"]:
            detail = part_pq(reseau, chargeur(images, labels, groupes["pq"], False))
            fiche["pq"] = {
                "nombre": detail["nombre"],
                "part_anormale": round(detail["part_anormale"], 4),
                "part_saine": round(detail["part_saine"], 4),
            }
            log(
                f"{prefixe} pq  n {detail['nombre']}  "
                f"predit_anormal {detail['part_anormale']:.3f}  "
                f"predit_sain {detail['part_saine']:.3f}"
            )
        deposer(meilleur_etat, meilleure_epoque, etude, feature, classifieur)
        fiche["statut"] = "finished"
        fiche["meilleure_epoque"] = meilleure_epoque
        fiche["poids"] = str(chemin_modele(etude, feature, classifieur))
    except Exception as exc:
        fiche["statut"] = "failed"
        fiche["erreur"] = str(exc)
        log(f"{prefixe} echec {exc}")
        log(traceback.format_exc())
    fiche["fin"] = base.maintenant()
    fiche["duree_s"] = round(__import__("time").perf_counter() - chrono, 1)
    return fiche


def deposer(etat: dict, epoque: int, etude: int, feature: str, classifieur: str) -> None:
    dossier = base.SORTIE / "modeles"
    dossier.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"etat": etat, "epoque": epoque, "feature": feature, "classifieur": classifieur, "etude": etude},
        chemin_modele(etude, feature, classifieur),
    )


def journal_separe(etude: int) -> None:
    base.JOURNAL = base.SORTIE / f"journal_etude{etude}.txt"
    base.SUIVI = base.SORTIE / f"suivi_etude{etude}.json"


def main() -> None:
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument("--etude", type=int, choices=(2, 3), required=True)
    analyseur.add_argument("--classifieur", choices=("resnet18", "lightcnn", "tous"), default="tous")
    analyseur.add_argument("--donnees", default=None)
    analyseur.add_argument("--sortie", default=None)
    analyseur.add_argument("--precision", choices=("32", "mixte"), default="32")
    analyseur.add_argument("--compter", action="store_true")
    arguments = analyseur.parse_args()

    regler_chemins(resoudre_sortie(arguments.sortie))
    journal_separe(arguments.etude)
    dossier = resoudre_donnees(arguments.donnees)
    etude_2022.BASE = dossier
    if not arguments.compter:
        regler_appareil(arguments.precision)

    lignes = indexer_tout()
    index = decouper(lignes, arguments.etude)
    classes = 3 if arguments.etude == 3 else 2
    pq = sum(ligne["label"] == 2 for ligne in lignes)
    log(
        f"etude {arguments.etude}  plateforme {plateforme()}  appareil {base.APPAREIL}  "
        f"classes {classes}  poor quality {pq}"
    )
    log(
        f"apprentissage {len(index['apprentissage'])}  validation {len(index['validation'])}  "
        f"inter {len(index['inter'])}  intra {len(index['intra'])}  "
        f"test {len(index['test'])}  pq {len(index['pq'])}"
    )
    if arguments.etude == 2 and not (1300 <= len(index["apprentissage"]) <= 1750):
        raise SystemExit(f"effectif inattendu {len(index['apprentissage'])}")
    if arguments.compter:
        return

    classifieurs = ("resnet18", "lightcnn") if arguments.classifieur == "tous" else (arguments.classifieur,)
    if "lightcnn" in classifieurs:
        labels_train = [lignes[i]["label"] for i in index["apprentissage"]]
        poids = poids_classes(labels_train, classes=classes)
        base.LOT = lot_lightcnn(classes, nn.CrossEntropyLoss(weight=poids.to(base.APPAREIL)))
        log(f"lot {base.LOT}")
    else:
        base.LOT = 32 if base.APPAREIL.type == "cuda" else base.LOT

    suivi = {"etude": arguments.etude, "runs": []}
    if base.SUIVI.exists():
        suivi = __import__("json").loads(base.SUIVI.read_text(encoding="utf-8"))
    finis = {
        (run.get("feature"), run.get("classifieur"))
        for run in suivi.get("runs", [])
        if run.get("statut") == "finished" and run.get("etude") == arguments.etude
    }
    ecrire_json(base.SUIVI, suivi)
    for feature in FEATURES:
        a_faire = [nom for nom in classifieurs if (feature, nom) not in finis]
        if not a_faire:
            log(f"etude {arguments.etude} {feature} deja termine")
            continue
        log(f"etude {arguments.etude} lecture du cache {feature}")
        images = charger_images(feature, lignes)
        for nom in a_faire:
            log(f"debut etude {arguments.etude} {nom} {feature}")
            fiche = entrainer(arguments.etude, feature, nom, classes, lignes, images, index)
            suivi["runs"] = [
                run
                for run in suivi["runs"]
                if not (
                    run.get("feature") == feature
                    and run.get("classifieur") == nom
                    and run.get("etude") == arguments.etude
                )
            ]
            suivi["runs"].append(fiche)
            ecrire_json(base.SUIVI, suivi)
            log(
                f"fin etude {arguments.etude} {nom} {feature} statut {fiche['statut']} "
                f"duree_s {fiche['duree_s']} poids {fiche.get('poids')}"
            )
            if fiche["statut"] != "finished":
                sys.exit(1)
        del images
        if base.APPAREIL.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
