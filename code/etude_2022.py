# -----------------------------------------------------------------------------
# PRDA ENSEM (Lorraine INP) - Classification des bruits respiratoires pediatriques
# Base : SPRSound / BioCAS 2022 (SJTU-YONGFU-RESEARCH-GRP)
# Fichier : etude_2022.py
# Auteure : Ibtissam EDDADSI - ENSEM Nancy, ISN Systemes Autonomes, 2026-2027
# -----------------------------------------------------------------------------
"""Etude descriptive de SPRSound, annee 2022 seulement.

Le script ne classe pas les sons par un modele. Il lit l'etiquette
ecrite par les medecins dans chaque JSON, puis compte.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import wave
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(
    os.environ.get(
        "SPRSOUND_2022",
        str(Path(__file__).resolve().parents[1] / "donnees" / "BioCAS2022"),
    )
)
SORTIE = Path(__file__).resolve().parents[1] / "donnees" / "resultats_2022"

SITES = {
    "p1": "posterieur gauche",
    "p2": "lateral gauche",
    "p3": "posterieur droit",
    "p4": "lateral droit",
}
ANORMAUX = {"CAS", "DAS", "CAS & DAS"}
ORDRE_FICHIER = ["Normal", "CAS", "DAS", "CAS & DAS", "Poor Quality"]
ORDRE_EVENEMENT = [
    "Normal",
    "Fine Crackle",
    "Wheeze",
    "Coarse Crackle",
    "Rhonchi",
    "Wheeze+Crackle",
    "Stridor",
]


def categorie(etiquette: str) -> str:
    if etiquette == "Normal":
        return "sain"
    if etiquette in ANORMAUX:
        return "anormal"
    if etiquette == "Poor Quality":
        return "mauvaise qualite"
    return "autre"


def lire_nom(stem: str) -> dict:
    patient, age, sexe, site, prise = stem.split("_")
    return {
        "patient": patient,
        "age": float(age),
        "age_ans": int(float(age)),
        "sexe": "garcon" if sexe == "0" else "fille" if sexe == "1" else sexe,
        "sexe_code": sexe,
        "site": site,
        "prise": prise,
    }


def duree_et_frequence(chemin: Path) -> tuple[float | None, int | None]:
    try:
        with wave.open(str(chemin), "rb") as audio:
            frames = audio.getnframes()
            rate = audio.getframerate()
            if rate <= 0:
                return None, rate
            return frames / rate, rate
    except wave.Error:
        return None, None


def fichiers_json() -> list[tuple[str, Path]]:
    paires = [("train", BASE / "train2022_json")]
    paires.append(("inter", BASE / "test2022_json" / "inter_test_json"))
    paires.append(("intra", BASE / "test2022_json" / "intra_test_json"))
    trouves = []
    for groupe, dossier in paires:
        for chemin in sorted(dossier.glob("*.json")):
            trouves.append((groupe, chemin))
    return trouves


def wav_du_json(groupe: str, stem: str) -> Path:
    dossier = "train2022_wav" if groupe == "train" else "test2022_wav"
    return BASE / dossier / f"{stem}.wav"


def arrondi(valeur: float, chiffres: int = 1) -> float:
    return round(valeur, chiffres)


def pourcent(nombre: int, total: int) -> float:
    if total == 0:
        return 0.0
    return arrondi(100 * nombre / total, 1)


def ligne_comptage(compteur: Counter, total: int, ordre: list[str]) -> list[dict]:
    cles = list(ordre)
    for cle in compteur:
        if cle not in cles:
            cles.append(cle)
    return [
        {"etiquette": cle, "nombre": compteur[cle], "pourcentage": pourcent(compteur[cle], total)}
        for cle in cles
        if compteur[cle] or cle in ordre
    ]


def main() -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    lignes = []
    json_sans_wav = []
    wav_sans_json = []
    etiquettes_fichier_inconnues = Counter()

    for groupe, chemin in fichiers_json():
        stem = chemin.stem
        info = lire_nom(stem)
        contenu = json.loads(chemin.read_text(encoding="utf-8"))
        etiquette = contenu.get("record_annotation", "")
        evenements = contenu.get("event_annotation", [])
        if etiquette not in ORDRE_FICHIER and etiquette != "":
            etiquettes_fichier_inconnues[etiquette] += 1
        audio = wav_du_json(groupe, stem)
        if audio.exists():
            duree, frequence = duree_et_frequence(audio)
        else:
            json_sans_wav.append(stem)
            duree, frequence = None, None
        lignes.append(
            {
                **info,
                "groupe": groupe,
                "fichier": stem,
                "etiquette": etiquette,
                "categorie": categorie(etiquette),
                "nb_evenements": len(evenements),
                "evenements": evenements,
                "duree_s": None if duree is None else round(duree, 3),
                "frequence_hz": frequence,
            }
        )

    stems = {ligne["fichier"] for ligne in lignes}
    for dossier, groupe in (("train2022_wav", "train"), ("test2022_wav", "test")):
        for audio in (BASE / dossier).glob("*.wav"):
            if audio.stem not in stems:
                wav_sans_json.append(f"{groupe}:{audio.stem}")

    patients = defaultdict(list)
    for ligne in lignes:
        patients[ligne["patient"]].append(ligne)

    incoherences = []
    for patient, prises in patients.items():
        sexes = {item["sexe_code"] for item in prises}
        ages = {item["age"] for item in prises}
        if len(sexes) > 1 or len(ages) > 1:
            incoherences.append(
                {"patient": patient, "sexes": sorted(sexes), "ages": sorted(ages)}
            )

    def bloc(selection: list[dict]) -> dict:
        total = len(selection)
        categories = Counter(item["categorie"] for item in selection)
        etiquettes = Counter(item["etiquette"] for item in selection)
        evenements = Counter()
        for item in selection:
            for evenement in item["evenements"]:
                evenements[evenement.get("type", "")] += 1
        return {
            "enregistrements": total,
            "categories": [
                {
                    "categorie": nom,
                    "nombre": categories[nom],
                    "pourcentage": pourcent(categories[nom], total),
                }
                for nom in ("sain", "anormal", "mauvaise qualite", "autre")
                if categories[nom]
            ],
            "etiquettes_fichier": ligne_comptage(etiquettes, total, ORDRE_FICHIER),
            "evenements": ligne_comptage(evenements, sum(evenements.values()), ORDRE_EVENEMENT),
            "nb_evenements": sum(evenements.values()),
        }

    groupes = {
        "train": bloc([item for item in lignes if item["groupe"] == "train"]),
        "inter": bloc([item for item in lignes if item["groupe"] == "inter"]),
        "intra": bloc([item for item in lignes if item["groupe"] == "intra"]),
        "test": bloc([item for item in lignes if item["groupe"] != "train"]),
        "total": bloc(lignes),
    }

    fiches = []
    for patient, prises in patients.items():
        age = min(item["age"] for item in prises)
        groupes_patient = sorted({item["groupe"] for item in prises})
        fiches.append(
            {
                "patient": patient,
                "age": age,
                "age_ans": int(age),
                "sexe": prises[0]["sexe"],
                "nb_audios": len(prises),
                "sites": sorted({item["site"] for item in prises}),
                "groupes": groupes_patient,
            }
        )

    par_age = []
    ages = sorted({item["age_ans"] for item in fiches})
    for age in ages:
        du_age = [item for item in fiches if item["age_ans"] == age]
        filles = sum(item["sexe"] == "fille" for item in du_age)
        garcons = sum(item["sexe"] == "garcon" for item in du_age)
        par_age.append(
            {
                "age_ans": age,
                "enfants": len(du_age),
                "filles": filles,
                "garcons": garcons,
            }
        )

    nb_prises = [item["nb_audios"] for item in fiches]
    sites = Counter(item["site"] for item in lignes)
    frequences = Counter(item["frequence_hz"] for item in lignes)
    durees = [item["duree_s"] for item in lignes if item["duree_s"] is not None]
    durees_arrondies = Counter(round(valeur, 2) for valeur in durees)

    patients_train = {item["patient"] for item in lignes if item["groupe"] == "train"}
    patients_inter = {item["patient"] for item in lignes if item["groupe"] == "inter"}
    patients_intra = {item["patient"] for item in lignes if item["groupe"] == "intra"}

    resume = {
        "enregistrements": len(lignes),
        "enfants": len(fiches),
        "filles": sum(item["sexe"] == "fille" for item in fiches),
        "garcons": sum(item["sexe"] == "garcon" for item in fiches),
        "plusieurs_audios": sum(item["nb_audios"] > 1 for item in fiches),
        "un_seul_audio": sum(item["nb_audios"] == 1 for item in fiches),
        "prises_min": min(nb_prises),
        "prises_max": max(nb_prises),
        "prises_mediane": statistics.median(nb_prises),
        "prises_moyenne": arrondi(statistics.mean(nb_prises), 2),
        "sites": [
            {
                "site": site,
                "lieu": SITES.get(site, site),
                "nombre": sites[site],
                "pourcentage": pourcent(sites[site], len(lignes)),
            }
            for site in sorted(sites)
        ],
        "par_age": par_age,
        "groupes": groupes,
        "frequences_hz": {str(cle): valeur for cle, valeur in frequences.items()},
        "duree_min_s": min(durees),
        "duree_max_s": max(durees),
        "durees_principales": [
            {"duree_s": duree, "nombre": nombre}
            for duree, nombre in durees_arrondies.most_common(6)
        ],
        "patients_train": len(patients_train),
        "patients_inter": len(patients_inter),
        "patients_intra": len(patients_intra),
        "inter_deja_dans_train": len(patients_inter & patients_train),
        "intra_deja_dans_train": len(patients_intra & patients_train),
        "intra_absents_du_train": len(patients_intra - patients_train),
        "json_sans_wav": json_sans_wav,
        "wav_sans_json": wav_sans_json,
        "incoherences_patient": incoherences,
        "exemple": next(item["fichier"] for item in lignes if item["fichier"].startswith("65101170_"))
        if any(item["fichier"].startswith("65101170_") for item in lignes)
        else lignes[0]["fichier"],
    }

    (SORTIE / "resume_2022.json").write_text(
        json.dumps(resume, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (SORTIE / "enregistrements_2022.csv").open("w", newline="", encoding="utf-8") as fichier:
        colonnes = [
            "fichier",
            "groupe",
            "patient",
            "age",
            "sexe",
            "site",
            "prise",
            "etiquette",
            "categorie",
            "nb_evenements",
            "duree_s",
            "frequence_hz",
        ]
        writer = csv.DictWriter(fichier, fieldnames=colonnes)
        writer.writeheader()
        for ligne in lignes:
            writer.writerow({cle: ligne[cle] for cle in colonnes})

    with (SORTIE / "enfants_2022.csv").open("w", newline="", encoding="utf-8") as fichier:
        colonnes = ["patient", "age", "age_ans", "sexe", "nb_audios", "sites", "groupes"]
        writer = csv.DictWriter(fichier, fieldnames=colonnes)
        writer.writeheader()
        for fiche in sorted(fiches, key=lambda item: (item["age"], item["patient"])):
            writer.writerow(
                {
                    **fiche,
                    "sites": " ".join(fiche["sites"]),
                    "groupes": " ".join(fiche["groupes"]),
                }
            )

    print(json.dumps(resume, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
