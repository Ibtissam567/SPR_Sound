# -----------------------------------------------------------------------------
# PRDA ENSEM (Lorraine INP) - Classification des bruits respiratoires pediatriques
# Base : SPRSound / BioCAS 2022 (SJTU-YONGFU-RESEARCH-GRP)
# Fichier : etude1_resnet.py
# Auteure : Ibtissam EDDADSI - ENSEM Nancy, ISN Systemes Autonomes, 2026-2027
# -----------------------------------------------------------------------------
"""Etude 1, enregistrements 2022, trois ResNet18 a la suite.

Poor Quality est retire de l'entrainement et du test, avec la meme regle
que etude_2022.categorie. Pas de LightCNN. 20 epoques au plus, arret si la
perte de validation ne baisse plus pendant 10 epoques.

Le script choisit le GPU CUDA quand il existe, sinon le processeur.
La precision reste 32 bits. --precision mixte active la precision mixte
sur GPU seulement.

Colab, apres avoir monte Drive et place BioCAS2022
(train2022_wav, train2022_json, test2022_wav, test2022_json) :

    from google.colab import drive
    drive.mount("/content/drive")
    !python code/etude1_resnet.py --donnees "/content/drive/MyDrive/SPRSound/BioCAS2022" --sortie "/content/drive/MyDrive/prda-etude1"

Ne pas reinstaller torch depuis requirements.txt : cette ligne est la
version CPU et elle masquerait le GPU de Colab.

Kaggle : ajoutez le dossier 2022 comme jeu de donnees, activez Internet
et le GPU, puis lancez :

    !python code/etude1_resnet.py --sortie /kaggle/working/etude1

Les modeles et le fichier suivi.json sont ecrits dans le dossier de sortie.
Une reprise reprend un modele deja termine et une epoque interrompue.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import wave
import zipfile
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import etude_2022
from donnees_2022 import repartir_patients
from etude_2022 import categorie, fichiers_json, lire_nom, wav_du_json
from metriques import scores_binaire
from modele_resnet import poids_classes, resnet18_binaire

torch.set_num_threads(4)

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "donnees" / "etude1"
CACHE = SORTIE / "cache"
JOURNAL = SORTIE / "journal.txt"
SUIVI = SORTIE / "suivi.json"
FREQUENCE = 8000
FENETRE = 160
PAS = 80
N_FFT = 256
N_MEL = 128
TAILLE = 224
EPOQUES = 20
PATIENCE = 10
GRAINE = 2022
FEATURES = ("stft", "mel", "wav2vec")
APPAREIL = torch.device("cpu")
LOT = 8
MIXTE = False


def maintenant() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def log(message: str) -> None:
    print(message, flush=True)
    SORTIE.mkdir(parents=True, exist_ok=True)
    with JOURNAL.open("a", encoding="utf-8") as fichier:
        fichier.write(message + "\n")


def ecrire_json(chemin: Path, contenu: dict) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temporaire = chemin.with_suffix(".tmp")
    temporaire.write_text(json.dumps(contenu, indent=2), encoding="utf-8")
    temporaire.replace(chemin)


def plateforme() -> str:
    if Path("/kaggle/working").is_dir():
        return "kaggle"
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return "local"
    return "colab"


def regler_chemins(sortie: Path) -> None:
    global SORTIE, CACHE, JOURNAL, SUIVI
    SORTIE = sortie
    CACHE = sortie / "cache"
    JOURNAL = sortie / "journal.txt"
    SUIVI = sortie / "suivi.json"
    SORTIE.mkdir(parents=True, exist_ok=True)


def est_base(chemin: Path) -> bool:
    return (
        (chemin / "train2022_wav").is_dir()
        and (chemin / "train2022_json").is_dir()
        and (chemin / "test2022_wav").is_dir()
        and (chemin / "test2022_json").is_dir()
    )


def chercher_base(racine: Path, profondeur: int) -> Path | None:
    if not racine.exists():
        return None
    if est_base(racine):
        return racine
    if profondeur <= 0 or not racine.is_dir():
        return None
    try:
        enfants = list(racine.iterdir())
    except OSError:
        return None
    for enfant in enfants:
        if enfant.is_dir():
            trouve = chercher_base(enfant, profondeur - 1)
            if trouve is not None:
                return trouve
    return None


def extraire_zip(chemin: Path) -> Path:
    if plateforme() == "kaggle":
        dest = Path("/kaggle/working/BioCAS2022")
    elif plateforme() == "colab":
        dest = Path("/content/BioCAS2022")
    else:
        dest = chemin.with_suffix("")
    deja = chercher_base(dest, 3) if dest.exists() else None
    if deja is not None:
        return deja
    dest.mkdir(parents=True, exist_ok=True)
    log(f"extraction {chemin}")
    with zipfile.ZipFile(chemin) as archive:
        archive.extractall(dest)
    trouve = chercher_base(dest, 3)
    if trouve is None:
        raise SystemExit(f"le zip ne contient pas le dossier BioCAS2022 : {chemin}")
    return trouve


def resoudre_donnees(argument: str | None) -> Path:
    if argument:
        chemin = Path(argument).expanduser()
        if chemin.suffix.lower() == ".zip":
            return extraire_zip(chemin)
        if est_base(chemin):
            return chemin
        trouve = chercher_base(chemin, 3)
        if trouve is not None:
            return trouve
        raise SystemExit(
            "dossier 2022 introuvable. Il faut train2022_wav, train2022_json, "
            f"test2022_wav et test2022_json dans {chemin}"
        )
    candidats = []
    if os.environ.get("SPRSOUND_2022"):
        candidats.append(Path(os.environ["SPRSOUND_2022"]))
    candidats.extend(
        [
            Path("/kaggle/input"),
            Path("/content/drive/MyDrive/SPRSound/BioCAS2022"),
            Path("/content/drive/MyDrive/BioCAS2022"),
            Path("/content/BioCAS2022"),
            Path("/content/drive/MyDrive/SPRSound-main/SPRSound-main/BioCAS2022"),
        ]
    )
    if plateforme() == "local":
        candidats.append(
            RACINE / "donnees" / "BioCAS2022"
        )
    for candidat in candidats:
        if est_base(candidat):
            return candidat
        if candidat.is_dir() and candidat.name == "input":
            trouve = chercher_base(candidat, 4)
            if trouve is not None:
                return trouve
    raise SystemExit(
        "donnees 2022 introuvables. Sur Colab, passez --donnees vers le dossier "
        "BioCAS2022 de Drive. Sur Kaggle, ajoutez ce dossier comme jeu de donnees."
    )


def resoudre_sortie(argument: str | None) -> Path:
    if argument:
        return Path(argument).expanduser()
    if os.environ.get("PRDA_SORTIE"):
        return Path(os.environ["PRDA_SORTIE"])
    nom = plateforme()
    if nom == "kaggle":
        return Path("/kaggle/working/etude1")
    if nom == "colab":
        drive = Path("/content/drive/MyDrive")
        if drive.is_dir():
            return drive / "prda-etude1"
        return Path("/content/prda-etude1")
    return RACINE / "donnees" / "etude1"


def regler_appareil(precision: str) -> None:
    global APPAREIL, LOT, MIXTE
    if torch.cuda.is_available():
        APPAREIL = torch.device("cuda")
        LOT = 32
        MIXTE = precision == "mixte"
        torch.backends.cudnn.benchmark = True
    else:
        APPAREIL = torch.device("cpu")
        LOT = 8
        MIXTE = False
        if precision == "mixte":
            log("precision mixte ignoree : elle demande un GPU CUDA")
    if plateforme() != "local" and APPAREIL.type != "cuda":
        log("pas de GPU visible. Sur Colab ou Kaggle, activez le GPU dans les reglages.")


def lire_signal(chemin: str) -> torch.Tensor:
    with wave.open(chemin, "rb") as audio:
        frequence = audio.getframerate()
        canaux = audio.getnchannels()
        largeur = audio.getsampwidth()
        brut = audio.readframes(audio.getnframes())
    if largeur == 2:
        echantillons = np.frombuffer(brut, dtype="<i2").astype(np.float32) / 32768.0
    elif largeur == 4:
        echantillons = np.frombuffer(brut, dtype="<i4").astype(np.float32) / 2147483648.0
    elif largeur == 1:
        echantillons = (np.frombuffer(brut, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"largeur {largeur} dans {chemin}")
    if canaux > 1:
        echantillons = echantillons.reshape(-1, canaux).mean(axis=1)
    signal = torch.from_numpy(np.ascontiguousarray(echantillons))
    if frequence != FREQUENCE:
        nouveau = max(1, int(round(signal.numel() * FREQUENCE / frequence)))
        signal = torch.nn.functional.interpolate(
            signal.view(1, 1, -1), size=nouveau, mode="linear", align_corners=False
        ).view(-1)
    if signal.numel() < FENETRE:
        signal = torch.nn.functional.pad(signal, (0, FENETRE - signal.numel()))
    return signal


def vers_image(carte: torch.Tensor) -> torch.Tensor:
    bas = torch.quantile(carte.float(), 0.05)
    haut = torch.quantile(carte.float(), 0.95)
    image = ((carte.float() - bas) / (haut - bas).clamp_min(1e-6)).clamp(0, 1)
    image = torch.nn.functional.interpolate(
        image.view(1, 1, *image.shape[-2:]),
        size=(TAILLE, TAILLE),
        mode="bilinear",
        align_corners=False,
    )
    image = image.squeeze(0).repeat(3, 1, 1)
    moyenne = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    ecart = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (image - moyenne) / ecart


def spectrogramme_stft(signal: torch.Tensor) -> torch.Tensor:
    transformee = torch.stft(
        signal,
        n_fft=N_FFT,
        hop_length=PAS,
        win_length=FENETRE,
        window=torch.hann_window(FENETRE),
        return_complex=True,
    )
    puissance = transformee.abs().square()
    return vers_image(10.0 * torch.log10(puissance.clamp_min(1e-10)))


def fabrique_mel():
    import torchaudio

    return torchaudio.transforms.MelSpectrogram(
        sample_rate=FREQUENCE,
        n_fft=N_FFT,
        win_length=FENETRE,
        hop_length=PAS,
        n_mels=N_MEL,
        f_min=0.0,
        f_max=FREQUENCE / 2,
        window_fn=torch.hann_window,
        power=2.0,
        center=True,
    )


def indexer() -> tuple[list[dict], int]:
    lignes = []
    exclus = 0
    for groupe, chemin in fichiers_json():
        contenu = json.loads(chemin.read_text(encoding="utf-8"))
        etiquette = str(contenu.get("record_annotation", ""))
        famille = categorie(etiquette)
        if famille != "sain" and famille != "anormal":
            exclus += 1
            continue
        audio = wav_du_json(groupe, chemin.stem)
        if not audio.exists():
            continue
        info = lire_nom(chemin.stem)
        lignes.append(
            {
                "groupe": groupe,
                "patient": info["patient"],
                "audio": str(audio),
                "stem": chemin.stem,
                "label": 0 if famille == "sain" else 1,
            }
        )
    return lignes, exclus


class ImagesMemoire(Dataset):
    def __init__(self, images: torch.Tensor, labels: list[int], indices: list[int]):
        self.images = images
        self.labels = labels
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        indice = self.indices[position]
        return self.images[indice].float(), int(self.labels[indice])


def contexte_precision():
    if not MIXTE or APPAREIL.type != "cuda":
        return nullcontext()
    return torch.amp.autocast(device_type="cuda")


def creer_scaler():
    if not MIXTE or APPAREIL.type != "cuda":
        return None
    return torch.amp.GradScaler("cuda")


def evaluer(reseau: nn.Module, chargeur: DataLoader, perte: nn.Module | None = None) -> tuple[dict, float]:
    reseau.eval()
    vrais = []
    predits = []
    total = 0.0
    nombre = 0
    with torch.no_grad():
        for images, labels in chargeur:
            images = images.to(APPAREIL, non_blocking=True)
            labels = labels.to(APPAREIL, non_blocking=True).long()
            with contexte_precision():
                logits = reseau(images)
                if perte is not None:
                    total += float(perte(logits, labels)) * int(labels.numel())
                    nombre += int(labels.numel())
            vrais.append(labels.cpu())
            predits.append(logits.argmax(dim=1).cpu())
    mesures = scores_binaire(torch.cat(vrais), torch.cat(predits))
    return mesures, (total / nombre if nombre else 0.0)


def mesures_utiles(mesures: dict) -> dict:
    return {
        "sensibilite": round(float(mesures["sensibilite"]), 4),
        "specificite": round(float(mesures["specificite"]), 4),
        "exactitude": round(float(mesures["exactitude"]), 4),
        "nombre": int(mesures["nombre"]),
    }


def calculer_image(feature: str, signal: torch.Tensor, mel, wav2vec) -> torch.Tensor:
    if feature == "stft":
        return spectrogramme_stft(signal)
    if feature == "mel":
        puissance = mel(signal.unsqueeze(0)).squeeze(0)
        return vers_image(10.0 * torch.log10(puissance.clamp_min(1e-10)))
    import torchaudio

    signal_16k = torchaudio.functional.resample(signal, FREQUENCE, 16000)
    entree = wav2vec["processeur"](signal_16k.numpy(), sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        cache = wav2vec["modele"](entree.input_values.to(APPAREIL))
        carte = cache.last_hidden_state.squeeze(0).transpose(0, 1).contiguous().cpu()
    return vers_image(carte)


def preparer_wav2vec():
    try:
        from transformers import Wav2Vec2Model, Wav2Vec2Processor
    except ImportError:
        import subprocess

        log("installation de transformers pour Wav2vec")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "transformers"])
        from transformers import Wav2Vec2Model, Wav2Vec2Processor
    log("chargement de facebook/wav2vec2-base")
    processeur = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
    modele = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
    modele.eval()
    modele.to(APPAREIL)
    for parametre in modele.parameters():
        parametre.requires_grad_(False)
    return {"processeur": processeur, "modele": modele}


def construire_images(feature: str, lignes: list[dict]) -> torch.Tensor:
    dossier = CACHE / feature
    dossier.mkdir(parents=True, exist_ok=True)
    mel = fabrique_mel() if feature == "mel" else None
    wav2vec = preparer_wav2vec() if feature == "wav2vec" else None
    pile = torch.empty(len(lignes), 3, TAILLE, TAILLE, dtype=torch.float16)
    for indice, ligne in enumerate(lignes):
        chemin = dossier / f"{ligne['stem']}.pt"
        if chemin.exists():
            pile[indice] = torch.load(chemin, weights_only=True)
        else:
            image = calculer_image(feature, lire_signal(ligne["audio"]), mel, wav2vec)
            tensor = image.half().contiguous()
            torch.save(tensor, chemin)
            pile[indice] = tensor
        if indice % 250 == 0:
            log(f"cache {feature} {indice + 1}/{len(lignes)}")
    if wav2vec is not None:
        del wav2vec
        if APPAREIL.type == "cuda":
            torch.cuda.empty_cache()
    log(f"cache {feature} pret {len(lignes)}")
    return pile


def chemin_reprise(feature: str) -> Path:
    return SORTIE / "modeles" / f"etude1_{feature}_reprise.pt"


def chemin_modele(feature: str) -> Path:
    return SORTIE / "modeles" / f"etude1_{feature}_resnet18.pt"


def deposer_poids(etat: dict, epoque: int, feature: str) -> None:
    dossier = SORTIE / "modeles"
    dossier.mkdir(parents=True, exist_ok=True)
    torch.save({"etat": etat, "epoque": epoque, "feature": feature}, chemin_modele(feature))
    local = RACINE / "modeles"
    if local.resolve() != dossier.resolve():
        local.mkdir(parents=True, exist_ok=True)
        torch.save({"etat": etat, "epoque": epoque, "feature": feature}, local / f"etude1_{feature}_resnet18.pt")


def charger_reprise(chemin: Path, reseau: nn.Module, optimiseur: torch.optim.Optimizer) -> dict | None:
    if not chemin.exists():
        return None
    reprise = torch.load(chemin, map_location="cpu", weights_only=False)
    reseau.load_state_dict(reprise["etat"])
    reseau.to(APPAREIL)
    optimiseur.load_state_dict(reprise["optimiseur"])
    for etat in optimiseur.state.values():
        for cle, valeur in etat.items():
            if torch.is_tensor(valeur):
                etat[cle] = valeur.to(APPAREIL)
    return reprise


def sauver_reprise(feature: str, reseau, optimiseur, epoque, meilleure_perte, patience, meilleur_etat, meilleure_epoque) -> None:
    chemin_reprise(feature).parent.mkdir(parents=True, exist_ok=True)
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
        chemin_reprise(feature),
    )


def entrainer_une(feature: str, lignes: list[dict], images: torch.Tensor, groupes: dict[str, list[int]]) -> dict:
    debut = maintenant()
    chrono = __import__("time").perf_counter()
    fiche = {
        "nom": f"{feature}_resnet18",
        "feature": feature,
        "classifieur": "resnet18",
        "statut": "started",
        "appareil": str(APPAREIL),
        "lot": LOT,
        "precision": "mixte" if MIXTE else "32",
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
        batch_size=LOT,
        shuffle=True,
        num_workers=0,
        drop_last=True,
        pin_memory=APPAREIL.type == "cuda",
        generator=torch.Generator().manual_seed(GRAINE),
    )
    chargeur_validation = DataLoader(
        ImagesMemoire(images, labels, groupes["validation"]),
        batch_size=LOT,
        shuffle=False,
        num_workers=0,
        pin_memory=APPAREIL.type == "cuda",
    )
    reseau = resnet18_binaire(pretrained=True).to(APPAREIL)
    poids = poids_classes([labels[i] for i in groupes["apprentissage"]]).to(APPAREIL)
    perte = nn.CrossEntropyLoss(weight=poids)
    optimiseur = torch.optim.Adam(reseau.parameters(), lr=1e-3)
    scaler = creer_scaler()
    meilleure_perte = float("inf")
    patience = 0
    meilleur_etat = None
    meilleure_epoque = 0
    depart = 1
    reprise = charger_reprise(chemin_reprise(feature), reseau, optimiseur)
    if reprise is not None:
        depart = int(reprise["epoque"]) + 1
        meilleure_perte = float(reprise["meilleure_perte"])
        patience = int(reprise["patience"])
        meilleur_etat = reprise["meilleur_etat"]
        meilleure_epoque = int(reprise["meilleure_epoque"])
        log(f"{feature} reprise a l'epoque {depart}")
    try:
        for epoque in range(depart, EPOQUES + 1):
            reseau.train()
            for lot_images, lot_labels in chargeur_train:
                lot_images = lot_images.to(APPAREIL, non_blocking=True)
                lot_labels = lot_labels.to(APPAREIL, non_blocking=True).long()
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
                f"{feature} epoque {epoque}  perte {cout_validation:.4f}  "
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
            sauver_reprise(
                feature, reseau, optimiseur, epoque, meilleure_perte, patience, meilleur_etat, meilleure_epoque
            )
            if patience >= PATIENCE:
                log(f"{feature} arret anticipe a l'epoque {epoque}")
                break
        if meilleur_etat is None:
            raise RuntimeError("aucun etat sauvegarde")
        reseau.load_state_dict(meilleur_etat)
        reseau.to(APPAREIL)
        tests = {
            "test": DataLoader(
                ImagesMemoire(images, labels, groupes["test"]),
                batch_size=LOT,
                shuffle=False,
                pin_memory=APPAREIL.type == "cuda",
            ),
            "inter": DataLoader(
                ImagesMemoire(images, labels, groupes["inter"]),
                batch_size=LOT,
                shuffle=False,
                pin_memory=APPAREIL.type == "cuda",
            ),
            "intra": DataLoader(
                ImagesMemoire(images, labels, groupes["intra"]),
                batch_size=LOT,
                shuffle=False,
                pin_memory=APPAREIL.type == "cuda",
            ),
        }
        for nom, chargeur in tests.items():
            mesures, _ = evaluer(reseau, chargeur)
            fiche[nom] = mesures_utiles(mesures)
            log(
                f"{feature} {nom}  SE {mesures['sensibilite']:.3f}  "
                f"SP {mesures['specificite']:.3f}  acc {mesures['exactitude']:.3f}"
            )
        deposer_poids(meilleur_etat, meilleure_epoque, feature)
        fiche["statut"] = "finished"
        fiche["meilleure_epoque"] = meilleure_epoque
        fiche["poids"] = str(chemin_modele(feature))
    except Exception as exc:
        fiche["statut"] = "failed"
        fiche["erreur"] = str(exc)
        log(f"{feature} echec {exc}")
        log(traceback.format_exc())
    fiche["fin"] = maintenant()
    fiche["duree_s"] = round(__import__("time").perf_counter() - chrono, 1)
    return fiche


def lire_suivi() -> dict:
    if SUIVI.exists():
        return json.loads(SUIVI.read_text(encoding="utf-8"))
    return {"etude": 1, "lightcnn": "non lance", "runs": []}


def main() -> None:
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument("--donnees", default=None, help="dossier BioCAS2022 ou zip")
    analyseur.add_argument("--sortie", default=None, help="dossier des modeles et des scores")
    analyseur.add_argument("--precision", choices=("32", "mixte"), default="32")
    analyseur.add_argument("--compter", action="store_true")
    analyseur.add_argument("--neuf", action="store_true", help="ignore une sauvegarde deja commencee")
    arguments = analyseur.parse_args()

    regler_chemins(resoudre_sortie(arguments.sortie))
    base = resoudre_donnees(arguments.donnees)
    etude_2022.BASE = base
    regler_appareil(arguments.precision)
    if arguments.neuf:
        for feature in FEATURES:
            reprise = chemin_reprise(feature)
            if reprise.exists():
                reprise.unlink()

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
    log(
        f"plateforme {plateforme()}  appareil {APPAREIL}  lot {LOT}  "
        f"donnees {base}  sortie {SORTIE}"
    )
    log(
        f"poor quality exclus {exclus}  "
        f"apprentissage {len(index['apprentissage'])}  "
        f"validation {len(index['validation'])}  "
        f"inter {len(index['inter'])}  intra {len(index['intra'])}"
    )
    if not (1300 <= len(index["apprentissage"]) <= 1750):
        raise SystemExit(f"effectif inattendu {len(index['apprentissage'])}")
    if arguments.compter:
        return

    suivi = {"etude": 1, "lightcnn": "non lance", "runs": []} if arguments.neuf else lire_suivi()
    suivi["plateforme"] = plateforme()
    suivi["appareil"] = str(APPAREIL)
    suivi["precision"] = "mixte" if MIXTE else "32"
    suivi["epoques_max"] = EPOQUES
    finis = set()
    if not arguments.neuf:
        finis = {run["feature"] for run in suivi.get("runs", []) if run.get("statut") == "finished"}
    else:
        suivi["runs"] = []
    ecrire_json(SUIVI, suivi)
    for feature in FEATURES:
        if feature in finis:
            log(f"{feature} deja termine, reprise ignoree")
            continue
        log(f"debut {feature} + resnet18")
        images = construire_images(feature, lignes)
        fiche = entrainer_une(feature, lignes, images, index)
        suivi["runs"] = [run for run in suivi["runs"] if run.get("feature") != feature]
        suivi["runs"].append(fiche)
        ecrire_json(SUIVI, suivi)
        del images
        log(f"fin {feature} statut {fiche['statut']} duree_s {fiche['duree_s']} poids {fiche.get('poids')}")


if __name__ == "__main__":
    main()
