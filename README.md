<div align="center">

# 🫁 Classification des bruits respiratoires pédiatriques

### Projet de Recherche et Développement Appliqué (PRDA) — SPRSound / BioCAS 2022

**Ibtissam EDDADSI** · ENSEM Nancy (Lorraine INP) · ISN, parcours Systèmes Autonomes · 2026-2027
Encadrante : **Maya Kallas-Edelson**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18%20%7C%20LightCNN-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Wav2vec%202.0-transformers-FFD21E?logo=huggingface&logoColor=black)
![Colab](https://img.shields.io/badge/Google%20Colab-GPU%20T4-F9AB00?logo=googlecolab&logoColor=white)
![Dataset](https://img.shields.io/badge/Base-SPRSound%20BioCAS%202022-1f6feb)
![Rapports](https://img.shields.io/badge/Rapports-LaTeX-008080?logo=latex&logoColor=white)

</div>

---

## 📌 Sommaire

- [Objectif](#-objectif)
- [La base SPRSound](#-la-base-sprsound)
- [Méthode](#%EF%B8%8F-méthode)
- [Les trois études](#-les-trois-études)
- [Résultats](#-résultats)
- [Organisation du dépôt](#-organisation-du-dépôt)
- [Installation et exécution](#-installation-et-exécution)
- [Rapports](#-rapports)
- [Références](#-références)

---

## 🎯 Objectif

Reconnaître automatiquement, à partir d'un enregistrement au stéthoscope électronique, si la respiration d'un enfant est **saine** ou **anormale** (sifflements, crépitants…), et étudier ce qu'il faut faire des enregistrements de **mauvaise qualité** (*Poor Quality*).

Le projet compare **3 représentations du son** × **2 réseaux** = **6 modèles**, dans **3 études** qui ne diffèrent que par la place donnée aux enregistrements *Poor Quality*.

## 📂 La base SPRSound

> 🔗 **Base de données :** [SJTU-YONGFU-RESEARCH-GRP/SPRSound](https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound) — *SJTU Paediatric Respiratory Sound Database*, Shanghai Jiao Tong University.
> Les enregistrements ne sont **pas** inclus dans ce dépôt : voir [`donnees/README.md`](donnees/README.md).

Seule l'année **BioCAS 2022** est utilisée (étude descriptive complète dans le rapport 0) :

| Indicateur | Valeur |
|---|---|
| Enregistrements (`.wav` + `.json`) | **2 683** |
| Enfants | **292** |
| Fréquence d'échantillonnage | **8 000 Hz** (vérifiée sur les 2 683 fichiers) |
| Segments annotés (événements) | **9 089** |
| Entraînement / test officiel | 1 949 / 734 (inter 355 · intra 379) |
| Sites d'auscultation | p1 à p4 (postérieur / latéral, gauche / droite), ≈ 25 % chacun |
| Étiquettes d'enregistrement | Normal · CAS · DAS · CAS & DAS · Poor Quality |

Le nom de chaque fichier code l'enfant, l'âge, le sexe, le site et un numéro : `65101170_0.4_0_p2_3246.wav`.

## ⚙️ Méthode

```mermaid
flowchart LR
    A["🎧 Enregistrement<br/>.wav 8 kHz"] --> B{"Représentation"}
    B --> C["STFT<br/>Hann 20 ms, pas 10 ms"]
    B --> D["Mel<br/>128 bandes, 0–4 kHz"]
    B --> E["Wav2vec 2.0<br/>wav2vec2-base figé"]
    C --> F["Image 224×224×3<br/>normes ImageNet"]
    D --> F
    E --> F
    F --> G["ResNet18<br/>pré-entraîné ImageNet"]
    F --> H["LightCNN<br/>(Chen et al.)"]
    G --> I["Sain / Anormal<br/>(+ Poor Quality en étude 3)"]
    H --> I
    I --> J["SE · SP · Exactitude<br/>Moyenne harmonique"]
```

**Protocole commun aux six modèles**

| Élément | Choix |
|---|---|
| Découpage | Par **enfant** : la validation est un groupe d'enfants du train, jamais du test |
| Optimisation | Adam, lr = 1e-3, lot de 32, perte d'entropie croisée **pondérée** par classe |
| Arrêt | 20 époques au plus, arrêt si la perte de validation ne baisse plus pendant 10 époques |
| Point retenu | Plus basse perte de validation, rechargé avant l'**unique** lecture du test |
| Matériel | Google Colab, GPU T4, précision 32 bits (29 et 30 novembre 2026) |

**Métriques** (challenge BioCAS 2022, [`code/metriques.py`](code/metriques.py)) :
SE = rappel de la classe anormale · SP = rappel de la classe saine · **Harm. = 2·SE·SP / (SE + SP)**.

## 🧪 Les trois études

```mermaid
flowchart TB
    PQ["Enregistrements<br/>Poor Quality"] --> E1["<b>Étude 1</b><br/>retirés du train et du test<br/>2 sorties"]
    PQ --> E2["<b>Étude 2</b><br/>jamais appris, évalués à part<br/>sur le test officiel · 2 sorties"]
    PQ --> E3["<b>Étude 3</b><br/>classe à part entière<br/>appris et testés · 3 sorties"]
```

| | Étude 1 | Étude 2 | Étude 3 |
|---|---|---|---|
| Question | Sain contre anormal | Que fait un réseau binaire des PQ qu'il n'a jamais vus ? | Peut-on apprendre à reconnaître les PQ ? |
| Sorties | 2 | 2 | 3 (sain, anormal, PQ) |
| Test | 724 fichiers | 724 + PQ évalués à part | 734 fichiers |
| Script | `etude1_resnet.py`, `etude1_lightcnn.py` | `etude_pq.py --etude 2` | `etude_pq.py --etude 3` |

## 📊 Résultats

<p align="center"><img src="docs/figures/harmonique_par_etude.png" width="90%" alt="Moyenne harmonique par modèle et par étude"></p>

| Modèle | Étude 1 | Étude 2 | Étude 3 | Rang moyen |
|---|:---:|:---:|:---:|:---:|
| ResNet18 + STFT | 0,681 | **0,690** | 0,526 | 2,33 |
| ResNet18 + Mel | **0,686** | 0,654 | 0,564 | **2,00** 🥇 |
| ResNet18 + Wav2vec | 0,605 | 0,639 | 0,625 | 4,00 |
| LightCNN + STFT | 0,614 | 0,512 | 0,259 | 5,67 |
| LightCNN + Mel | 0,650 | 0,639 | 0,496 | 4,33 |
| LightCNN + Wav2vec | 0,666 | 0,649 | **0,635** | 2,33 |

<details>
<summary><b>Détail étude 1 — sain contre anormal, Poor Quality retiré</b></summary>

| Modèle | Époque retenue | SE | SP | Exact. | Harm. | Durée |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| ResNet18 + STFT | 1 | 0,640 | 0,728 | 0,699 | 0,681 | 1 min 02 s |
| ResNet18 + Mel | 3 | 0,599 | 0,803 | 0,735 | **0,686** | 1 min 08 s |
| ResNet18 + Wav2vec | 8 | 0,744 | 0,510 | 0,588 | 0,605 | 1 min 40 s |
| LightCNN + STFT | 3 | 0,777 | 0,508 | 0,598 | 0,614 | 27 min 22 s |
| LightCNN + Mel | 15 | 0,545 | 0,805 | 0,718 | 0,650 | 40 min 07 s |
| LightCNN + Wav2vec | 3 | 0,583 | 0,776 | 0,711 | 0,666 | 26 min 19 s |
</details>

<details>
<summary><b>Détail étude 2 — Poor Quality du test évalués à part</b></summary>

| Modèle | Époque retenue | SE | SP | Exact. | Harm. | PQ appelés anormaux |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| ResNet18 + STFT | 1 | 0,764 | 0,629 | 0,674 | **0,690** | 0,200 |
| ResNet18 + Mel | 2 | 0,793 | 0,556 | 0,635 | 0,654 | 0,400 |
| ResNet18 + Wav2vec | 3 | 0,731 | 0,568 | 0,623 | 0,639 | 0,400 |
| LightCNN + STFT | 3 | 0,868 | 0,363 | 0,532 | 0,512 | 0,200 |
| LightCNN + Mel | 6 | 0,810 | 0,527 | 0,622 | 0,639 | 0,200 |
| LightCNN + Wav2vec | 11 | 0,632 | 0,666 | 0,655 | 0,649 | 0,400 |
</details>

<details>
<summary><b>Détail étude 3 — trois classes (sain, anormal, Poor Quality)</b></summary>

| Modèle | Époque retenue | SE | SP | Exact. (3 cl.) | Rappel PQ | Harm. |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| ResNet18 + STFT | 2 | 0,665 | 0,435 | 0,275 | 0,900 | 0,526 |
| ResNet18 + Mel | 1 | 0,831 | 0,427 | 0,520 | 0,500 | 0,564 |
| ResNet18 + Wav2vec | 6 | 0,773 | 0,524 | 0,520 | 0,600 | 0,625 |
| LightCNN + STFT | 7 | 0,149 | 0,976 | 0,683 | 0,200 | 0,259 |
| LightCNN + Mel | 20 | 0,339 | 0,925 | 0,695 | 0,500 | 0,496 |
| LightCNN + Wav2vec | 19 | 0,645 | 0,626 | 0,579 | 0,300 | **0,635** |
</details>

<p align="center"><img src="docs/figures/se_sp_nuage.png" width="60%" alt="Sensibilité contre spécificité"></p>

### 🔎 Ce qu'il faut retenir

- **Aucun modèle ne domine les trois études.** Meilleure harmonique : ResNet18 + Mel (étude 1, 0,686), ResNet18 + STFT (étude 2, 0,690), LightCNN + Wav2vec (étude 3, 0,635).
- **Le trio le plus robuste** : ResNet18 + Mel, ResNet18 + STFT et LightCNN + Wav2vec restent en haut du classement ; **LightCNN + STFT** reste en bas.
- **Référence** : Chen et al. publient 0,71 pour ResNet18 + STFT sur la tâche à deux classes ; les meilleurs modèles ici s'en approchent (0,68–0,69) sans l'atteindre.
- **Étude 2** : les réseaux glissent vers la sensibilité (SE ≥ 0,73 pour cinq modèles sur six) au prix de la spécificité.
- **Étude 3** : apprendre la classe *Poor Quality* rend le problème plus dur ; deux LightCNN s'effondrent en sensibilité (0,149 et 0,339). Ces scores ne se comparent pas directement à ceux des études 1 et 2 (trois classes, n = 734).
- Un écart de l'ordre de 0,03 entre deux modèles reste du même ordre que la variation d'un même modèle d'une étude à l'autre : la conclusion porte sur des **groupes** de modèles, pas sur un classement fin.

## 🗂️ Organisation du dépôt

```text
prda-sprsound/
├── README.md
├── requirements.txt
├── .gitignore
├── code/
│   ├── etude_2022.py          # étude descriptive : comptages lus dans les JSON
│   ├── donnees_2022.py        # lecture de BioCAS 2022 et découpage par enfant
│   ├── metriques.py           # SE, SP, moyenne harmonique, score BioCAS
│   ├── modele_resnet.py       # ResNet18 ImageNet, dernière couche 2 ou 3 sorties
│   ├── modele_lightcnn.py     # LightCNN de Chen et al. adapté à 224×224
│   ├── etude1_resnet.py       # étude 1 : features + 3 ResNet18 (reprise possible)
│   ├── etude1_lightcnn.py     # étude 1 : 3 LightCNN sur les mêmes images
│   └── etude_pq.py            # études 2 et 3 : place des Poor Quality
├── donnees/
│   └── README.md              # où télécharger SPRSound et où placer BioCAS2022
├── rapports/                  # comptes rendus PDF (LaTeX)
└── docs/figures/              # graphiques du README
```

## 🚀 Installation et exécution

```bash
git clone https://github.com/Ibtissam567/prda-sprsound.git
cd prda-sprsound
pip install -r requirements.txt

# Données : voir donnees/README.md, puis par exemple
export SPRSOUND_2022=/chemin/vers/SPRSound/BioCAS2022

python code/etude_2022.py                                    # étude descriptive
python code/etude1_resnet.py   --donnees "$SPRSOUND_2022"    # étude 1, ResNet18
python code/etude1_lightcnn.py --donnees "$SPRSOUND_2022"    # étude 1, LightCNN
python code/etude_pq.py --etude 2 --donnees "$SPRSOUND_2022" # étude 2
python code/etude_pq.py --etude 3 --donnees "$SPRSOUND_2022" # étude 3
```

**Sur Google Colab** (configuration utilisée pour les résultats) :

```python
from google.colab import drive
drive.mount("/content/drive")
!python code/etude1_resnet.py --donnees "/content/drive/MyDrive/SPRSound/BioCAS2022" \
                              --sortie  "/content/drive/MyDrive/prda-etude1"
```

> ⚠️ Sur Colab, ne pas réinstaller `torch` depuis `requirements.txt` : la version de Colab gère déjà le GPU.

Options utiles : `--sortie` (dossier des poids et de `suivi.json`), `--precision mixte` (GPU seulement), `--compter` (compte les fichiers sans entraîner), `--neuf` (ignore une sauvegarde commencée), `--classifieur resnet18|lightcnn|tous` (études 2 et 3). Une exécution interrompue reprend là où elle s'est arrêtée.

## 📄 Rapports

<p align="center"><img src="docs/figures/apercu_rapports.png" width="95%" alt="Aperçu des rapports"></p>

| # | Rapport | Contenu |
|---|---|---|
| 0 | [Étude descriptive SPRSound 2022](rapports/00_etude_descriptive_SPRSound2022.pdf) | Structure de la base, fichiers, durées, étiquettes, enfants |
| 1 | [Étude 1 — sain contre anormal](rapports/01_etude1_sain_vs_anormal.pdf) | Six modèles sans Poor Quality |
| 2 | [Étude 2 — Poor Quality à part](rapports/02_etude2_poor_quality_a_part.pdf) | Réaction d'un réseau binaire aux PQ jamais vus |
| 3 | [Étude 3 — trois classes](rapports/03_etude3_trois_classes.pdf) | Poor Quality appris comme classe |
| 4 | [Rapport final — synthèse](rapports/04_rapport_final_synthese.pdf) | Comparaison des trois études et conclusions |

## 📚 Références

- Q. Zhang *et al.*, « SPRSound: Open-Source SJTU Paediatric Respiratory Sound Database », *IEEE Transactions on Biomedical Circuits and Systems*, 2022 — [dépôt GitHub](https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound).
- Chen *et al.* — ResNet18 sur STFT et LightCNN pour la classification des sons respiratoires (score de référence 0,71).
- K. He *et al.*, « Deep Residual Learning for Image Recognition », CVPR 2016.
- A. Baevski *et al.*, « wav2vec 2.0 », NeurIPS 2020.

---

<div align="center">
<sub>Projet réalisé par <b>Ibtissam EDDADSI</b> — <a href="https://ibtissam-eddadsi.surge.sh/">portfolio</a> · <a href="https://github.com/Ibtissam567">GitHub</a>. Les données appartiennent à leurs auteurs (SJTU) et restent soumises à leur licence.</sub>
</div>
