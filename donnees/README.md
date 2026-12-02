# 📂 Données — SPRSound (BioCAS 2022)

Les enregistrements ne sont pas versionnés ici. Ils viennent du dépôt officiel :
**[SJTU-YONGFU-RESEARCH-GRP/SPRSound](https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound)**.

1. Télécharger le dépôt (bouton *Code → Download ZIP* ou `git clone`).
2. Copier le dossier `BioCAS2022` ici, ou indiquer son chemin :
   - variable d'environnement `SPRSOUND_2022=/chemin/BioCAS2022`, ou
   - option `--donnees /chemin/BioCAS2022` (un `.zip` est aussi accepté).

Structure attendue :

```text
donnees/BioCAS2022/
├── train2022_wav/            # 1 949 enregistrements
├── train2022_json/
├── test2022_wav/             # 734 enregistrements (inter + intra)
└── test2022_json/
    ├── inter_test_json/      # 355 — enfants absents du train
    └── intra_test_json/      # 379 — enfants déjà vus, autre enregistrement
```

Les sorties des scripts (`etude1/`, `resultats_2022/`, poids `.pt`) sont écrites dans ce dossier et ignorées par Git.
Les données restent soumises à la licence de leurs auteurs (Shanghai Jiao Tong University).
