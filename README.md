# Application au deep learning - TD

Paul Pitiot, ING3 option IA, CY Tech.

Chaque TD est un notebook [marimo](https://marimo.io) complété. Ses résultats sont dans l'export HTML du même
nom, dans `__marimo__/`, à ouvrir dans un navigateur. Le projet Usine 4.0 est dans le dépôt du groupe :
[mcrayssac/ING3_IAA_GB_DLA_Project](https://github.com/mcrayssac/ING3_IAA_GB_DLA_Project).

| TD | Notebook | Test | Durée |
|---|---|---|---:|
| 1 - Vision et transfer learning | [`tp1_vision.py`](tp1_vision.py) | `tp1` | 3 min 40 |
| 1, étape 11 - Brique 1, défauts d'acier | [`projet/brique1_classification.py`](projet/brique1_classification.py) | `brique1` | non mesurée |
| 2 - Détection et segmentation | [`tp2_detection.py`](tp2_detection.py) | `tp2` | 1 min |
| 3 - Séries temporelles | [`tp3_series_temporelles.py`](tp3_series_temporelles.py) | `tp3` | 3 min |
| 4 - Foundation models et génération | [`tp4_foundation_models.py`](tp4_foundation_models.py) | `tp4` | 1 min 10 |
| 5 - Mini-TP Git, Python et PyTorch | [`tp5_git_python_pytorch.py`](tp5_git_python_pytorch.py) | `tp5` | 5 s |
| 5a - Graphes et recommandation | [`tp5a_graphes.py`](tp5a_graphes.py) | `tp5a` | 2 min |
| 5b - Apprentissage par renforcement | [`tp5b_renforcement.py`](tp5b_renforcement.py) | `tp5b` | 1 min 25 |

Durée de la première exécution complète, sur CPU (Apple M1), données déjà téléchargées.

## Installation

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh    # installe uv (Windows : https://docs.astral.sh/uv/)
git clone https://github.com/Paul-Pitiot-Cytech-Grp7-Mi/applications-modeles-ia-td
cd applications-modeles-ia-td
uv sync --locked
uv run --locked python verifier_installation.py --donnees    # données et poids, environ 2 min
```

NEU-DET (étape 11 des TD 1 et 2, étape 8 du TD 4) se télécharge à la main sur Kaggle, avec ses annotations
`.xml`, dans `donnees/NEU/`.

## Tester

```bash
uv run --locked python -m unittest discover -s tests    # tous les TD, sans données, environ 5 s
uv run --locked python -m unittest tests.test_tp1 -v    # un seul TD : remplacer tp1 par la colonne Test
```

## Relancer un TD

```bash
uv run --locked marimo edit tp1_vision.py    # ouvrir le notebook dans le navigateur
TP_AUTO=1 YOLO_OFFLINE=1 uv run --locked marimo export html tp1_vision.py -o __marimo__/tp1_vision.html --force
uv run --locked python scripts/verifier_exports.py __marimo__/tp1_vision.html
```

La deuxième commande exécute tout le notebook et réécrit son export. La troisième vérifie que l'export n'a aucune
cellule en erreur et qu'il correspond au code. Pour la brique 1, l'export est dans `projet/__marimo__/`. Sous
PowerShell, lancer d'abord `$env:TP_AUTO="1"; $env:YOLO_OFFLINE="1"`.

Avant deux TD :

- TD 1 : `uv run --locked python scripts/experiences_tp1.py` choisit la configuration sur la validation et la
  sauvegarde ;
- TD 2 : `uv run --locked python scripts/neu_yolo_vers_voc.py` crée les `.xml` si votre copie de NEU-DET n'en
  a pas.

## Licences

Le modèle fourni au TD 2, `modeles/tp2_yolov8n_ppe_20ep.pt`, est un YOLOv8n d'Ultralytics sous licence
[AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html). Le jeu Construction-PPE (TD 2 et 4), d'Ultralytics, est
sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ; il est téléchargé, pas copié ici.
