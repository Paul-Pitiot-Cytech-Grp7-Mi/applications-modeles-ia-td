# Application au deep learning — TD

Module ING3 option IA, CY Tech. Rendu individuel des TD de **Paul Pitiot**.

Ce dépôt part du [dépôt du cours](https://github.com/FranklinB13/applications-modeles-ia-td) : les énoncés,
`outils/`, `cours/`, `pyproject.toml` et `uv.lock` viennent de l'enseignant et ne sont pas modifiés. Chaque TD
est un notebook [marimo](https://marimo.io) complété (code et réponses). Ses résultats (figures, tableaux, scores)
sont dans l'export HTML enregistré à côté, dans `__marimo__/`.

Le projet Usine 4.0 est rendu à part, dans le dépôt du groupe :
[mcrayssac/ING3_IAA_GB_DLA_Project](https://github.com/mcrayssac/ING3_IAA_GB_DLA_Project).

## TD rendus

| TD | Notebook | Résultats (export HTML) | Tests |
|---|---|---|---|
| TD 1 — Vision avancée et transfer learning | [`tp1_vision.py`](tp1_vision.py) | [`__marimo__/tp1_vision.html`](__marimo__/tp1_vision.html) | `tests.test_tp1` |
| TD 1, étape 11 — Brique 1, défauts d'acier | [`projet/brique1_classification.py`](projet/brique1_classification.py) | [`projet/__marimo__/brique1_classification.html`](projet/__marimo__/brique1_classification.html) | `tests.test_brique1` |
| TD 2 — Détection et segmentation | [`tp2_detection.py`](tp2_detection.py) | [`__marimo__/tp2_detection.html`](__marimo__/tp2_detection.html) | `tests.test_tp2` |
| TD 3 — Séries temporelles | [`tp3_series_temporelles.py`](tp3_series_temporelles.py) | [`__marimo__/tp3_series_temporelles.html`](__marimo__/tp3_series_temporelles.html) | `tests.test_tp3` |
| TD 4 — Foundation models et IA générative | [`tp4_foundation_models.py`](tp4_foundation_models.py) | [`__marimo__/tp4_foundation_models.html`](__marimo__/tp4_foundation_models.html) | `tests.test_tp4` |
| TD 5 — Mini-TP Git, Python et PyTorch | [`tp5_git_python_pytorch.py`](tp5_git_python_pytorch.py) | [`__marimo__/tp5_git_python_pytorch.html`](__marimo__/tp5_git_python_pytorch.html) | `tests.test_tp5` |
| TD 5a — Graphes et recommandation | [`tp5a_graphes.py`](tp5a_graphes.py) | [`__marimo__/tp5a_graphes.html`](__marimo__/tp5a_graphes.html) | `tests.test_tp5a` |
| TD 5b — Apprentissage par renforcement | [`tp5b_renforcement.py`](tp5b_renforcement.py) | [`__marimo__/tp5b_renforcement.html`](__marimo__/tp5b_renforcement.html) | `tests.test_tp5b` |

Le TD 6 n'est pas encore publié (20 décembre 2026).

Pour voir les résultats d'un TD, ouvrez son `.html` dans un navigateur après avoir cloné le dépôt : il s'affiche
sans rien installer (une connexion Internet suffit). Sur GitHub, ces fichiers ne montrent que leur code source.

## Installation (une fois, environ 15 minutes)

L'environnement est géré par [uv](https://docs.astral.sh/uv/), qui installe aussi la bonne version de Python.

1. Installez uv, puis fermez et rouvrez le terminal :

   ```bash
   # macOS et Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Clonez le dépôt, créez l'environnement et téléchargez les données et les poids des TD (environ 2 minutes
   avec une bonne connexion) :

   ```bash
   git clone https://github.com/Paul-Pitiot-Cytech-Grp7-Mi/applications-modeles-ia-td
   cd applications-modeles-ia-td
   uv sync --locked
   uv run --locked python verifier_installation.py --donnees
   ```

3. NEU-DET (défauts d'acier, utilisé à l'étape 11 des TD 1 et 2 et à l'étape 8 du TD 4) se télécharge à la main :
   voir « Données ». Sans lui, ces cellules s'arrêtent avec un message, le reste du TD fonctionne.

`uv sync --locked` installe dans `.venv/` exactement les versions de `uv.lock`, celles du cours (PyTorch en
version CPU). `uv run` lance chaque commande dans cet environnement : il n'y a rien à activer.

## Vérifier le dépôt sans données ni entraînement (moins d'une minute)

```bash
uv run --locked python -m unittest discover -s tests -v
uv run --locked marimo check --strict tp1_vision.py projet/brique1_classification.py tp2_detection.py tp3_series_temporelles.py tp4_foundation_models.py tp5_git_python_pytorch.py tp5a_graphes.py tp5b_renforcement.py
uv run --locked python scripts/verifier_exports.py __marimo__/*.html projet/__marimo__/brique1_classification.html
```

1. La première commande lance, sur les fonctions écrites dans chaque notebook, les contrôles fournis par le cours
   (`outils/tests_tp*.py`) et des tests de régression ajoutés dans `tests/` (54 tests, environ 5 secondes).
2. La deuxième vérifie la structure des notebooks marimo.
3. La troisième vérifie que chaque export versionné n'a aucune cellule en erreur et correspond au code source du
   notebook.

## Relancer chaque TD

Toutes les commandes se lancent depuis la racine du dépôt, après l'installation. Pour chaque TD :

1. la première ligne lance ses tests, en quelques secondes ;
2. les suivantes exécutent tout le notebook comme si l'on cliquait sur chaque bouton (`TP_AUTO=1`) et réécrivent
   son export HTML dans `__marimo__/` ;
3. la dernière contrôle cet export.

`YOLO_OFFLINE=1` empêche Ultralytics d'envoyer ses statistiques d'usage (TD 2).

```bash
# TD 1 — Vision avancée et transfer learning
uv run --locked python -m unittest tests.test_tp1 -v
uv run --locked python scripts/experiences_tp1.py
TP_AUTO=1 uv run --locked marimo export html tp1_vision.py -o __marimo__/tp1_vision.html --force
uv run --locked python scripts/verifier_exports.py __marimo__/tp1_vision.html

# TD 1, étape 11 — Brique 1 : classification des défauts d'acier (NEU-DET)
uv run --locked python -m unittest tests.test_brique1 -v
TP_AUTO=1 uv run --locked marimo export html projet/brique1_classification.py -o projet/__marimo__/brique1_classification.html --force
uv run --locked python scripts/verifier_exports.py projet/__marimo__/brique1_classification.html

# TD 2 — Détection et segmentation
uv run --locked python -m unittest tests.test_tp2 -v
uv run --locked python scripts/neu_yolo_vers_voc.py   # seulement si votre copie de NEU-DET n'a pas de .xml
YOLO_OFFLINE=1 TP_AUTO=1 uv run --locked marimo export html tp2_detection.py -o __marimo__/tp2_detection.html --force
uv run --locked python scripts/verifier_exports.py __marimo__/tp2_detection.html

# TD 3 — Séries temporelles
uv run --locked python -m unittest tests.test_tp3 -v
TP_AUTO=1 uv run --locked marimo export html tp3_series_temporelles.py -o __marimo__/tp3_series_temporelles.html --force
uv run --locked python scripts/verifier_exports.py __marimo__/tp3_series_temporelles.html

# TD 4 — Foundation models et IA générative
uv run --locked python -m unittest tests.test_tp4 -v
TP_AUTO=1 uv run --locked marimo export html tp4_foundation_models.py -o __marimo__/tp4_foundation_models.html --force
uv run --locked python scripts/verifier_exports.py __marimo__/tp4_foundation_models.html

# TD 5 — Mini-TP : Git, Python et PyTorch
uv run --locked python -m unittest tests.test_tp5 -v
TP_AUTO=1 uv run --locked marimo export html tp5_git_python_pytorch.py -o __marimo__/tp5_git_python_pytorch.html --force
uv run --locked python scripts/verifier_exports.py __marimo__/tp5_git_python_pytorch.html

# TD 5a — Graphes et recommandation
uv run --locked python -m unittest tests.test_tp5a -v
TP_AUTO=1 uv run --locked marimo export html tp5a_graphes.py -o __marimo__/tp5a_graphes.html --force
uv run --locked python scripts/verifier_exports.py __marimo__/tp5a_graphes.html

# TD 5b — Apprentissage par renforcement
uv run --locked python -m unittest tests.test_tp5b -v
TP_AUTO=1 uv run --locked marimo export html tp5b_renforcement.py -o __marimo__/tp5b_renforcement.html --force
uv run --locked python scripts/verifier_exports.py __marimo__/tp5b_renforcement.html
```

Pour ouvrir un TD dans le navigateur et le parcourir cellule par cellule :

```bash
uv run --locked marimo edit tp1_vision.py
```

Tous les TD à la suite (macOS et Linux) :

```bash
uv run --locked python scripts/experiences_tp1.py
for td in tp1_vision tp2_detection tp3_series_temporelles tp4_foundation_models tp5_git_python_pytorch tp5a_graphes tp5b_renforcement; do
  YOLO_OFFLINE=1 TP_AUTO=1 uv run --locked marimo export html "$td.py" -o "__marimo__/$td.html" --force
done
uv run --locked python scripts/verifier_exports.py __marimo__/*.html
```

Sous PowerShell, définissez les variables une fois avant les exports : `$env:TP_AUTO="1"; $env:YOLO_OFFLINE="1"`.

Durées mesurées sur un clone neuf (Apple M1, 16 Go, CPU), données déjà téléchargées, sans cache ni checkpoint :

| TD | Notebook | Données | Première exécution complète |
|---|---|---|---:|
| TD 1 | `tp1_vision.py` | Oxford-IIIT Pet, NEU | 2 min (`experiences_tp1.py`) + 1 min 40 (export) |
| TD 2 | `tp2_detection.py` | Construction-PPE, NEU | 1 min |
| TD 3 | `tp3_series_temporelles.py` | ETTh1, SKAB | 3 min |
| TD 4 | `tp4_foundation_models.py` | Construction-PPE, Fashion-MNIST, NEU | 1 min 10 |
| TD 5, mini-TP | `tp5_git_python_pytorch.py` | digits (scikit-learn) | 5 s |
| TD 5a | `tp5a_graphes.py` | Cora | 2 min |
| TD 5b | `tp5b_renforcement.py` | aucune (Gymnasium) | 1 min 25 |

Aux exports suivants, les TD 1 à 3 rechargent leurs checkpoints (`sorties/`) et leurs caches (`cache/`). Les TD 4,
5a et 5b relancent leurs calculs à chaque export, avec des graines fixées : deux exports donnent les mêmes scores.

### Remarques par TD

Dans tous les TD, les modèles, hyperparamètres et seuils sont choisis sur la validation, puis mesurés une seule
fois sur le test.

- **TD 1.** `scripts/experiences_tp1.py` compare 0 et 2 étages dégelés (trois époques chacun) sur la validation
  et sauvegarde la configuration retenue ; `--recalculer` refait ces essais. L'export recharge ce checkpoint
  au lieu de réentraîner. Si le serveur Oxford coupe le téléchargement,
  `uv run --locked python scripts/preparer_oxford_miroir.py` récupère les mêmes archives depuis une copie à
  révision fixe et vérifie leur MD5 avant extraction.
- **TD 1, contrôle hors ligne.** `TP_MODE_TEST=1` remplace les données par des données synthétiques pour vérifier
  que tout s'exécute, sans réseau. Les scores obtenus ne mesurent rien. Exportez alors dans `sorties/` pour ne
  pas écraser les exports réels :

  ```bash
  TP_MODE_TEST=1 TP_AUTO=1 uv run --locked marimo export html tp1_vision.py -o sorties/tp1_hors_ligne.html --force
  TP_MODE_TEST=1 TP_AUTO=1 uv run --locked marimo export html projet/brique1_classification.py -o sorties/brique1_hors_ligne.html --force
  uv run --locked python scripts/verifier_exports.py sorties/tp1_hors_ligne.html sorties/brique1_hors_ligne.html
  ```

- **TD 2.** L'étape 11 attend les annotations `.xml` de NEU-DET. Si votre copie n'a que des étiquettes YOLO
  (`.txt`), `scripts/neu_yolo_vers_voc.py` reconstruit les `.xml` dans `donnees/NEU/annotations_voc/`, sans
  modifier les fichiers d'origine. Le fine-tuning court est rechargé depuis `sorties/` s'il existe déjà.
- **TD 3.** L'autoencodeur est rechargé depuis `sorties/`, et les deux variantes de prévision (sans puis avec
  normalisation par fenêtre) ne sont réentraînées que si leurs prévisions manquent dans `cache/`.
- **TD 4.** CLIP (600 Mo) est téléchargé au premier lancement. La formulation des classes est choisie sur les
  vignettes de réglage, puis mesurée une seule fois sur les vignettes mises de côté.
- **TD 5, mini-TP.** Les chiffres `digits` sont livrés avec scikit-learn : rien à télécharger. Les étapes 1 et 4
  (Git à plusieurs, conflit, pull request) se font sur le dépôt du groupe et ne laissent pas de trace ici.
- **TD 5a.** Cora (8 Mo) est téléchargé au premier lancement.
- **TD 5b.** Les quatre entraînements (Q-learning, DQN, PPO, PPO sur MountainCar) sont relancés à chaque export.
  L'expérience sur `gamma` et `alpha` (étape 3) est un formulaire à valider à la main : dans l'export
  automatique, sa cellule affiche « Réglez les curseurs puis validez. ».

## Données

| Données | Utilisées dans | Comment les obtenir |
|---|---|---|
| Oxford-IIIT Pet | TD 1 | Téléchargé automatiquement (`verifier_installation.py --donnees`) |
| Construction-PPE (EPI sur chantier) | TD 2, TD 4 | Téléchargé automatiquement (`verifier_installation.py --donnees`, environ 650 Mo) |
| ETTh1 (transformateur électrique) | TD 3 | Téléchargé automatiquement |
| SKAB (capteurs d'une pompe) | Projet, brique 3 | Téléchargé automatiquement |
| Fashion-MNIST (vêtements) | TD 4, pour aller plus loin | Téléchargé automatiquement |
| Cora (articles scientifiques et citations) | TD 5a | Téléchargé automatiquement |
| digits (chiffres manuscrits de 8 x 8 pixels) | TD 5, mini-TP | Aucune donnée : livré avec scikit-learn |
| CartPole, MountainCar (simulateurs) | TD 5b | Aucune donnée : fournis par la bibliothèque Gymnasium |
| NEU-DET, défauts de surface d'acier | Projet, briques 1, 2 et 4 | Rechercher « NEU-DET » sur Kaggle (compte gratuit) : choisir une version qui contient les images **et** les annotations `.xml`, et décompresser le tout dans `donnees/NEU/` |

`donnees/`, `cache/`, `sorties/` et les poids téléchargés dans `modeles/` ne sont pas versionnés. Seuls les
modèles fournis par le cours (`modeles/tp2_*.pt`, `modeles/tp4_*.pt`) le sont.

## Organisation du dépôt

```
tp1_vision.py ... tp5b_renforcement.py   les TD complétés (notebooks marimo)
__marimo__/                              exports HTML des TD, avec leurs résultats
projet/brique1_classification.py         brique 1 (étape 11 du TD 1) et son export dans projet/__marimo__/
tests/                                   tests : contrôles du cours et régressions, sans données
scripts/                                 expériences du TD 1, préparation des données, contrôle des exports
outils/, cours/, corrige/                code, diapositives et corrigés fournis par l'enseignant (non modifiés)
modeles/                                 modèles fournis par le cours ; poids téléchargés (non versionnés)
verifier_installation.py, recuperer_td.py  scripts du cours
```

## Licences

Le modèle fourni au TD 2, `modeles/tp2_yolov8n_ppe_20ep.pt`, est un YOLOv8n d'[Ultralytics](https://github.com/ultralytics/ultralytics)
fine-tuné sur le jeu Construction-PPE ; les poids YOLOv8 sont distribués sous licence
[AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html), et ce modèle l'est donc aussi.

Le jeu Construction-PPE (TD 2 et TD 4) n'est pas copié dans ce dépôt : `outils/tp_utils.py` le télécharge depuis
le site d'Ultralytics. Source : *Ultralytics Construction-PPE Dataset*, Ultralytics team, novembre 2026, licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
([documentation](https://docs.ultralytics.com/datasets/detect/construction-ppe/)). Modifications faites à la
préparation : images réduites (640 px au plus sur le grand côté) ; la validation officielle (200 images) devient
le test, et 100 des 800 images d'entraînement deviennent la validation (détail dans
`donnees/construction-ppe/MODIFICATIONS.txt`).
