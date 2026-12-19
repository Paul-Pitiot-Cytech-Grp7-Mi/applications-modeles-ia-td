# Application au deep learning — TD

Module ING3 option IA, CY Tech

Chaque TD est un notebook **marimo** : un simple fichier Python que l'on ouvre dans le navigateur, avec des
cellules à exécuter, du code à compléter et des tests automatiques. Les fichiers se versionnent proprement
avec Git : c'est votre copie de ce dépôt, complétée, que vous rendez à la fin du module.

Les TD sont mis en ligne ici au fur et à mesure, un par séance. **Vous clonez ce dépôt une seule fois**, au
TD 1. Ensuite, au début de chaque séance, une seule commande récupère le nouveau TD dans votre dossier, à côté
de votre travail, sans rien écraser :

```bash
uv run python recuperer_td.py
```

Le détail est dans « Récupérer le TD suivant ».

## Installation (une seule fois, environ 15 minutes)

L'environnement est géré par **uv**. uv installe aussi la bonne version de Python : inutile d'installer
Python vous-même.

1. Installez uv, une fois par ordinateur (aucun droit d'administrateur n'est nécessaire), puis fermez et
   rouvrez le terminal :

   ```bash
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   # macOS et Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Récupérez le dépôt, créez l'environnement et vérifiez l'installation :

   ```bash
   git clone https://github.com/FranklinB13/applications-modeles-ia-td
   cd applications-modeles-ia-td
   uv sync
   uv run python verifier_installation.py --donnees
   ```

3. Créez votre dépôt de rendu, celui que vous rendrez à la fin du module. C'est à faire une seule fois, au
   TD 1, et c'est l'étape la plus délicate : suivez-la dans l'ordre.

   a. Dites à Git qui vous êtes (une fois par ordinateur) :

      ```bash
      git config --global user.name "Prénom Nom"
      git config --global user.email "votre.adresse@cyu.fr"
      ```

   b. Sur GitHub, créez un dépôt **privé** et **vide** : ne cochez ni README, ni `.gitignore`, ni licence.
      Dans ce dépôt, ajoutez l'enseignant comme collaborateur (Settings, Collaborators : `FranklinB13`).

   c. Dans le dossier du dépôt cloné, reliez les deux dépôts (remplacez `<votre-compte>/<votre-depot>`) :

      ```bash
      git remote rename origin prof
      git remote add origin https://github.com/<votre-compte>/<votre-depot>
      git push -u origin main
      ```

   Ne faites pas de *fork* : le fork d'un dépôt public est public, et tout le monde verrait vos réponses.
   Après cette étape, votre dossier est relié à deux dépôts : `origin`, le vôtre, où part votre travail, et
   `prof`, celui-ci, d'où arrivent les nouveaux TD. Vérifiez-le avec `git remote -v`.

`uv sync` crée l'environnement dans `.venv/`, avec exactement les versions inscrites dans `uv.lock` : les mêmes
pour tout le monde, celles avec lesquelles les TD ont été vérifiés. PyTorch y est installé en version CPU, plus
légère, qui suffit pour tous les TD. Ne modifiez pas `uv.lock` et n'ajoutez pas de bibliothèque sans en parler
à l'enseignant.

## Lancer un TD

```bash
uv run marimo edit tp1_vision.py
```

`uv run` lance la commande dans l'environnement du dépôt : il n'y a rien à activer.

Le notebook s'ouvre dans le navigateur. Vos modifications sont enregistrées dans le fichier `.py`.

Trois choses à savoir sur marimo :

- quand vous modifiez une cellule, toutes celles qui utilisent ses résultats se relancent automatiquement ;
- une variable ne peut être définie que dans **une seule cellule**. Dans vos cellules de test, préfixez vos
  variables d'un tiret bas (`_x`, `_modele`) pour qu'elles restent locales à la cellule. Sinon, marimo affiche
  une erreur du type *« This cell redefines variables from other cells »* ;
- pour arrêter marimo, fermez l'onglet puis faites Ctrl + C dans le terminal.

## Récupérer le TD suivant

Au début de chaque séance, dans le dossier du dépôt :

```bash
uv run python recuperer_td.py
```

Le script fait trois choses, et affiche ce qu'il a fait :

1. il enregistre votre travail en cours (un commit), pour que rien ne se perde ;
2. il récupère les nouveaux fichiers de l'enseignant : le notebook du TD, ses tests dans `outils/`, et pour
   certains TD un modèle fourni dans `modeles/`. Il vous donne la commande pour ouvrir le nouveau TD ;
3. il envoie le tout sur votre dépôt de rendu (`git push`).

Votre travail n'est jamais écrasé. Deux cas particuliers, que le script gère et explique :

- si vous avez modifié un fichier fourni (dans `outils/` par exemple) et que l'enseignant l'a mis à jour, le
  script reprend la version de l'enseignant ;
- si l'enseignant a corrigé un notebook que vous avez déjà commencé, le script annule la récupération et ne
  touche à rien : prévenez l'enseignant.

Si une bibliothèque a changé de version, `uv run` met l'environnement à jour tout seul au lancement suivant :
il n'y a rien d'autre à faire.

Sans le script, les mêmes étapes à la main :

```bash
git add -A
git commit -m "TD 1 : fin de séance"
git pull --no-rebase --no-edit prof main
git push
```

À la main, un conflit sur un fichier de `outils/` se règle en reprenant la version de l'enseignant :
`git checkout prof/main -- outils/`, puis `git commit --no-edit`.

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

Les dossiers `donnees/`, `cache/`, `sorties/` et les poids téléchargés dans `modeles/` ne sont pas versionnés
(voir `.gitignore`). Seuls les modèles fournis pour les TD (`modeles/tp2_*.pt`, `modeles/tp4_*.pt`) le sont.

## Organisation du dépôt

```
tp1_vision.py ... tp6_industrialisation.py   les TD, à compléter, mis en ligne un par un (le Jour 5 compte trois fichiers :
                                            tp5_git_python_pytorch.py en ouverture, tp5a_graphes.py le matin,
                                            tp5b_renforcement.py l'après-midi)
outils/                                     code fourni (chargement, affichage, tests) : ne pas modifier
cours/                                      diapositives de chaque jour (PDF), mises en ligne avec le TD, et sujet du projet
recuperer_td.py                             récupère le TD suivant (uv run python recuperer_td.py)
modeles/                                    modèles fournis et poids pré-entraînés téléchargés
projet/                                     vos briques du projet Usine 4.0 (partez de brique_modele.py)
sorties/                                    résultats d'entraînement (non versionnés)
__marimo__/                                 copies des notebooks avec leurs sorties, créées par marimo (à versionner)
```

## Rendu

Faites des commits réguliers (au moins un par séance) et poussez-les sur votre dépôt privé (`git push`) :
l'historique Git fait partie de l'évaluation.

Un notebook marimo est un fichier Python : il contient votre code et vos réponses, mais pas vos résultats
(figures, tableaux, scores). Pendant que vous travaillez, marimo enregistre donc à côté de chaque notebook une
copie avec ses sorties, dans un dossier `__marimo__/` (par exemple `__marimo__/tp1_vision.html`, ou
`projet/__marimo__/brique1_classification.html`). Ajoutez ces fichiers `.html` à vos commits : ce sont eux
qui montrent ce que vous avez obtenu.

## Travaux complétés et vérification locale

Le TP 1 et son prolongement `projet/brique1_classification.py` sont implémentés, ainsi que les TD 2
(`tp2_detection.py`) et 3 (`tp3_series_temporelles.py`), récupérés le 9 novembre 2026 depuis le dépôt de
l'enseignant, et les TD 4 (`tp4_foundation_models.py`) et 5a (`tp5a_graphes.py`), récupérés le 23 novembre 2026,
ainsi que le mini-TP du Jour 5 (`tp5_git_python_pytorch.py`), récupéré le 17 décembre 2026, et le TD 5b
(`tp5b_renforcement.py`). Le projet Usine 4.0 (sujet de novembre 2026, briques suivantes) est traité dans un autre
dépôt : `projet/` garde ici la brique 1 et l'ancien sujet.
Le détail du périmètre et des contrôles est dans [SUIVI.md](SUIVI.md), les mesures dans
[RESULTATS.md](RESULTATS.md), et les règles de contribution dans [CONTRIBUTING.md](CONTRIBUTING.md).

```bash
uv sync --locked
uv run --locked python verifier_installation.py --donnees
uv run --locked python -m unittest discover -s tests -v
uv run --locked marimo check --strict tp1_vision.py projet/brique1_classification.py tp2_detection.py tp3_series_temporelles.py tp4_foundation_models.py tp5_git_python_pytorch.py tp5a_graphes.py tp5b_renforcement.py
```

La deuxième commande télécharge les poids et les données des TD (environ 2 minutes avec une bonne connexion).
NEU-DET, utilisé par les briques projet des TD (étape 11 des TD 1 et 2, étape 8 du TD 4), se télécharge à la main
(voir « Données ») ; sans lui, ces cellules s'arrêtent avec un message. Les deux dernières commandes ne demandent ni données ni entraînement : elles lancent les
contrôles fournis par le cours et les tests de régression de `tests/` (54 tests), puis vérifient la structure des
notebooks.

### Commandes TD par TD

Depuis la racine du dépôt, après l'installation ci-dessus. Pour chaque TD, la première ligne lance ses tests, en
quelques secondes. Les suivantes exécutent tout le notebook comme si l'on cliquait sur chaque bouton
(`TP_AUTO=1`), enregistrent l'export HTML dans `__marimo__/`, puis vérifient qu'aucune cellule n'est en erreur et
que l'export correspond au code source. Pour travailler dans un TD, `uv run marimo edit <notebook>` l'ouvre dans
le navigateur (voir « Lancer un TD »).

```bash
# TD 1 — Vision avancée et transfer learning
uv run --locked python -m unittest tests.test_tp1 -v
uv run --locked python scripts/experiences_tp1.py
TP_AUTO=1 uv run --locked marimo export html tp1_vision.py -o __marimo__/tp1_vision.html --force
uv run --locked python scripts/verifier_exports.py __marimo__/tp1_vision.html

# TD 2 — Détection et segmentation
uv run --locked python -m unittest tests.test_tp2 -v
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

Tous les TD à la suite (macOS et Linux) :

```bash
uv run --locked python scripts/experiences_tp1.py
for td in tp1_vision tp2_detection tp3_series_temporelles tp4_foundation_models tp5_git_python_pytorch tp5a_graphes tp5b_renforcement; do
  YOLO_OFFLINE=1 TP_AUTO=1 uv run --locked marimo export html "$td.py" -o "__marimo__/$td.html" --force
done
uv run --locked python scripts/verifier_exports.py __marimo__/*.html
```

Sous PowerShell, définir les variables une fois avant les exports : `$env:TP_AUTO="1"; $env:YOLO_OFFLINE="1"`.

Durées mesurées sur un clone neuf (Apple M1, 16 Go), données déjà téléchargées, sans cache ni checkpoint :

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
5a et 5b relancent leurs calculs à chaque export, avec des graines fixées : leurs durées restent proches de celles
du tableau.

Pour reproduire les expériences Oxford : le chargement habituel télécharge les données. Si le serveur Oxford
interrompt la connexion, `uv run --locked python scripts/preparer_oxford_miroir.py` utilise une copie
des archives d'origine, à révision fixe, dont l'intégrité est vérifiée avant extraction. Les poids des trois
modèles sont téléchargés automatiquement au premier lancement.

```bash
uv run --locked python scripts/experiences_tp1.py
TP_AUTO=1 uv run --locked marimo export html tp1_vision.py -o __marimo__/tp1_vision.html --force
TP_AUTO=1 uv run --locked marimo export html projet/brique1_classification.py -o projet/__marimo__/brique1_classification.html --force
uv run --locked python scripts/verifier_exports.py __marimo__/tp1_vision.html projet/__marimo__/brique1_classification.html
```

`experiences_tp1.py` compare 0 et 2 étages dégelés, trois époques chacun, et sauvegarde la configuration
retenue sur validation. `--recalculer` refait ces essais. L'export automatique recharge ce checkpoint au lieu
de le remplacer. Les boutons du notebook permettent toujours de lancer manuellement un nouvel entraînement.
La mesure finale est rechargée si le checkpoint n'a pas changé.

Pour un contrôle complet sans réseau, les deux notebooks acceptent le mode fourni par le cours :

```bash
TP_MODE_TEST=1 TP_AUTO=1 uv run --locked marimo export html tp1_vision.py -o sorties/tp1_hors_ligne.html --force
TP_MODE_TEST=1 TP_AUTO=1 uv run --locked marimo export html projet/brique1_classification.py -o sorties/brique1_hors_ligne.html --force
uv run --locked python scripts/verifier_exports.py sorties/tp1_hors_ligne.html sorties/brique1_hors_ligne.html
```

Sous PowerShell, définir les variables avant la commande : `$env:TP_MODE_TEST="1"; $env:TP_AUTO="1"`.
Les scores synthétiques vérifient uniquement le fonctionnement. Leurs exports restent dans `sorties/`,
séparés des exports réels versionnés. Les caches et checkpoints synthétiques portent un suffixe `_test`.
Les données, poids et checkpoints restent sur la machine et sont ignorés par Git ; aucun nouveau paquet
ni changement de `uv.lock` n'est nécessaire.

### TD 2 et TD 3

La copie de Construction-PPE servie par `tp.preparer_construction_ppe()` (release `donnees-construction-ppe`
du dépôt de l'enseignant) renvoie une erreur 404 au 9 novembre 2026, et l'archive actuelle d'Ultralytics est
une autre version (800 / 200 images, 12 classes, sans partie test). La version du TD (1 132 / 143 / 141 images,
11 classes) a été copiée dans `donnees/construction-ppe/` depuis un téléchargement de l'archive officielle fait le
20 octobre 2026 ; le chargeur du cours la reconnaît alors sans rien télécharger. ETTh1 et SKAB sont téléchargés
normalement. L'étape 11 du TD 2 attend des annotations NEU-DET au format `.xml`. La copie locale (voir
`projet/README.md`) n'a que des étiquettes YOLO : `scripts/neu_yolo_vers_voc.py` en reconstruit les `.xml` dans
`donnees/NEU/annotations_voc/`, avant l'export du TD 2.

```bash
uv run --locked python scripts/neu_yolo_vers_voc.py
YOLO_OFFLINE=1 TP_AUTO=1 uv run --locked marimo export html tp2_detection.py -o __marimo__/tp2_detection.html --force
TP_AUTO=1 uv run --locked marimo export html tp3_series_temporelles.py -o __marimo__/tp3_series_temporelles.html --force
uv run --locked python scripts/verifier_exports.py __marimo__/tp2_detection.html __marimo__/tp3_series_temporelles.html
```

`YOLO_OFFLINE=1` empêche Ultralytics d'envoyer ses statistiques d'usage. En exécution automatique, le
fine-tuning court du TD 2 et l'autoencodeur du TD 3 sont rechargés s'ils existent déjà dans `sorties/`, et les
deux variantes de prévision du TD 3 (sans puis avec normalisation par fenêtre) ne sont entraînées que si leurs
prévisions manquent dans `cache/`. Les seuils sont choisis sur la validation par des règles écrites dans les
notebooks, puis mesurés une seule fois sur le test. Le mode `TP_MODE_TEST=1` ne fournit pas de données
synthétiques pour ces deux TD : seuls DeepLab (TD 2, poids aléatoires) et les caches (suffixe `_test`) changent.

Sur un clone neuf, `tp.preparer_construction_ppe()` télécharge la version de novembre 2026 de Construction-PPE
(700 / 100 / 200 images, 12 classes), celle que décrit l'énoncé actuel du TD 2. Le TD 2 s'exécute alors sans
erreur, mais ses mesures diffèrent de l'export versionné, fait sur l'ancienne copie (`donnees/construction-ppe-ancienne-td2/`)
avant la mise à jour de l'énoncé : `scripts/verifier_exports.py` le signale comme obsolète tant qu'il n'est
pas réexporté.

### TD 4 et TD 5a

Le TD 4 utilise la nouvelle version de Construction-PPE (700 / 100 / 200 images, 12 classes), téléchargée par
`tp.preparer_construction_ppe()`. L'ancienne copie, utilisée pour le TD 2, est gardée dans
`donnees/construction-ppe-ancienne-td2/`. CLIP (600 Mo) et Cora (8 Mo) sont téléchargés au premier lancement.
L'étape 8 du TD 4 (piste A) utilise NEU dans `donnees/NEU/`.

```bash
TP_AUTO=1 uv run --locked marimo export html tp4_foundation_models.py -o __marimo__/tp4_foundation_models.html --force
TP_AUTO=1 uv run --locked marimo export html tp5a_graphes.py -o __marimo__/tp5a_graphes.html --force
uv run --locked python scripts/verifier_exports.py __marimo__/tp4_foundation_models.html __marimo__/tp5a_graphes.html
```

Les réponses sont calculées à partir des résultats. Au TD 4, la formulation des classes est choisie sur les
vignettes de réglage, puis mesurée une seule fois sur les vignettes mises de côté.

### Mini-TP du Jour 5

Les chiffres `digits` sont livrés avec scikit-learn : rien à télécharger, et le notebook s'exécute en quelques
secondes sur CPU. Les étapes 1 et 4 (Git à plusieurs, conflit, pull request) se font dans un terminal et sur
GitHub, sur le dépôt du groupe : elles ne laissent pas de trace dans ce dépôt.

La cellule `formes` ne dépend d'aucune autre cellule : marimo l'enregistre comme fonction (`@app.function`),
et le notebook la garde sous cette forme pour que l'export reste identique au code source.

### TD 5b

CartPole et MountainCar sont fournis par Gymnasium : rien à télécharger. Avec `TP_AUTO=1`, `tp.lance()` vaut
toujours vrai : les quatre entraînements (Q-learning, DQN, PPO, PPO sur MountainCar) sont relancés à chaque export,
environ 1 min 30 sur CPU (Apple M1). Les graines sont fixées : deux exports donnent les mêmes scores, seules les
durées changent.

L'expérience sur `gamma` et `alpha` (étape 3) est un formulaire à valider à la main : dans l'export automatique,
sa cellule affiche « Réglez les curseurs puis validez. ».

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
