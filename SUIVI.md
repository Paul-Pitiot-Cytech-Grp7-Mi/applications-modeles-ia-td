# Suivi des travaux locaux

## Périmètre retenu

État initial : branche `main`, arbre Git propre, aucun `CONTRIBUTING.md` sur le disque.
Le dépôt et la version publiée de l'enseignant contiennent uniquement le TP 1.
Les TP 2 à 6 sont annoncés mais leurs énoncés ne sont pas disponibles ; ils ne sont pas inventés.
La brique 1 est incluse car son énoncé figure à l'étape 11 du TP 1. Les autres briques
ne disposent que d'un modèle générique et restent hors de ce périmètre.

## Exigences et critères de réussite

- [x] Compléter les sept fonctions du TP 1 : tous les tests fournis passent, avec des régressions utiles sur les cas limites.
- [x] Exécuter le TP 1 sur Oxford Pets réel : trois extractions d'embeddings, baseline réglée sur validation, au moins deux configurations de fine-tuning, choix sur validation puis mesure finale sur test.
- [x] Compléter les réponses et la fiche de décision avec les mesures obtenues ; produire l'export HTML réel et vérifier la mini-application.
- [x] Réaliser la brique 1 : HOG + LBP, activations intermédiaires, fine-tuning 0/1/2 étages, courbes 10/30/100 images par classe, Grad-CAM et fiche de décision. Utiliser les vraies données NEU si elles sont accessibles sans compte.
- [x] Ajouter un guide de contribution dans `CONTRIBUTING.md`.
- [x] Vérifier les tests, la compilation Python, la structure marimo, les exécutions hors ligne, les expériences réelles et le diff final.

## Plan

1. Installer l'environnement verrouillé et préparer les données et poids nécessaires.
2. Compléter et tester le TP 1, puis exécuter les expériences et rédiger les analyses.
3. Implémenter et vérifier la brique 1 avec les données disponibles.
4. Exporter les résultats, inspecter le rendu et les interactions, relire le diff.

## Avancement et vérifications

- Inspection des instructions, de l'état Git, des énoncés et des utilitaires effectuée.
- `uv sync --locked` : réussi, sans modification du verrou ; Python 3.13, accélération MPS disponible.
- Oxford Pets préparé via un miroir après interruption du serveur d'origine ; les deux MD5 correspondent à torchvision. Trois modèles préentraînés disponibles localement.
- NEU-DET préparé depuis une archive publique à révision fixe ; 1 800 images. Provenance, format d'annotations et empreinte dans `projet/README.md`.
- TP 1 : sept exercices complétés ; tête seule et deux étages comparés sur validation ; test final : 79,5 % (441/555), baseline : 10,3 %.
- Brique 1 : toutes les comparaisons de l'énoncé réalisées. Embeddings finaux retenus sur validation ; test final : 99,2 % (595/600).
- Mini-application testée dans Chrome avec le sélecteur natif macOS : changement de filtre, extraction, image valide et fichier corrompu. Affichage des probabilités, de Grad-CAM et du message d'erreur vérifié.
- Rendu des courbes, matrices et cartes inspecté. Réponses complétées avec les observations et les limites.
- Synthèse et résultats détaillés dans `RESULTATS.md`.
- Aucun commit, push, déploiement ou fusion effectué.

## Commandes de vérification

- `uv sync --locked` : environnement installé ; `pyproject.toml` et `uv.lock` inchangés.
- `uv run --locked python -m unittest discover -s tests -v` : **20 tests réussis**, dont les 27 contrôles fournis exécutés dans chacun des deux notebooks.
- `uv run --locked marimo check --strict tp1_vision.py projet/brique1_classification.py` : réussi.
- `uv run --locked python -m compileall -q tp1_vision.py projet outils scripts tests verifier_installation.py recuperer_td.py` : réussi.
- Exports automatiques réels des deux notebooks : réussis, sans réentraînement des checkpoints retenus.
- Exports automatiques avec `TP_MODE_TEST=1 TP_AUTO=1 HF_HUB_OFFLINE=1` : réussis pour les deux notebooks ; résultats dans `sorties/`.
- `uv run --locked python scripts/verifier_exports.py __marimo__/tp1_vision.html projet/__marimo__/brique1_classification.html sorties/tp1_hors_ligne.html sorties/brique1_hors_ligne.html` : réussi ; 77 cellules du TP 1 et 18 de la brique 1, aucune erreur ; sources et exports versionnés cohérents.
- `git diff --check` : réussi. Diff du code et de la documentation relu ; rendus HTML et figures inspectés.
- Audit SHA-256 des images : aucune image identique partagée entre entraînement, validation et test pour Oxford et pour les trois budgets NEU (10/30/100). Imbrication des ensembles d'entraînement NEU et stabilité validation/test vérifiées.
- `scripts/preparer_oxford_miroir.py` exécuté avec `HF_HUB_OFFLINE=1` sur les archives présentes : intégrité, extraction et chargement réussis.
- `git diff --exit-code -- pyproject.toml uv.lock outils verifier_installation.py recuperer_td.py projet/brique_modele.py .gitignore .python-version` : réussi, ces fichiers de référence sont inchangés.
- Journaux techniques disponibles dans `sorties/verification_finale.log` et les fichiers `sorties/*reel*.log` / `sorties/*hors_ligne.log` (non versionnés).

## Limites et reprise

Les TD 2, 3, 4, 5a et 5b et le mini-TP du Jour 5 sont traités (voir les dernières sections) ; le projet Usine 4.0
est traité dans un autre dépôt, et le TD 6 n'est pas encore publié.
Les options « pour aller plus loin » du TP 1 sont facultatives et ne sont pas incluses.
Les données, caches et checkpoints restent disponibles localement dans les dossiers ignorés par Git.
Les exports HTML réels sont versionnables ; les commandes de reproduction figurent dans les README.

## Mise à jour depuis le dépôt de l'enseignant (9 novembre 2026)

- Travail du TP 1 et de la brique 1 enregistré dans un commit dédié, puis fusion de `prof/main`
  (`FranklinB13/applications-modeles-ia-td`, commit `7e5bd46`) sans passer par `recuperer_td.py` et sans push.
- Nouveautés intégrées : `tp2_detection.py`, `tp3_series_temporelles.py`, `outils/tests_tp2.py`,
  `outils/tests_tp3.py`, `projet/SUJET.md`, `modeles/tp2_yolov8n_ppe_20ep.pt`, nouveau nom du module,
  `tp.decoupage_neu()` et nouvelle source de Construction-PPE dans `outils/tp_utils.py`.
- Conflits limités à `README.md` et `projet/README.md`, résolus en gardant les deux contenus ; mentions des
  TD manquants actualisées. Le titre de `tp1_vision.py` a fusionné sans conflit.
- `charger_neu` réécrit par l'enseignant : même découpage qu'avant. La brique 1 (`n_test_par_classe=100`,
  `n_val_par_classe=20`, graine 0) correspond au découpage commun `tp.decoupage_neu()` exigé par le sujet.
- Le changement de titre rendait `__marimo__/tp1_vision.html` obsolète : réexport réel avec `TP_AUTO=1`,
  checkpoint et caches existants, sans réentraînement.

## TD 2 et TD 3 (9 novembre 2026, branche locale `tp2-tp3`)

État initial : branche `main` propre, commit `417382e`. Le TP 1 et la brique 1 ne sont pas modifiés ;
`outils/`, les tests fournis, `pyproject.toml` et `uv.lock` non plus.

### Critères de réussite

- [x] TD 2 : TODO 1 à 5 (IoU, NMS, boîtes d'un masque, évaluation, courbe des seuils) ; les 31 contrôles fournis passent.
- [x] TD 2 : réponses et fiche calculées à partir des mesures ; seuils choisis sur la validation, test mesuré une fois.
- [x] TD 3 : TODO 1 à 8 ; les 29 contrôles fournis passent.
- [x] TD 3 : six réseaux entraînés (sans et avec normalisation par fenêtre), réponses, fiche et bilan calculés.
- [x] Exports réels `__marimo__/tp2_detection.html` et `__marimo__/tp3_series_temporelles.html` sans erreur.
- [ ] Étape 11 du TD 2 (NEU-DET en détection) : annotations `.xml` absentes, cellule arrêtée par le message du cours.

### Données et écarts constatés

- `tp.preparer_construction_ppe()` échoue : la release `donnees-construction-ppe` du dépôt de l'enseignant
  renvoie 404 (l'API GitHub ne liste aucune release). L'archive officielle d'Ultralytics, remplacée le
  3 novembre 2026, contient 800 / 200 images, 12 classes renumérotées (`none` supprimée, `forklift` et `no_vest`
  ajoutées) et pas de partie test : incompatible avec le TD et avec le modèle fourni (11 classes).
- La version du TD a été retrouvée dans un autre clone local du dépôt de l'enseignant, téléchargée le
  20 octobre 2026 depuis l'URL officielle d'Ultralytics. Contrôles : 1 132 / 143 / 141 images, 11 classes
  identiques à `tp.PPE_CLASSES` et au modèle fourni, toutes les lignes d'annotation valides, aucune image sans
  annotation (10 fichiers d'annotations sans image en entraînement, déjà dans la source). Copie, sans
  modification, dans `donnees/construction-ppe/` ; empreinte SHA-256 des 2 842 fichiers images et annotations
  (chemin relatif + SHA-256 de chaque fichier, triés) :
  `ebe7a5311a19f93f7b27cddffb7b9d40bdf10444bdfa757523210b9af993f72b`. Aucun code n'a été adapté.
- ETTh1 (17 420 lignes, colonnes `date`, `HUFL` … `OT`) et SKAB (colonnes de `tp.SKAB_CAPTEURS`, `anomaly`,
  `changepoint`) correspondent au code du cours : aucune colonne renommée.
- NEU-DET local : annotations YOLO `.txt` uniquement ; `tp.voc_vers_yolo` exige des `.xml`. Aucune annotation
  n'a été fabriquée.
- Un commit plus récent de l'enseignant (`45f403f`, diapositives PDF) n'a pas été récupéré : il ne touche pas
  aux TD 2 et 3.

### Commandes exécutées

- `uv run --locked python -m unittest discover -s tests -v` : 39 tests réussis (dont `tests/test_tp2.py` et
  `tests/test_tp3.py`, qui exécutent les contrôles fournis dans les notebooks).
- `uv run --locked marimo check --strict tp1_vision.py projet/brique1_classification.py tp2_detection.py tp3_series_temporelles.py` : réussi.
- Exports réels avec `TP_AUTO=1` (et `YOLO_OFFLINE=1` pour le TD 2), puis `scripts/verifier_exports.py` :
  76 cellules par notebook, aucune erreur.
- Exports `TP_MODE_TEST=1 TP_AUTO=1 HF_HUB_OFFLINE=1 YOLO_OFFLINE=1` vers `sorties/tp2_hors_ligne.html` et
  `sorties/tp3_hors_ligne.html`.
- Matériel : Apple M1, 16 Go ; Ultralytics 8.4.175 sur CPU, réseaux du TD 3 sur MPS.

### Limites

- Une seule graine ; peu d'objets `no_helmet` (45 en validation, 40 au test) : intervalles larges.
- Le seuil `no_helmet` dépend d'une hypothèse de coût écrite dans le notebook (un oubli = 10 fausses alertes).
- Au TD 3, la Ridge garde `alpha = 10` fourni, sans réglage sur la validation ; les anomalies sont injectées.
- Les exports du TD 2 contiennent des chemins absolus de la machine dans les journaux d'Ultralytics et dans le
  message de l'étape 11 (l'export du TP 1 en contient déjà un).
- `sorties/tp3_autoencodeur_provisoire_sans_duree.pt` : premier entraînement de l'autoencodeur, mis de côté
  parce qu'il n'enregistrait pas sa durée ; non utilisé.

## TD 4 et TD 5a (23 novembre 2026, branche locale `tp4-tp5a`)

État initial : fusion de `prof/main` (commit `5af190b` : TD 4, TD 5a, TD 5b, diapositives). Un seul conflit,
dans `tp2_detection.py` (cellule de segmentation) : ma version est gardée. `outils/`, les tests fournis,
`pyproject.toml` et `uv.lock` ne sont pas modifiés.

### Critères de réussite

- [x] TD 4 : TODO 1 à 6 (cosinus, zéro-shot, recherche, précision à k, bruitage, débruitage) ; les 22 contrôles fournis passent.
- [x] TD 4 : réponses, fiche et bilan calculés à partir des mesures ; formulation choisie sur le réglage, mesurée une fois.
- [x] TD 5a : TODO 1 à 3 (normalisation, couche GCN, recommandation) ; les 11 contrôles fournis passent.
- [x] TD 5a : réponses et fiche calculées à partir des mesures.
- [x] Exports réels `__marimo__/tp4_foundation_models.html` et `__marimo__/tp5a_graphes.html` sans erreur.
- [ ] TD 5b (renforcement) : pas encore traité.

### Données

- Construction-PPE : nouvelle version (700 / 100 / 200 images, 12 classes), préparée par `tp.preparer_construction_ppe()`.
  L'ancienne copie du TD 2 est déplacée dans `donnees/construction-ppe-ancienne-td2/`, sans modification.
- CLIP ViT-B/32 (LAION-400M) téléchargé dans `modeles/` ; Cora téléchargé dans `donnees/cora/`.
- Étape 8 du TD 4 (piste A) : NEU local, 60 images par type en historique, 10 en requête.

### Commandes exécutées

- `uv run --locked python -m unittest discover -s tests -v` : 46 tests réussis (dont `tests/test_tp4.py` et `tests/test_tp5a.py`).
- `uv run --locked marimo check --strict tp4_foundation_models.py tp5a_graphes.py` : réussi.
- Exports réels avec `TP_AUTO=1`, puis `scripts/verifier_exports.py` : aucune erreur.
- Matériel : Apple M1, 16 Go, CPU.

### Limites

- Une seule graine pour la plupart des mesures ; 3 essais seulement par modèle au TD 5a.
- Au TD 4, la précision à 10 repose sur 5 requêtes et sur les annotations du TD 2 : une image est pertinente si
  la classe y est annotée, même pour une seule personne.
- Le TD 2 a été fait sur l'ancienne version de Construction-PPE. Le code fusionné et le modèle fourni attendent
  la nouvelle : ses résultats ne sont pas recalculés.

## Mini-TP du Jour 5 et TD 5b (17 décembre 2026, branche `tp5-tp5b`)

État initial : branche `tp4-tp5a`. Deux réexports HTML non commités (TD 1 et TD 4, seuls des identifiants
aléatoires et des durées changent) sont mis de côté avec `git stash`, sans être supprimés. Fusion de `prof/main`
(commit `718b548` : mini-TP du Jour 5, corrigés du Jour 5, cours du Jour 5 mis à jour, `outils/` complété).
Le projet est traité dans un autre dépôt : `projet/`, `cours/Projet_Usine_4.0_sujet.pdf` et les renvois au projet
dans les énoncés des TD 1 à 4 gardent leur version actuelle. Mes TD 1 à 5a ne sont pas modifiés ; `outils/`, les
tests fournis, `pyproject.toml` et `uv.lock` sont ceux de l'enseignant.

### Critères de réussite

- [x] Mini-TP : TODO 1 à 6 (formes, normalisation, classifieur, époque, évaluation, sauvegarde) ; les 23 contrôles fournis passent.
- [x] Mini-TP : réponses calculées à partir des mesures ; export réel `__marimo__/tp5_git_python_pytorch.html` sans erreur.
- [ ] Mini-TP, étapes 1 et 4 (dépôt du groupe, conflit, pull request) : à faire sur le dépôt du groupe, hors de ce dépôt.
- [x] TD 5b : TODO 1 à 3 (politique epsilon-gloutonne, mise à jour du Q-learning, cibles de DQN) ; les 12 contrôles fournis passent.
- [x] TD 5b : trois essais par méthode (table, DQN, PPO), PPO sur MountainCar ; réponses et fiche calculées à partir des mesures.
- [x] Export réel `__marimo__/tp5b_renforcement.html` sans erreur.

### Commandes exécutées

- `uv run --locked python -m unittest discover -s tests -v` : 54 tests réussis (dont `tests/test_tp5.py` et
  `tests/test_tp5b.py`).
- `uv run --locked marimo check --strict tp5_git_python_pytorch.py tp5b_renforcement.py` : réussi.
- Exports réels avec `TP_AUTO=1`, puis `scripts/verifier_exports.py` : 41 cellules pour le mini-TP, 58 pour le TD 5b,
  aucune erreur.
- TD 5b exporté deux fois : mêmes scores à chaque fois (graines fixées), seules les durées changent.
- Clone neuf de la branche dans un dossier temporaire, environnement neuf (`uv sync --locked`), README suivi à la
  lettre : `verifier_installation.py --donnees` (téléchargements réussis, Oxford compris), 54 tests, `marimo check
  --strict` sur les sept notebooks, tests TD par TD, `scripts/experiences_tp1.py`, puis exports des sept TD sans
  cache ni checkpoint et `scripts/verifier_exports.py` : aucune erreur. NEU-DET est copié à la main dans
  `donnees/NEU/`, comme le demande le README. TD 1, 3, 4 et 5a, mini-TP et TD 5b : mêmes mesures que les exports
  versionnés (durées exceptées).
- TD 1 à 5a réexécutés avec `TP_AUTO=1` (et `YOLO_OFFLINE=1`) vers un dossier temporaire, avec les données et caches
  locaux : aucune erreur de cellule. Les exports versionnés ne sont pas remplacés.
- Matériel : Apple M1, 16 Go, CPU.

### Écarts constatés

- marimo enregistre une cellule qui ne contient qu'une fonction sans dépendance sous la forme `@app.function`. La
  cellule `formes` du mini-TP est écrite ainsi ; sinon `scripts/verifier_exports.py` juge l'export obsolète.
- Le mini-TP renvoie à `projet/SUJET.md` pour la ligne d'import des TD copiés dans le dépôt du groupe : cette version
  du sujet n'est pas intégrée ici.
- Au TD 5b, `tp.lance()` vaut toujours vrai avec `TP_AUTO=1` : l'export relance les quatre entraînements au lieu de
  relire `cache/` (environ 1 min 30).
- L'export versionné du TD 2 a été fait sur l'ancienne version de Construction-PPE, avant la mise à jour de l'énoncé
  fusionnée le 23 novembre : `scripts/verifier_exports.py` le juge obsolète. Il n'est pas réexporté. Sur le clone
  neuf, le TD 2 s'exécute sans erreur sur la nouvelle version, avec d'autres mesures.

### Limites

- Trois essais seulement par méthode au TD 5b, et une seule graine au mini-TP : les écarts mesurés restent indicatifs.
- Au TD 5b, la réponse sur `k` et celle sur les trajectoires des agents rejouent des épisodes dans leur cellule
  (quelques secondes).
- L'expérience sur `gamma` et `alpha` est un formulaire : elle n'est pas exécutée dans l'export automatique.
