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

Les TD 2 et 3 et le sujet du projet sont disponibles depuis le 9 novembre 2026 (voir ci-dessous) et restent
à traiter ; les TD 4 à 6 ne sont pas encore publiés.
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
