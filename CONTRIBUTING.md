# Guide de contribution

## Périmètre et organisation

- Lire le README, l'énoncé concerné et les consignes des sous-dossiers avant toute modification.
- Garder un notebook marimo par séance (`tp*.py`) et par brique du projet (`projet/brique*.py`).
- Conserver `outils/`, les modèles fournis et les énoncés comme références pédagogiques. Ajouter les tests de régression dans `tests/` plutôt que modifier les tests fournis.
- Limiter chaque changement à un besoin explicite. Préférer une solution simple, lisible et cohérente avec les conventions existantes.

## Environnement reproductible

- Installer avec `uv sync --locked` et exécuter les commandes avec `uv run --locked` depuis la racine.
- Conserver `.python-version` et `uv.lock`. Justifier tout changement de dépendance ; ne pas ajouter de bibliothèque lorsqu'une dépendance existante suffit.
- Fixer les graines des expériences. Documenter les données, les découpages, les hyperparamètres, les versions et le matériel utilisé.
- Garder données, poids téléchargés, caches et checkpoints dans les dossiers ignorés par Git. Ne jamais versionner de secret, jeton ou identifiant personnel.

## Qualité du code et des expériences

- Nommer clairement les fonctions et variables ; documenter les formes de tenseurs, les unités et les hypothèses utiles.
- Dans marimo, définir chaque variable publique dans une seule cellule. Préfixer les variables temporaires par `_` pour les garder locales.
- Séparer entraînement, validation et test. Choisir les méthodes et hyperparamètres sur la validation, puis évaluer une seule fois sur le test réservé.
- Distinguer explicitement données réelles et données synthétiques. Ne jamais présenter un contrôle technique comme une mesure de performance métier.
- Mettre les calculs longs derrière un bouton et sauvegarder leurs résultats. Signaler les caches absents ou incompatibles plutôt que produire des scores trompeurs.
- Nettoyer les ressources temporaires et les crochets PyTorch, y compris lorsqu'une exception survient.

## Vérifications avant revue

- Exécuter `uv run --locked python -m unittest discover -s tests -v`.
- Contrôler les notebooks : `uv run --locked marimo check --strict tp1_vision.py projet/brique1_classification.py`.
- Vérifier une exécution complète hors ligne avec `TP_MODE_TEST=1 TP_AUTO=1` ; exporter vers `sorties/` pour ne pas remplacer les résultats réels par des résultats synthétiques.
- Exécuter les expériences réelles concernées et conserver leurs exports HTML dans `__marimo__/`. Inspecter les tableaux, figures, messages et interactions modifiés.
- Ne pas supprimer un test en échec, affaiblir une assertion ou désactiver un contrôle pour obtenir un résultat favorable. Documenter séparément un défaut préexistant ou une donnée manquante.
- Relire `git diff --check`, le diff complet et l'état Git. Vérifier qu'aucun fichier volumineux ou résultat temporaire n'est ajouté par erreur.

## Collaboration et livraison

- Préserver les modifications présentes avant de commencer ; ne pas réinitialiser, écraser ou supprimer le travail d'un autre contributeur.
- Faire des commits ciblés, avec un message décrivant le changement et son intention. Décrire dans la revue le problème résolu, le comportement obtenu et les vérifications réellement exécutées.
- Pour une tâche longue, tenir `SUIVI.md` à jour avec le périmètre, les critères de réussite, les commandes et les limites restantes.
- Ne pas lancer `recuperer_td.py` pendant une revue : ce script crée des commits, fusionne et pousse automatiquement. Examiner les nouveautés séparément.
- Ne pas publier, déployer, fusionner ou effectuer une opération destructive sans accord explicite du responsable du dépôt.
