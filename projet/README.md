# Projet Usine 4.0

Le sujet, l'organisation et la notation sont dans [`SUJET.md`](SUJET.md).

Les notebooks du projet se rangent ici, organisés comme vous le souhaitez. Pour en démarrer un, vous pouvez
copier `brique_modele.py` et l'ouvrir avec `marimo edit projet/<nom du fichier>.py` depuis la racine du dépôt.
Remplacez ce fichier par votre propre README : il doit dire dans quel ordre lancer vos notebooks.

## Brique 1 complétée

Ouvrir depuis la racine :

```bash
uv run --locked marimo edit projet/brique1_classification.py
```

Le notebook compare HOG + couleur, HOG + LBP, embeddings finaux/intermédiaires d'EfficientNet-B0 et
fine-tuning de 0/1/2 étages. Les courbes à 10/30/100 images par type utilisent uniquement la validation.
Le choix principal garde le budget de 30 images par type ; le test de 100 images par type reste à part
jusqu'au bilan final. Les calculs sont derrière des boutons et leurs résultats sont conservés localement.
Les fonctions du TP 1 sont recopiées conformément au modèle du cours et testées dans les deux notebooks.

Les résultats réels et les figures sont dans `projet/__marimo__/brique1_classification.html` et leur synthèse
dans [RESULTATS.md](../RESULTATS.md). Le découpage utilisé (`n_test_par_classe=100`, `n_val_par_classe=20`,
graine 0) est celui de `tp.decoupage_neu()`, imposé pour tout le projet par [`SUJET.md`](SUJET.md).

## Données NEU utilisées

La source officielle est le [groupe de Kechen Song à Northeastern University](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm).
L'exécution locale utilise les 1 800 images de [cette archive publique NEU-DET](https://github.com/raoke0/NEU-DETdataset),
révision `a759242a9aab8739d63674af481b1976ac8ad416`, copiées dans `donnees/NEU/`.
Cette copie contient des annotations YOLO `.txt`, sans XML. Elles ne sont pas utilisées par la classification.
L'étape 11 du TD 2 attend des `.xml` : `uv run --locked python scripts/neu_yolo_vers_voc.py` les reconstruit
dans `donnees/NEU/annotations_voc/` à partir des `.txt`, sans modifier l'archive.
Empreinte SHA-256 de l'archive utilisée :
`eec896b46f68e202d5760181f76f772ddafceaa27507447764e6819a0bb80fd1`.

Sur macOS (ou avec un `tar` fondé sur libarchive), préparation de la même archive :

```bash
mkdir -p donnees/NEU
curl --fail --location https://raw.githubusercontent.com/raoke0/NEU-DETdataset/a759242a9aab8739d63674af481b1976ac8ad416/NEU-DET.7z -o donnees/NEU-DET.7z
tar -xf donnees/NEU-DET.7z -C donnees/NEU
```

Si `tar` ne gère pas le format 7z, extraire l'archive manuellement dans `donnees/NEU/`.
Conserver les noms de classe d'origine, utilisés par le chargeur fourni. Les partitions d'origine de l'archive
sont réunies puis redécoupées avec la graine 0 et le protocole du cours : le résultat n'est donc pas une mesure
sur le découpage de détection de l'archive. Un audit des images utilisées n'a trouvé aucun doublon exact entre
entraînement, validation et test ; des images issues de prises de vue proches peuvent toutefois rester corrélées.
