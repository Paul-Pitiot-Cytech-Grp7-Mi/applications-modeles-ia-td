# Résultats des travaux locaux

Mesures du 20 octobre 2026. Environnement : Python 3.13.13, PyTorch 2.14.1,
torchvision 0.29.1, timm 1.0.30, marimo 0.25.1 ; installation `uv sync --locked`.
Les versions et dépendances du cours sont conservées. Les expériences utilisent MPS sur cette machine
avec 16 Go de mémoire ; les démonstrations ImageNet de l'étape 2 utilisent le CPU.
Les temps sont indicatifs et dépendent de la charge de la machine, du lot et du prétraitement.

## TP 1 — Oxford Pets

Les sept exercices sont complétés : suppression de tête, HOG + histogrammes, gel du backbone,
optimiseur à deux learning rates, époque d'entraînement, paires de confusions et Grad-CAM.
Les réponses et la fiche de décision sont renseignées dans le notebook, avec des mesures calculées.

Le protocole reprend le cours : graine 0, 37 races, 30 images d'entraînement, 10 de validation
et 15 de test par race, soit **1 110 / 370 / 555 images**. Les chemins des trois ensembles sont disjoints,
et un audit SHA-256 n'a trouvé aucun doublon exact entre eux.
Après une interruption du serveur Oxford, les archives ont été récupérées via un miroir à révision fixe
et leurs MD5 comparés avec les références torchvision : les deux archives correspondent exactement.
La commande de repli et les références sont dans `scripts/preparer_oxford_miroir.py`.

Comparaison sur validation uniquement :

| Méthode | Accuracy validation | Résolution |
|---|---:|---:|
| HOG + couleur + SVM, C = 10 choisi parmi 1/10/100 | 15,1 % | 128 px |
| ResNet-18 + régression logistique, C = 0,5 | 92,4 % | 224 px |
| EfficientNet-B0 + régression logistique, C = 0,5 | 94,6 % | 224 px |
| DeiT-tiny + régression logistique, C = 0,5 | 91,4 % | 224 px |
| EfficientNet-B0, tête seule, 3 époques | 75,9 % | 160 px |
| EfficientNet-B0, 2 étages dégelés, 3 époques | 76,8 % | 160 px |

Les deux entraînements utilisent LR tête `3e-3`, LR backbone `3e-4`, AdamW, `weight_decay=1e-4`,
`label_smoothing=0.1`, augmentation identique, lots de 32 et graine 0. Les durées d'entraînement avec suivi
de validation sont **40,1 s** et **70,9 s**. La sélection préétablie compare la dernière époque de chaque
configuration ; elle retient deux étages avant toute mesure sur le test.
Le gain de 0,8 point ne démontre pas une supériorité statistique et coûte ici environ 31 secondes supplémentaires.
Le fine-tuning à 160 px reste nettement inférieur aux embeddings à 224 px sur validation. La résolution,
l'augmentation, le dropout/stochastic depth et la mise à jour des statistiques BatchNorm du backbone gelé
diffèrent de l'extraction en mode évaluation ; cette expérience ne permet pas d'isoler leurs effets respectifs.

Mesure finale sur le test réservé, sans nouveau réglage :

| Méthode figée sur validation | Accuracy test |
|---|---:|
| HOG + couleur + SVM | 10,3 % |
| EfficientNet-B0, 2 étages dégelés | **79,5 %** (441 / 555) |

L'intervalle normal approximatif à 95 % est **[76,1 % ; 82,8 %]** pour le modèle retenu.
L'inférence par lot, lecture et prétraitement compris, mesure **7,9 ms/image** sur MPS.
Les confusions principales incluent American Pit Bull Terrier → Staffordshire Bull Terrier,
Bengal → Egyptian Mau et Russian Blue → British Shorthair (quatre images chacune).
Grad-CAM montre que des zones du fond peuvent être chaudes même sur une prédiction correcte.
L'astronaute, hors domaine, est néanmoins classé Bengal avec 31,2 % : le softmax ne fournit pas de rejet.

La mini-application a été vérifiée dans Chrome : changement de filtre, bouton d'extraction, dépôt natif
d'une photo, affichage des trois scores et de Grad-CAM, puis dépôt d'un faux PNG.
La photo Birman de démonstration donne Ragdoll 62 %, Birman 24 %, Siamese 9 % : le parcours fonctionne,
mais cet exemple illustre aussi une erreur entre races proches. Le fichier corrompu affiche
« Image illisible. Choisissez un fichier JPEG, PNG ou WebP valide. »

Le rendu complet est dans [l'export HTML du TP 1](__marimo__/tp1_vision.html).

## Brique 1 — Défauts d'acier NEU

Le notebook compare les deux baselines, les embeddings finaux et intermédiaires, les trois fine-tunings,
les budgets d'annotation et les erreurs Grad-CAM. La provenance et l'empreinte de l'archive NEU sont
documentées dans [projet/README.md](projet/README.md).
Les annotations YOLO du miroir ne sont pas utilisées pour cette classification.

Le protocole utilise **180 / 120 / 600 images**, six classes équilibrées et la graine 0.
Le test est fixé en premier par le chargeur du cours. Les essais à 10/30/100 images par classe gardent
la même validation et le même test, avec des ensembles d'entraînement imbriqués.
Un audit SHA-256 n'a trouvé aucun doublon exact entre les partitions pour les trois budgets d'annotation.
L'archive complète contient un doublon exact sous deux noms, sans recouvrement des partitions retenues.

| Méthode, 30 images d'entraînement par classe | Accuracy validation | Accuracy test finale |
|---|---:|---:|
| HOG + couleur + SVM | 92,5 % | 87,3 % |
| HOG + LBP + SVM | 89,2 % | 85,3 % |
| Embeddings finaux EfficientNet-B0 + régression logistique | **100,0 %** | **99,2 %** (595 / 600) |
| Embeddings intermédiaires `features[:6]` moyennés + régression logistique | 98,3 % | 98,8 % |
| Fine-tuning tête seule, 3 époques | 84,2 % | — |
| Fine-tuning 1 étage, 3 époques | 86,7 % | — |
| Fine-tuning 2 étages, 3 époques | 88,3 % | 87,5 % |

C est choisi sur validation parmi 1/10/100 pour les SVM et 0,1/0,5/1 pour les régressions logistiques.
Les embeddings finaux sont retenus à 30 images par classe, avant le test ; le meilleur fine-tuning est
sélectionné séparément sur validation pour son diagnostic Grad-CAM.
Remplacer la couleur par LBP réduit ici le score de validation de 3,3 points. Les activations intermédiaires
n'améliorent pas les embeddings finaux. L'écart entre embeddings finaux et meilleure baseline HOG passe
de 15,8 points à 10 images/classe à 6,7 points à 100 : les annotations supplémentaires aident surtout la baseline.
Les courbes correspondantes sont présentes dans l'export.

Pour la méthode retenue, l'intervalle normal approximatif à 95 % vaut **[98,4 % ; 99,9 %]**,
et l'inférence avec chargement/prétraitement mesure **11,7 ms/image**. Ce score élevé concerne ce
découpage de classification, pas un test de détection ni une ligne industrielle indépendante.
Une seule graine et 120 images de validation limitent la certitude du classement. Des prises de vue proches
peuvent rester corrélées même en l'absence de doublons exacts.

Le rendu complet est dans [l'export HTML de la brique 1](projet/__marimo__/brique1_classification.html).

## TP 2 — Détection sur Construction-PPE

Mesures du 9 novembre 2026, Ultralytics 8.4.175 sur CPU (Apple M1). Données : version du TD de
Construction-PPE (1 132 / 143 / 141 images, 11 classes), dont la provenance est détaillée dans [SUIVI.md](SUIVI.md).
Les cinq TODO (IoU, NMS, boîtes d'un masque, évaluation, courbe des seuils) passent les 31 contrôles fournis.

| Modèle, sur la validation | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|
| Fine-tuning court : 30 % des images, 2 époques, 320 px, 47 s | 0,298 | 0,134 |
| YOLOv8n fourni : 20 époques, 416 px | 0,569 | 0,278 |

Sur la validation, le modèle fourni détecte bien `Person` (AP@0.5 0,887), `vest` (0,846) et `helmet` (0,812),
mais mal les absences : `no_helmet` 0,400, `no_gloves` 0,169, `no_goggle` 0,161, `no_boots` 0,046.
La baseline couleur (HSV, réglages par défaut issus d'une recherche en grille sur la validation) obtient
20,7 % de précision et 11,4 % de rappel sur les casques de la validation.

Les seuils sont fixés sur la validation avant la mesure finale : `no_helmet` au seuil de coût minimal avec
l'hypothèse « un oubli coûte 10 fausses alertes » (0,15), `helmet` au meilleur F1 (0,50).

| Méthode, test réservé | Classe | Seuil | Précision | Rappel | Objets |
|---|---|---:|---:|---:|---:|
| YOLOv8n fourni | `no_helmet` | 0,15 | 24 % | **30 %** [16 % ; 44 %] | 40 |
| YOLOv8n fourni | `helmet` | 0,50 | 94 % | 86 % | 192 |
| Baseline couleur | `helmet` | — | 11 % | 7 % | 192 |

Sur la validation, `no_helmet` donnait 38 % de précision et 53 % de rappel au même seuil : la baisse au test est
importante, mais 45 et 40 objets laissent des intervalles larges. Plusieurs oublis sont des boîtes posées sur la
bonne tête mais trop décalées (IoU < 0,5). Inférence : environ 25 ms par image à 416 px sur CPU. Le modèle
n'est pas déployable en l'état pour l'alerte « sans casque ». L'étape 11 (NEU-DET en détection) n'a pas été
exécutée : la copie locale de NEU-DET n'a pas d'annotations `.xml`.

Le rendu complet est dans [l'export HTML du TP 2](__marimo__/tp2_detection.html).

## TP 3 — Séries temporelles ETTh1 et SKAB

Découpage chronologique 12 / 4 / 4 mois, normalisation avec les statistiques de l'entraînement, fenêtres de
96 heures pour prévoir 24 heures, graine 0, réseaux entraînés 6 époques sur MPS.
Les huit TODO passent les 29 contrôles fournis.

| Prévision de OT, test | MAE (°C) | Paramètres | Entraînement |
|---|---:|---:|---:|
| Régression linéaire Ridge (α = 10) | **1,146** | 2 328 | < 0,01 s |
| PatchTST, normalisation par fenêtre | 1,191 | 85 656 | 7,4 s |
| TCN, normalisation par fenêtre | 1,192 | 28 920 | 6,9 s |
| LSTM, normalisation par fenêtre | 1,198 | 18 712 | 9,2 s |
| Naïve (dernière valeur) | 1,269 | 0 | — |
| TCN, sans normalisation | 1,437 | 28 920 | 9,8 s |
| Saisonnière (24 h plus tôt) | 1,541 | 0 | — |
| LSTM, sans normalisation | 1,770 | 18 712 | 11,8 s |
| PatchTST, sans normalisation | 2,298 | 85 656 | 10,1 s |

Le test (hiver 2017-2018, 4,8 °C en moyenne) est bien plus froid que l'entraînement (17,1 °C) : la normalisation
par fenêtre compte plus que l'architecture, et la Ridge reste la meilleure.

Détection d'anomalies injectées (237 fenêtres de test de 48 heures, dont 60 anormales) : précision moyenne de
0,572 pour l'autoencodeur, 0,445 pour l'ACP et 0,307 pour l'Isolation Forest (hasard : 0,253). Avec l'hypothèse
« une panne coûte 50 déplacements », le seuil retenu sur la validation est le centile 19 de ses scores ; au test,
il donne 154 fausses alertes et 2 fenêtres anormales manquées. Un seuil limité à deux alertes par semaine n'en
déclenche que 0,8 par semaine au test : les scores n'ont pas la même queue de distribution sur les deux périodes.
Le capteur figé est l'anomalie la plus discrète.

Brique SKAB (`valve1`, étape 9 fournie) : l'autoencodeur obtient la meilleure précision moyenne avec les deux
protocoles (0,755 avec l'enregistrement sans anomalie, 0,946 avec le début de chaque expérience).

Le rendu complet est dans [l'export HTML du TP 3](__marimo__/tp3_series_temporelles.html).

## Vérifications et limites

Les tests fournis sont inchangés. Les tests de régression couvrent notamment les données grises/RGBA,
le chargeur vide, les confusions sans erreur, le gel des paramètres et la préservation de l'état et des gradients
par Grad-CAM, le retrait des crochets après exception, la sélection sur validation, les textes de résultats
et le contrôle des exports en erreur ou obsolètes.

Les deux notebooks ont aussi été exécutés entièrement en mode synthétique (`TP_MODE_TEST=1`, `TP_AUTO=1`,
`HF_HUB_OFFLINE=1`). Ces sorties techniques restent dans `sorties/` et ne remplacent pas les résultats réels.
Les exports réels et synthétiques ne contiennent aucune erreur de cellule. Les exports versionnés sont
contrôlés contre le corps exécuté du code source, en tenant compte de la sérialisation de marimo.
Les commandes exactes de tests, compilation et contrôle sont consignées dans [SUIVI.md](SUIVI.md).

Les TD 2 et 3 sont traités ci-dessus ; le sujet du projet et la brique 2 restent à traiter,
et les TD 4 à 6 ne sont pas encore publiés. Les extensions explicitement facultatives de l'étape 11
(fine-tuning DeiT et augmentations renforcées) ne font pas partie de ce périmètre.
Les deux livrables restent des prototypes pédagogiques : une mise en service nécessiterait notamment
des données indépendantes, une politique de rejet et des critères métier. Aucun envoi distant n'a été réalisé.
