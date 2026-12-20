import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="Usine 4.0 - Classification des défauts", auto_download=["html"])


@app.cell(hide_code=True)
def _():
    import json
    import sys
    import time
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    sys.path.insert(0, str(Path(mo.notebook_dir()).parent / "outils"))
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    return LogisticRegression, SVC, StandardScaler, json, make_pipeline, mo, nn, np, plt, time, torch, tp


@app.cell(hide_code=True)
def _(mo, tp):
    mo.md(f"""
    # Usine 4.0 - Brique 1 : classifier les défauts d'acier

    **Question métier :** reconnaître un des six défauts NEU avec seulement 30 images annotées par type.
    Le protocole garde 20 images de validation et 100 images de test par classe. Les expériences à 10 et
    100 images d'entraînement servent à mesurer l'effet du budget d'annotation ; le choix principal reste à 30.

    La baseline HOG + couleur est comparée à HOG + LBP, aux embeddings finaux et intermédiaires
    d'EfficientNet-B0, puis au fine-tuning de 0, 1 ou 2 étages à 160 px, trois époques chacun.
    Tous les réglages utilisent la validation. Le test est réservé à la cellule de mesure finale.

    **Mode : {'contrôle synthétique, sans valeur de performance métier' if tp.MODE_TEST else 'données réelles NEU-DET'}.**
    Appareil : **{tp.appareil()}**. Graines : **0**.
    Les fonctions du TP 1 sont recopiées dans ce notebook comme demandé par l'énoncé.
    """)
    return


@app.cell
def methode_texture(np):
    from skimage.feature import hog as _hog, local_binary_pattern as _lbp

    def descripteurs_texture(image):
        """HOG (1764) et histogramme LBP uniforme (10), sur une image grise 128 × 128."""
        gris = np.asarray(image.convert("L").resize((128, 128)))
        contours = _hog(gris / 255.0, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
        lbp = _lbp(gris, P=8, R=1, method="uniform")
        texture, _ = np.histogram(lbp, bins=np.arange(11))
        return np.concatenate([contours, texture / texture.sum()])

    return (descripteurs_texture,)


@app.function
def choisir_sur_validation(x_train, y_train, x_val, y_val, constructeur, valeurs):
    """Choisit C uniquement sur validation ; en cas d'égalité, garde le premier candidat."""
    meilleur, meilleur_score, meilleur_c = None, -1.0, None
    for c in valeurs:
        candidat = constructeur(c).fit(x_train, y_train)
        score = float(candidat.score(x_val, y_val))
        if score > meilleur_score:
            meilleur, meilleur_score, meilleur_c = candidat, score, c
    if meilleur is None:
        raise ValueError("Il faut au moins une valeur candidate.")
    return meilleur, meilleur_score, meilleur_c


@app.cell(hide_code=True)
def _(mo):
    bouton_validation_neu = mo.ui.run_button(label="Calculer ou recharger les expériences de validation NEU")
    bouton_validation_neu
    return (bouton_validation_neu,)


@app.cell
def _(
    LogisticRegression, SVC, StandardScaler, bouton_validation_neu, creer_optimiseur,
    descripteurs_classiques, descripteurs_texture, json, make_pipeline, mo, nn, np,
    retirer_tete, time, torch, tp,
):
    _cache = tp.charger_cache("brique1_validation")
    mo.stop(not (tp.lance(bouton_validation_neu) or _cache is not None),
            mo.md("Lancez les expériences. Les données doivent être dans `donnees/NEU/` (voir README)."))
    try:
        _tr30, _y30, _va30, _yv30, images_test_neu, y_test_neu, classes_neu = tp.charger_neu(
            n_train_par_classe=30, n_val_par_classe=20, n_test_par_classe=100)
    except FileNotFoundError as _erreur:
        mo.stop(True, mo.callout(mo.md(str(_erreur)), kind="warn"))
    _dev = tp.appareil()
    courbes_neu, methodes_neu = [], {}
    for _n in (10, 30, 100):
        _tr, _yt, _va, _yv, _te, _ye, _noms = tp.charger_neu(
            n_train_par_classe=_n, n_val_par_classe=20, n_test_par_classe=100)
        _nom_cache = f"brique1_descripteurs_{_n}"
        _f = tp.charger_cache(_nom_cache)
        if _f is None:
            _debut = time.perf_counter()
            _ds_tr = tp.DatasetImages(_tr, _yt, tp.transformation(224))
            _ds_va = tp.DatasetImages(_va, _yv, tp.transformation(224))
            _f = {}
            for _nom, _fonction in (("HOG + couleur", descripteurs_classiques), ("HOG + LBP", descripteurs_texture)):
                _f[_nom + " tr"] = np.stack([_fonction(_ds_tr.image_brute(i)) for i in range(len(_ds_tr))])
                _f[_nom + " va"] = np.stack([_fonction(_ds_va.image_brute(i)) for i in range(len(_ds_va))])
            for _nom in ("Embeddings finaux", "Embeddings intermédiaires"):
                _m = tp.charger_modele("efficientnet_b0")
                if _nom == "Embeddings finaux":
                    _m = retirer_tete(_m)
                else:
                    _m = nn.Sequential(_m.features[:6], nn.AdaptiveAvgPool2d(1), nn.Flatten())
                _f[_nom + " tr"] = tp.extraire_embeddings(_m, _ds_tr)
                _f[_nom + " va"] = tp.extraire_embeddings(_m, _ds_va)
            _f["durée (s)"] = time.perf_counter() - _debut
            tp.sauver_cache(_nom_cache, **_f)
        for _nom in ("HOG + couleur", "HOG + LBP", "Embeddings finaux", "Embeddings intermédiaires"):
            if _nom.startswith("HOG"):
                _constructeur = lambda c: make_pipeline(StandardScaler(), SVC(C=c, kernel="rbf"))
                _valeurs = (1, 10, 100)
            else:
                _constructeur = lambda c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))
                _valeurs = (0.1, 0.5, 1)
            _clf, _score, _c = choisir_sur_validation(_f[_nom + " tr"], _yt, _f[_nom + " va"], _yv,
                                                    _constructeur, _valeurs)
            courbes_neu.append({"images / classe": _n, "méthode": _nom, "accuracy validation": _score, "C": _c})
            if _n == 30:
                methodes_neu[_nom] = _clf
    resultats_neu = [r for r in courbes_neu if r["images / classe"] == 30]
    essais_ft_neu = []
    for _etages in (0, 1, 2):
        _suffixe = "_test" if tp.MODE_TEST else ""
        _chemin = tp.SORTIES / f"brique1_ft_{_etages}{_suffixe}.pt"
        if not _chemin.exists():
            tp.fixer_graine(0)
            _m = tp.charger_modele("efficientnet_b0")
            _m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, len(classes_neu)))
            _m = geler_backbone(_m, _etages).to(_dev)
            _ds_tr = tp.DatasetImages(_tr30, _y30, tp.transformation(160, augmentation=True), pre_redim=184)
            _ds_va = tp.DatasetImages(_va30, _yv30, tp.transformation(160), pre_redim=184)
            _chargeur = torch.utils.data.DataLoader(_ds_tr, batch_size=32, shuffle=True, num_workers=0)
            _opt = creer_optimiseur(_m, 3e-3, 3e-4)
            _hist = {"étages": _etages, "perte": [], "accuracy": []}
            _debut = time.perf_counter()
            for _ep in range(3):
                _hist["perte"].append(entrainer_une_epoque(_m, _chargeur, _opt,
                                                         nn.CrossEntropyLoss(label_smoothing=0.1), _dev))
                _pred, _ = tp.predire(_m, _ds_va)
                _hist["accuracy"].append(float(np.mean(_pred == np.asarray(_yv30))))
                print(f"NEU, {_etages} étage(s), époque {_ep + 1}/3 : validation={_hist['accuracy'][-1]:.3%}")
            _hist["durée (s)"] = time.perf_counter() - _debut
            torch.save({"etat": {k: v.detach().cpu().clone() for k, v in _m.state_dict().items()},
                        "historique": _hist}, _chemin)
        else:
            _hist = torch.load(_chemin, map_location="cpu")["historique"]
        essais_ft_neu.append(_hist)
        resultats_neu.append({"images / classe": 30, "méthode": f"Fine-tuning {_etages} étage(s)",
                             "accuracy validation": _hist["accuracy"][-1], "C": "-"})
    _retenu = max(essais_ft_neu, key=lambda h: h["accuracy"][-1])
    etages_retenus_neu = _retenu["étages"]
    choix_neu = max(resultats_neu, key=lambda r: r["accuracy validation"])["méthode"]
    _m = tp.charger_modele("efficientnet_b0")
    _m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, len(classes_neu)))
    _sauvegarde = torch.load(tp.SORTIES / f"brique1_ft_{etages_retenus_neu}{_suffixe}.pt", map_location="cpu")
    _m.load_state_dict(_sauvegarde["etat"])
    geler_backbone(_m, etages_retenus_neu)
    modele_neu = _m.to(_dev).eval()
    tp.sauver_cache("brique1_validation", tableau=json.dumps(resultats_neu, ensure_ascii=False),
                    courbes=json.dumps(courbes_neu, ensure_ascii=False))
    mo.vstack([mo.md("## Comparaison à 30 images par classe - validation uniquement"),
               tp.tableau(resultats_neu, mo), mo.md(f"**Choix principal sur validation : {choix_neu}.**")])
    return (
        choix_neu, classes_neu, courbes_neu, essais_ft_neu, etages_retenus_neu,
        images_test_neu, methodes_neu, modele_neu, resultats_neu, y_test_neu,
    )


@app.cell(hide_code=True)
def _(courbes_neu, essais_ft_neu, mo, plt, resultats_neu):
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for _nom in dict.fromkeys(r["méthode"] for r in courbes_neu):
        _lignes = [r for r in courbes_neu if r["méthode"] == _nom]
        _axes[0].plot([r["images / classe"] for r in _lignes],
                      [r["accuracy validation"] for r in _lignes], marker="o", label=_nom)
    _axes[0].set_xlabel("Images d'entraînement par classe")
    _axes[0].set_ylabel("Accuracy de validation")
    _axes[0].set_xticks([10, 30, 100])
    _axes[0].legend(fontsize=7)
    for _h in essais_ft_neu:
        _axes[1].plot([1, 2, 3], _h["accuracy"], marker="o", label=f"{_h['étages']} étage(s)")
    _axes[1].set_xlabel("Époque (30 images par classe)")
    _axes[1].set_ylabel("Accuracy de validation")
    _axes[1].legend()
    _fig.tight_layout()
    _couleur = next(r for r in resultats_neu if r["méthode"] == "HOG + couleur")
    _lbp = next(r for r in resultats_neu if r["méthode"] == "HOG + LBP")
    _final = next(r for r in resultats_neu if r["méthode"] == "Embeddings finaux")
    _intermediaire = next(r for r in resultats_neu if r["méthode"] == "Embeddings intermédiaires")
    _ecarts = {}
    for _n in (10, 100):
        _dl = next(r["accuracy validation"] for r in courbes_neu
                   if r["images / classe"] == _n and r["méthode"] == "Embeddings finaux")
        _baseline = max(r["accuracy validation"] for r in courbes_neu
                        if r["images / classe"] == _n and r["méthode"].startswith("HOG"))
        _ecarts[_n] = 100 * (_dl - _baseline)
    mo.vstack([_fig, mo.md(f"""
    **Analyse :** remplacer la couleur par LBP change le score à 30 images/classe de
    **{100 * (_lbp['accuracy validation'] - _couleur['accuracy validation']):+.1f} points**.
    Les trois histogrammes RGB sont redondants sur ces images grises ; LBP apporte une description
    des textures locales. Les activations intermédiaires (112 dimensions, moyenne spatiale après `features[:6]`)
    permettent de tester le transfert de motifs moins spécifiques à ImageNet, face aux 1280 dimensions finales.
    À 30 images/classe, elles donnent **{_intermediaire['accuracy validation']:.1%}**, contre
    **{_final['accuracy validation']:.1%}** pour les embeddings finaux : la couche plus basse n'améliore
    donc pas ce résultat. L'écart entre les embeddings finaux et la meilleure baseline HOG passe de
    **{_ecarts[10]:+.1f} points** à 10 images/classe à **{_ecarts[100]:+.1f} points** à 100.
    Les annotations supplémentaires aident surtout la baseline sur ce découpage.
    Les courbes mesurent cet effet sans consulter le test.
    Avec 120 images de validation, les petits écarts restent incertains ; une seule graine ne permet pas
    de les attribuer avec certitude à la méthode. Les augmentations et la résolution sont fixes pour les trois fine-tunings.
    """)])
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_test_neu = mo.ui.run_button(label="Mesure finale sur le test NEU réservé")
    bouton_test_neu
    return (bouton_test_neu,)


@app.cell
def _(
    bouton_test_neu, choix_neu, classes_neu, descripteurs_classiques, descripteurs_texture,
    etages_retenus_neu, images_test_neu, json, methodes_neu, mo, modele_neu, nn, np,
    resultats_neu, retirer_tete, time, torch, tp, y_test_neu,
):
    import hashlib as _hashlib

    # Une nouvelle sélection de validation dispose d'une mesure distincte ; une réouverture recharge la mesure.
    _suffixe = "_test" if tp.MODE_TEST else ""
    _poids = tp.SORTIES / f"brique1_ft_{etages_retenus_neu}{_suffixe}.pt"
    _signature = _hashlib.sha256(_poids.read_bytes() + json.dumps(resultats_neu).encode()).hexdigest()
    _nom_cache = "brique1_test_" + _signature[:16]
    _cache = tp.charger_cache(_nom_cache)
    mo.stop(not (tp.lance(bouton_test_neu) or _cache is not None),
            mo.md("Terminez le choix sur validation, puis lancez la mesure finale."))
    ds_test_neu = tp.DatasetImages(images_test_neu, y_test_neu, tp.transformation(160), pre_redim=184)
    if _cache is None:
        _ds224 = tp.DatasetImages(images_test_neu, y_test_neu, tp.transformation(224))
        _lignes, _predictions = [], {}
        for _nom, _clf in methodes_neu.items():
            _debut = time.perf_counter()
            if _nom.startswith("HOG"):
                _fonction = descripteurs_texture if _nom == "HOG + LBP" else descripteurs_classiques
                _x = np.stack([_fonction(_ds224.image_brute(i)) for i in range(len(_ds224))])
            else:
                _m = tp.charger_modele("efficientnet_b0")
                _m = retirer_tete(_m) if _nom == "Embeddings finaux" else nn.Sequential(
                    _m.features[:6], nn.AdaptiveAvgPool2d(1), nn.Flatten())
                _x = tp.extraire_embeddings(_m, _ds224)
            _predictions[_nom] = _clf.predict(_x)
            _lignes.append({"méthode": _nom, "accuracy test": float(np.mean(_predictions[_nom] == np.asarray(y_test_neu))),
                            "ms / image (chargement compris)": (time.perf_counter() - _debut) / len(y_test_neu) * 1000})
        _nom_ft = f"Fine-tuning {etages_retenus_neu} étage(s)"
        _debut = time.perf_counter()
        _predictions[_nom_ft], _ = tp.predire(modele_neu, ds_test_neu)
        _lignes.append({"méthode": _nom_ft, "accuracy test": float(np.mean(_predictions[_nom_ft] == np.asarray(y_test_neu))),
                        "ms / image (chargement compris)": (time.perf_counter() - _debut) / len(y_test_neu) * 1000})
        tp.sauver_cache(_nom_cache, tableau=json.dumps(_lignes, ensure_ascii=False),
                        prediction=_predictions[choix_neu], prediction_ft=_predictions[_nom_ft])
        _cache = tp.charger_cache(_nom_cache)
    tableau_test_neu = json.loads(str(_cache["tableau"]))
    pred_neu, pred_ft_neu = _cache["prediction"], _cache["prediction_ft"]
    matrice_neu, _fig = tp.matrice_confusion(y_test_neu, pred_neu, classes_neu, taille=5)
    mo.vstack([mo.md(f"## Test réservé : {len(y_test_neu)} images - choix figé : {choix_neu}"),
               tp.tableau(tableau_test_neu, mo), _fig])
    return ds_test_neu, matrice_neu, pred_ft_neu, pred_neu, tableau_test_neu


@app.cell(hide_code=True)
def _(classes_neu, ds_test_neu, grad_cam, matrice_neu, mo, modele_neu, np, pred_ft_neu, tp, y_test_neu):
    _paires = paires_les_plus_confondues(matrice_neu, classes_neu)
    _erreurs = np.flatnonzero(pred_ft_neu != np.asarray(y_test_neu))
    _justes = np.flatnonzero(pred_ft_neu == np.asarray(y_test_neu))
    _indices = list(_erreurs[:4]) + list(_justes[:2])
    _images, _titres = [], []
    for _i in _indices:
        _x, _ = ds_test_neu[_i]
        _carte = grad_cam(modele_neu, modele_neu.features[-1], _x[None].to(tp.appareil()))
        _images.extend([tp.denormaliser(_x), tp.superposer(tp.denormaliser(_x), _carte)])
        _titre = f"réel : {classes_neu[y_test_neu[_i]]}\nprédit : {classes_neu[pred_ft_neu[_i]]}"
        _titres.extend(["Image - " + _titre, "Grad-CAM - " + _titre])
    _constat = ("Contrôle synthétique : ces cartes ne renseignent pas sur des défauts réels. " if tp.MODE_TEST else
                "Sur les erreurs inclusion → scratches affichées, la zone chaude couvre des régions sombres "
                "allongées ou leur voisinage, parfois près d'un bord ; sur crazing correctement prédit, elle "
                "recouvre une partie de la texture fissurée. Ces observations n'établissent pas que toute la "
                "zone de défaut est utilisée. ")
    mo.vstack([mo.md("## Erreurs et Grad-CAM\n\n" + ("\n".join(f"- {a} → {b} : {n}" for a, b, n in _paires)
                                                       or "Aucune confusion sur ce test.")),
               tp.grille(_images, _titres, n_col=4, taille=2.5),
               mo.md(_constat + "Les cartes expliquent le meilleur fine-tuning, même si un classifieur classique ou des embeddings "
                     "sont retenus. Leur résolution 5 × 5 ne localise pas précisément le défaut. Un chevauchement visuel "
                     "ne suffit pas à établir une causalité ; des masquages contrôlés et des annotations de région "
                     "permettraient de vérifier un éventuel recours au fond.")])
    return


@app.cell(hide_code=True)
def _(choix_neu, essais_ft_neu, mo, np, tableau_test_neu, tp, y_test_neu):
    _retenu = next(r for r in tableau_test_neu if r["méthode"] == choix_neu)
    _baseline = next(r for r in tableau_test_neu if r["méthode"] == "HOG + LBP")
    _p = _retenu["accuracy test"]
    _delta = 1.96 * np.sqrt(_p * (1 - _p) / len(y_test_neu))
    _duree = sum(h["durée (s)"] for h in essais_ft_neu)
    mo.md(f"""
    ## Fiche de décision

    | Rubrique | Réponse |
    |---|---|
    | Problème métier | Identifier le type d'un défaut de surface parmi six classes connues |
    | Données | NEU-DET, 30/20/100 images par classe pour entraînement/validation/test, graine 0 |
    | Baseline HOG + LBP | Accuracy test : {_baseline['accuracy test']:.1%} |
    | Méthode retenue | {choix_neu}, choisie uniquement sur validation à 30 images par classe |
    | Accuracy test et intervalle à 95 % approximatif | {_p:.1%}, [{max(0, _p - _delta):.1%} ; {min(1, _p + _delta):.1%}] |
    | Coût | 180 annotations d'entraînement ; trois fine-tunings : {_duree:.1f} s ; inférence mesurée avec lecture et prétraitement : {_retenu['ms / image (chargement compris)']:.1f} ms/image ; appareil {tp.appareil()} |
    | Cas d'échec | Textures proches, défauts de faible contraste, plusieurs défauts sur une même image |
    | Le transfert est-il justifié ? | Décision fondée sur la validation et le coût ; les scores test servent seulement au bilan final. Une seule graine et 120 images de validation limitent la certitude du classement. |
    | Déployable ? | Prototype de classification de défauts déjà cadrés. Il manque un jeu de pièces saines, un mécanisme de rejet, des coûts d'erreur métier, des données de ligne indépendantes et une mesure de latence en conditions réelles. |

    L'accuracy convient à ce test équilibré ; un suivi industriel déséquilibré devra aussi mesurer le rappel
    par défaut et le F1 macro. Les variantes à 10/100 images et les cartes Grad-CAM ne modifient pas le choix
    après la mesure finale. Aucun score synthétique ne doit être interprété comme une performance NEU.
    """)
    return


@app.cell
def exercice_tete(nn):
    def retirer_tete(modele):
        """Remplace la couche de classification par nn.Identity() et renvoie le modèle."""
        for nom in ("fc", "classifier", "head"):
            if hasattr(modele, nom):
                setattr(modele, nom, nn.Identity())
                return modele
        raise ValueError("Tête inconnue : attendu fc, classifier ou head.")
    return (retirer_tete,)


@app.cell
def exercice_descripteurs(np):
    from skimage.color import rgb2gray
    from skimage.feature import hog

    def descripteurs_classiques(image):
        """image : PIL.Image -> vecteur numpy de longueur 1812 (HOG + histogrammes de couleur)."""
        rgb = np.asarray(image.convert("RGB").resize((128, 128)))
        contours = hog(rgb2gray(rgb), orientations=9, pixels_per_cell=(16, 16),
                       cells_per_block=(2, 2))
        histogrammes = []
        for canal in range(3):
            comptes, _ = np.histogram(rgb[:, :, canal], bins=16, range=(0, 256))
            histogrammes.append(comptes / comptes.sum())
        return np.concatenate([contours, *histogrammes])
    return (descripteurs_classiques,)


@app.function
def geler_backbone(modele, n_etages_degeles):
    """Gèle tout sauf les n derniers étages de modele.features et modele.classifier. Renvoie le modèle."""
    if not isinstance(n_etages_degeles, int) or not 0 <= n_etages_degeles <= len(modele.features):
        raise ValueError("Le nombre d'étages doit être un entier entre 0 et la profondeur du backbone.")
    for parametre in modele.parameters():
        parametre.requires_grad_(False)
    if n_etages_degeles:
        for parametre in modele.features[-n_etages_degeles:].parameters():
            parametre.requires_grad_(True)
    for parametre in modele.classifier.parameters():
        parametre.requires_grad_(True)
    return modele


@app.cell
def exercice_optimiseur(torch):
    def creer_optimiseur(modele, lr_tete, lr_backbone):
        """Renvoie un AdamW avec un learning rate pour la tête et un autre pour le backbone dégelé."""
        tete = [p for p in modele.classifier.parameters() if p.requires_grad]
        ids_tete = {id(p) for p in modele.classifier.parameters()}
        backbone = [p for p in modele.parameters() if p.requires_grad and id(p) not in ids_tete]
        groupes = [{"params": tete, "lr": lr_tete}]
        if backbone:
            groupes.append({"params": backbone, "lr": lr_backbone})
        return torch.optim.AdamW(groupes, weight_decay=1e-4)
    return (creer_optimiseur,)


@app.function
def entrainer_une_epoque(modele, chargeur, optimiseur, critere, appareil):
    """Entraîne le modèle sur un passage complet du chargeur. Renvoie la perte moyenne (float)."""
    modele.train()
    perte_totale, n_exemples = 0.0, 0
    for x, y in chargeur:
        x, y = x.to(appareil), y.to(appareil)
        optimiseur.zero_grad(set_to_none=True)
        perte = critere(modele(x), y)
        perte.backward()
        optimiseur.step()
        perte_totale += perte.item() * len(y)
        n_exemples += len(y)
    if not n_exemples:
        raise ValueError("Le chargeur d'entraînement est vide.")
    return perte_totale / n_exemples


@app.function
def paires_les_plus_confondues(matrice, noms, k=5):
    """matrice[i, j] = nombre d'images de classe i prédites j. Renvoie [(nom_i, nom_j, nombre), ...]."""
    if k < 0:
        raise ValueError("k doit être positif ou nul.")
    paires = [(noms[i], noms[j], int(matrice[i, j]))
              for i in range(len(noms)) for j in range(len(noms))
              if i != j and matrice[i, j] > 0]
    return sorted(paires, key=lambda paire: paire[2], reverse=True)[:k]


@app.cell
def exercice_gradcam(torch):
    def grad_cam(modele, couche, image, classe=None):
        """image : tenseur (1, 3, H, W). Renvoie une carte numpy (h, w) dans [0, 1] pour `classe`
        (par défaut, la classe prédite)."""
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("Grad-CAM attend une seule image (1, C, H, W).")
        activations = []

        def observer(_module, _entree, sortie):
            activations.append(sortie)

        modes = [(module, module.training) for module in modele.modules()]
        crochet = couche.register_forward_hook(observer)
        try:
            modele.eval()
            # Une entrée différentiable permet aussi d'expliquer un backbone entièrement gelé.
            with torch.enable_grad():
                scores = modele(image.detach().requires_grad_(True))
                cible = int(scores[0].argmax()) if classe is None else int(classe)
                if not 0 <= cible < scores.shape[1]:
                    raise ValueError("Indice de classe hors limites.")
                if not activations:
                    raise ValueError("La couche observée n'est pas utilisée par ce modèle.")
                activation = activations[-1]
                gradients = torch.autograd.grad(scores[0, cible], activation)[0]
                poids = gradients.mean(dim=(2, 3), keepdim=True)
                carte = (poids * activation).sum(dim=1)[0].relu()
                carte = carte - carte.min()
                carte = carte / (carte.max() + 1e-8)
                return carte.detach().float().cpu().numpy()
        finally:
            crochet.remove()
            for module, mode in modes:
                module.training = mode
    return (grad_cam,)


if __name__ == "__main__":
    app.run()
