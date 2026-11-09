"""Compare deux configurations sur la validation et sauvegarde celle retenue.

Usage : uv run --locked python scripts/experiences_tp1.py
Les cellules nommées sont réutilisées par l'API publique marimo, sans exécuter
le notebook complet et sans consulter le jeu de test.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "outils"))
import tp1_vision as notebook
import tp_utils as tp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recalculer", action="store_true", help="Refaire les essais de validation enregistrés.")
    args = parser.parse_args()
    suffixe = "_test" if tp.MODE_TEST else ""
    chemin = tp.SORTIES / f"tp1_finetune{suffixe}.pt"
    essais = tp.charger_cache("tp1_essais_ft")
    if essais is not None and chemin.exists() and not args.recalculer:
        print(str(essais["rapport"]))
        return
    images, y, val, y_val, _test, _y_test, classes = tp.charger_oxford_pets()
    _, fonctions = notebook.exercice_optimiseur.run(torch=torch)
    dev = tp.appareil()
    tr = tp.DatasetImages(images, y, tp.transformation(160, augmentation=True), pre_redim=184)
    va = tp.DatasetImages(val, y_val, tp.transformation(160), pre_redim=184)
    rapports, meilleur = [], None
    for etages in (0, 2):
        tp.fixer_graine(0)
        modele = tp.charger_modele("efficientnet_b0")
        modele.classifier = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(1280, len(classes)))
        modele = notebook.geler_backbone(modele, etages).to(dev)
        opt = fonctions["creer_optimiseur"](modele, 3e-3, 3e-4)
        chargeur = torch.utils.data.DataLoader(tr, batch_size=32, shuffle=True, num_workers=0)
        historique = {"perte": [], "accuracy": [], "config": {
            "étages dégelés": etages, "époques": 3, "lr tête": "3e-3", "lr backbone": "3e-4",
            "paramètres entraînables (M)": round(tp.nombre_parametres(modele, entrainables=True) / 1e6, 2)}}
        debut = time.perf_counter()
        for ep in range(3):
            perte = notebook.entrainer_une_epoque(modele, chargeur, opt,
                                                torch.nn.CrossEntropyLoss(label_smoothing=0.1), dev)
            pred, _ = tp.predire(modele, va)
            accuracy = float(np.mean(pred == np.asarray(y_val)))
            historique["perte"].append(perte)
            historique["accuracy"].append(accuracy)
            print(f"{etages} étage(s), époque {ep + 1}/3 : perte={perte:.4f}, validation={accuracy:.3%}", flush=True)
        historique["durée (s)"] = round(time.perf_counter() - debut, 1)
        rapports.append(historique)
        if meilleur is None or accuracy > meilleur:
            meilleur = accuracy
            torch.save({"etat": {k: v.detach().cpu().clone() for k, v in modele.state_dict().items()},
                        "historique": historique, "n_classes": len(classes)}, chemin)
        del modele, opt
        if dev.type == "mps":
            torch.mps.empty_cache()
    tp.sauver_cache("tp1_essais_ft", rapport=json.dumps(rapports, ensure_ascii=False))
    print(f"Modèle retenu uniquement sur validation : {meilleur:.3%}, enregistré dans {chemin}")


if __name__ == "__main__":
    main()
