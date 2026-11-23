"""Tests fournis du TP 2 et régressions, sans téléchargement ni modèle YOLO."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import marimo as mo
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from outils import tests_tp2
import tp2_detection as notebook


def fonctions_tp2():
    """Réutilise les cellules nommées par l'API publique marimo."""
    _, nms = notebook.exercice_nms.run(np=np)
    _, boites = notebook.exercice_boites_masque.run(cv2=cv2, np=np)
    return {**nms, **boites}


class TestsFournis(unittest.TestCase):
    def test_exercices(self):
        f = fonctions_tp2()
        suites = (
            tests_tp2.tests_iou(notebook.iou),
            tests_tp2.tests_nms(f["nms"]),
            tests_tp2.tests_boites_masque(f["boites_depuis_masque"]),
            tests_tp2.tests_evaluation(notebook.evaluer_detections),
            tests_tp2.tests_courbe(notebook.courbe_seuils),
        )
        for suite in suites:
            for nom, verifier in suite:
                with self.subTest(nom=nom):
                    verifier()


class RegressionsDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = fonctions_tp2()

    def test_iou_boites_sans_surface_et_types_numpy(self):
        self.assertEqual(notebook.iou([5, 5, 5, 5], [5, 5, 5, 5]), 0.0)
        valeur = notebook.iou(np.array([0, 0, 10, 10], np.float32), np.array([5, 0, 15, 10], np.float32))
        self.assertIsInstance(valeur, float)
        self.assertAlmostEqual(valeur, 50 / 150, places=6)

    def test_nms_sans_boite_et_ex_aequo(self):
        self.assertEqual(self.f["nms"](np.zeros((0, 4)), np.zeros(0), 0.5), [])
        boites = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float)
        # À score égal, l'ordre d'origine départage : la première boîte est gardée.
        self.assertEqual(self.f["nms"](boites, np.array([0.5, 0.5]), 0.5), [0])

    def test_masque_diagonale_et_entiers(self):
        masque = np.zeros((6, 6), bool)
        masque[1, 1] = masque[2, 2] = True  # deux pixels qui se touchent par un coin
        boites = self.f["boites_depuis_masque"](masque, aire_min=2)
        self.assertEqual(boites, [[1, 1, 3, 3]])
        self.assertTrue(all(isinstance(v, int) for v in boites[0]))

    def test_evaluation_ne_modifie_pas_les_listes(self):
        predictions = [([0, 0, 10, 10], 0.2), ([0, 0, 10, 10], 0.9)]
        verites = [[0, 0, 10, 10]]
        copie_predictions, copie_verites = list(predictions), list(verites)
        resultat = notebook.evaluer_detections(predictions, verites)
        self.assertEqual((resultat["tp"], resultat["fp"], resultat["fn"]), (1, 1, 0))
        self.assertEqual(predictions, copie_predictions)
        self.assertEqual(verites, copie_verites)

    def test_courbe_comptes_coherents_et_longueurs_differentes(self):
        predictions = [[([0, 0, 10, 10], 0.9), ([40, 40, 50, 50], 0.6)], [([20, 20, 30, 30], 0.3)]]
        verites = [[[0, 0, 10, 10]], [[20, 20, 30, 30]]]
        courbe = notebook.courbe_seuils(predictions, verites, [0.1, 0.5])
        self.assertEqual(courbe["tp"], [2, 1])
        self.assertEqual(courbe["fp"], [1, 1])
        self.assertEqual(courbe["fn"], [0, 1])
        for k in range(2):
            tp, fp, fn = courbe["tp"][k], courbe["fp"][k], courbe["fn"][k]
            self.assertAlmostEqual(courbe["precision"][k], tp / (tp + fp))
            self.assertAlmostEqual(courbe["rappel"][k], tp / (tp + fn))
        with self.assertRaises(ValueError):
            notebook.courbe_seuils(predictions, verites[:1], [0.5])

    def test_choix_des_seuils_sur_validation(self):
        # Une image : une vraie tête sans casque (score 0.3) et une fausse alerte (score 0.1) ; un casque (score 0.6).
        classes = ["helmet", "no_helmet"]
        predictions_val = [(np.array([[0, 0, 10, 10], [50, 50, 60, 60], [20, 20, 30, 30]], float),
                            np.array([0.3, 0.1, 0.6]), np.array([1, 1, 0]))]
        verites_val = [(np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float), np.array([1, 0]))]
        sortie, definitions = notebook.choix_seuils.run(
            mo=mo, np=np, ok_todo5=True, predictions_val=predictions_val, verites_val=verites_val,
            tp=SimpleNamespace(PPE_CLASSES=classes, bloquer_si=lambda *args: None))
        # Coût 10 × oublis + fausses alertes : nul de 0.15 à 0.30. À coût égal, le seuil le plus bas est gardé.
        self.assertAlmostEqual(definitions["seuils_retenus"]["no_helmet"], 0.15)
        self.assertEqual(definitions["validation_retenue"]["no_helmet"]["fn"], 0)
        self.assertIn("no_helmet", sortie.text)

    def test_mini_application_refuse_un_fichier_illisible(self):
        fichier = SimpleNamespace(value=[object()], contents=lambda: b"ceci n'est pas une image")
        sortie, _ = notebook.mini_application.run(
            Image=Image, app_conf=SimpleNamespace(value=0.3), app_fichier=fichier, app_iou=SimpleNamespace(value=0.7),
            mo=mo, modele_fourni=None, tp=SimpleNamespace(PPE_CLASSES=[]))
        self.assertIn("Image illisible", sortie.text)

    def test_fiche_decision_affiche_les_mesures(self):
        mesures = {"no_helmet": {"seuil": 0.15, "precision": 0.25, "rappel": 0.3, "tp": 12, "fp": 36, "fn": 28},
                   "helmet": {"seuil": 0.5, "precision": 0.94, "rappel": 0.86, "tp": 166, "fp": 11, "fn": 26}}
        resultats = {"fourni : 20 époques, 416 px": SimpleNamespace(box=SimpleNamespace(map50=0.569)),
                     "fine-tuning court (le vôtre)": SimpleNamespace(box=SimpleNamespace(map50=0.298))}
        sortie, _ = notebook.fiche_decision.run(
            COUT_OUBLI=10, baseline_test={"precision": 0.11, "rappel": 0.07, "tp": 14, "fn": 178},
            duree_estimee_fourni=2640.0, mesures_test=mesures, mo=mo, modele_fourni=SimpleNamespace(model=None),
            np=np, resultats_val=resultats, temps_yolo_ms=[300.0, 40.0, 40.0],
            tp=SimpleNamespace(nombre_parametres=lambda _modele: 3_000_000))
        for attendu in ("30%", "0.15", "0.569", "11%", "40 ms", "44 min", "70%"):
            self.assertIn(attendu, sortie.text)
        self.assertNotIn("{_", sortie.text)


if __name__ == "__main__":
    unittest.main()
