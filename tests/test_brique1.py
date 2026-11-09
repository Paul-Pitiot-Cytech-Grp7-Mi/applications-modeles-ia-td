"""Régressions des descripteurs et du protocole de sélection de la brique 1."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from projet import brique1_classification as brique
from outils import tests_tp1


class TestsBrique1(unittest.TestCase):
    def test_texture_dimensions_normalisation_et_signal(self):
        _, f = brique.methode_texture.run(np=np)
        descripteur = f["descripteurs_texture"]
        plat = descripteur(Image.new("L", (40, 70), 128))
        rng = np.random.default_rng(0)
        texture = descripteur(Image.fromarray(rng.integers(0, 256, (128, 128), dtype=np.uint8)))
        self.assertEqual(texture.shape, (1774,))
        self.assertTrue(np.isfinite(texture).all())
        self.assertAlmostEqual(float(texture[-10:].sum()), 1)
        self.assertGreater(np.linalg.norm(texture[-10:] - plat[-10:]), 0.1)

    def test_selection_utilise_validation_et_garde_premier_ex_aequo(self):
        appels = []

        class Candidat:
            def __init__(self, c):
                self.c = c

            def fit(self, x, y):
                appels.append(("fit", self.c, x, y))
                return self

            def score(self, x, y):
                appels.append(("score", self.c, x, y))
                return {1: 0.5, 10: 0.8, 100: 0.8}[self.c]

        modele, score, c = brique.choisir_sur_validation("train", "y_train", "val", "y_val", Candidat, (1, 10, 100))
        self.assertEqual((modele.c, score, c), (10, 0.8, 10))
        self.assertEqual([a[2:] for a in appels if a[0] == "fit"], [("train", "y_train")] * 3)
        self.assertEqual([a[2:] for a in appels if a[0] == "score"], [("val", "y_val")] * 3)

    def test_selection_sans_candidat_explicite(self):
        with self.assertRaises(ValueError):
            brique.choisir_sur_validation([], [], [], [], None, ())

    def test_fonctions_reprises_du_tp1(self):
        _, tete = brique.exercice_tete.run(nn=torch.nn)
        _, descripteurs = brique.exercice_descripteurs.run(np=np)
        _, opt = brique.exercice_optimiseur.run(torch=torch)
        _, cam = brique.exercice_gradcam.run(torch=torch)
        suites = (
            tests_tp1.tests_retirer_tete(tete["retirer_tete"]),
            tests_tp1.tests_descripteurs(descripteurs["descripteurs_classiques"]),
            tests_tp1.tests_geler(brique.geler_backbone),
            tests_tp1.tests_optimiseur(opt["creer_optimiseur"], brique.geler_backbone),
            tests_tp1.tests_entrainement(brique.entrainer_une_epoque),
            tests_tp1.tests_confusions(brique.paires_les_plus_confondues),
            tests_tp1.tests_gradcam(cam["grad_cam"]),
        )
        for suite in suites:
            for nom, verifier in suite:
                with self.subTest(nom=nom):
                    verifier()


if __name__ == "__main__":
    unittest.main()
