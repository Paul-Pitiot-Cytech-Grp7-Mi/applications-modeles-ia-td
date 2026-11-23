"""Tests fournis du TD 4 et quelques régressions, sans téléchargement ni entraînement."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from outils import tests_tp4
import tp4_foundation_models as notebook


def fonctions_tp4():
    """Exécute les cellules des exercices et renvoie leurs fonctions."""
    f = dict(notebook.exercice_cosinus.run(np=np)[1])
    for cellule in (notebook.exercice_zero_shot, notebook.exercice_recherche):
        f.update(cellule.run(np=np, similarite_cosinus=f["similarite_cosinus"])[1])
    f.update(notebook.exercice_precision.run(np=np)[1])
    return f


class TestsFournis(unittest.TestCase):
    def test_exercices(self):
        f = fonctions_tp4()
        suites = (
            tests_tp4.tests_cosinus(f["similarite_cosinus"]),
            tests_tp4.tests_zero_shot(f["classer_zero_shot"]),
            tests_tp4.tests_recherche(f["rechercher"]),
            tests_tp4.tests_precision_k(f["precision_a_k"]),
            tests_tp4.tests_bruiter(notebook.bruiter),
            tests_tp4.tests_debruitage(notebook.etape_debruitage),
        )
        for suite in suites:
            for nom, verifier in suite:
                with self.subTest(nom=nom):
                    verifier()


class Regressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = fonctions_tp4()

    def test_zero_shot_stable_avec_grande_temperature(self):
        P = self.f["classer_zero_shot"](np.array([[1.0, 0.0]]), np.array([[1.0, 0.0], [0.0, 1.0]]), temperature=1e4)
        self.assertTrue(np.isfinite(P).all())
        np.testing.assert_allclose(P, [[1.0, 0.0]], atol=1e-6)

    def test_precision_avec_un_tableau_d_indices(self):
        pertinents = np.array([True, False, True])
        self.assertEqual(self.f["precision_a_k"](np.array([2, 1, 0]), pertinents, 1), 1.0)

    def test_bruiter_ne_modifie_pas_les_entrees(self):
        ac = torch.cumprod(1 - torch.linspace(1e-4, 0.04, 200), 0)
        x0, bruit = torch.ones(2, 2), torch.zeros(2, 2)
        notebook.bruiter(x0, torch.tensor([5, 10]), ac, bruit)
        self.assertTrue(torch.equal(x0, torch.ones(2, 2)))


if __name__ == "__main__":
    unittest.main()
