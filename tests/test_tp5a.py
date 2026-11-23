"""Tests fournis du TD 5a et quelques régressions, sans téléchargement ni entraînement."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from outils import tests_tp5
import tp5a_graphes as notebook


def fonctions_tp5a():
    """Exécute les cellules des exercices et renvoie leurs fonctions."""
    f = {}
    f.update(notebook.exercice_normalisation.run(torch=torch)[1])
    f.update(notebook.exercice_couche_gcn.run(nn=nn)[1])
    f.update(notebook.exercice_recommandation.run(np=np)[1])
    return f


class TestsFournis(unittest.TestCase):
    def test_exercices(self):
        f = fonctions_tp5a()
        suites = (
            tests_tp5.tests_normalisation(f["normaliser_adjacence"]),
            tests_tp5.tests_couche_gcn(f["CoucheGCN"]),
            tests_tp5.tests_recommandation(f["recommander"]),
        )
        for suite in suites:
            for nom, verifier in suite:
                with self.subTest(nom=nom):
                    verifier()


class Regressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = fonctions_tp5a()

    def test_normalisation_sans_valeur_infinie(self):
        N = self.f["normaliser_adjacence"](torch.zeros(3, 3))
        self.assertTrue(torch.equal(N, torch.eye(3)))

    def test_recommandation_vecteur_nul_et_entree_intacte(self):
        emb = np.array([[1.0, 0.0], [0.0, 0.0], [0.5, 0.5]])
        copie = emb.copy()
        r = [int(i) for i in self.f["recommander"](emb, 0, k=2, deja_lies=[])]
        self.assertEqual(r, [2, 1])
        np.testing.assert_array_equal(emb, copie)


if __name__ == "__main__":
    unittest.main()
