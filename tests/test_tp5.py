"""Tests fournis du mini-TP du Jour 5 et quelques régressions, sans téléchargement ni entraînement."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from outils import tests_tp5
import tp5_git_python_pytorch as notebook


def fonctions_tp5():
    """Exécute les cellules des exercices et renvoie leurs fonctions."""
    f = {"formes": notebook.formes}
    f.update(notebook.exercice_normalisation.run(np=np)[1])
    f.update(notebook.exercice_classifieur.run(nn=nn)[1])
    f.update(notebook.exercice_une_epoque.run(np=np)[1])
    f.update(notebook.exercice_evaluer.run(torch=torch)[1])
    f.update(notebook.exercice_sauvegarde.run(Classifieur=f["Classifieur"], torch=torch)[1])
    return f


class TestsFournis(unittest.TestCase):
    def test_exercices(self):
        f = fonctions_tp5()
        with tempfile.TemporaryDirectory() as dossier:
            suites = (
                tests_tp5.tests_formes(f["formes"]),
                tests_tp5.tests_normaliser(f["normaliser"]),
                tests_tp5.tests_classifieur(f["Classifieur"]),
                tests_tp5.tests_une_epoque(f["une_epoque"]),
                tests_tp5.tests_evaluer(f["evaluer"]),
                tests_tp5.tests_sauvegarde(f["sauver"], f["recharger"], f["Classifieur"], Path(dossier)),
            )
            for suite in suites:
                for nom, verifier in suite:
                    with self.subTest(nom=nom):
                        verifier()


class Regressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = fonctions_tp5()

    def test_formes_identiques_aux_vraies_images(self):
        images = load_digits().images
        calculees = {"a": images[0].shape, "b": images.reshape(len(images), -1).shape,
                     "c": images.mean(axis=0).shape, "d": images.mean(axis=(1, 2)).shape, "e": images[:, None].shape}
        self.assertEqual(self.f["formes"](), calculees)

    def test_normalisation_sur_les_vrais_chiffres(self):
        X = load_digits().data
        copie = X.copy()
        Z = self.f["normaliser"](X, X)
        constants = X.std(axis=0) == 0
        self.assertTrue(np.isfinite(Z).all())
        np.testing.assert_array_equal(Z[:, constants], 0)
        np.testing.assert_allclose(Z[:, ~constants].mean(axis=0), 0, atol=1e-9)
        np.testing.assert_allclose(Z[:, ~constants].std(axis=0), 1, atol=1e-9)
        np.testing.assert_array_equal(X, copie)

    def test_rechargement_independant_du_modele_sauve(self):
        torch.manual_seed(0)
        modele = self.f["Classifieur"]()
        x = torch.randn(4, 64)
        with torch.no_grad():
            avant = modele(x).clone()
        with tempfile.TemporaryDirectory() as dossier:
            chemin = Path(dossier) / "classifieur.pt"
            self.f["sauver"](modele, chemin)
            recharge = self.f["recharger"](chemin)
        with torch.no_grad():
            for p in modele.parameters():
                p.add_(1.0)  # le modèle sauvé change après la sauvegarde
            self.assertTrue(torch.allclose(recharge(x), avant))


if __name__ == "__main__":
    unittest.main()
