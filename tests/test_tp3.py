"""Tests fournis du TP 3 et régressions, sans téléchargement ni entraînement."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import marimo as mo
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from outils import tests_tp3
import tp3_series_temporelles as notebook


def fonctions_tp3():
    """Réutilise les cellules nommées par l'API publique marimo."""
    fonctions = {}
    for cellule, dependances in (
        (notebook.exercice_fenetres, {"np": np}),
        (notebook.exercice_baselines, {"np": np}),
        (notebook.exercice_conv_causale, {"nn": nn, "torch": torch}),
        (notebook.exercice_norm_fenetre, {"nn": nn}),
        (notebook.exercice_erreur, {"torch": torch}),
        (notebook.exercice_precision_rappel, {"np": np}),
    ):
        _, definitions = cellule.run(**dependances)
        fonctions.update(definitions)
    return fonctions


class TestsFournis(unittest.TestCase):
    def test_exercices(self):
        f = fonctions_tp3()
        suites = (
            tests_tp3.tests_decoupage(notebook.decouper_et_normaliser),
            tests_tp3.tests_fenetres(f["creer_fenetres"]),
            tests_tp3.tests_baselines(f["prevision_naive"], f["prevision_saisonniere"]),
            tests_tp3.tests_conv_causale(f["ConvCausale"]),
            tests_tp3.tests_patches(notebook.decouper_en_patches),
            tests_tp3.tests_norm_fenetre(f["PrevisionNormalisee"]),
            tests_tp3.tests_erreur(f["erreur_reconstruction"]),
            tests_tp3.tests_precision_rappel(f["precision_rappel"]),
        )
        for suite in suites:
            for nom, verifier in suite:
                with self.subTest(nom=nom):
                    verifier()


class RegressionsSeries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = fonctions_tp3()

    def test_decoupage_erreurs_explicites_et_entree_intacte(self):
        valeurs = np.arange(20, dtype=np.float32).reshape(10, 2)
        copie = valeurs.copy()
        notebook.decouper_et_normaliser(valeurs, 6, 2, 2)
        np.testing.assert_array_equal(valeurs, copie)
        with self.assertRaisesRegex(ValueError, "plus courte"):
            notebook.decouper_et_normaliser(valeurs, 6, 3, 2)
        constante = np.ones((10, 2), np.float32)
        with self.assertRaisesRegex(ValueError, "constant"):
            notebook.decouper_et_normaliser(constante, 6, 2, 2)

    def test_decoupage_ignore_la_fin_non_demandee(self):
        valeurs = np.arange(12, dtype=np.float64)[:, None]
        tr, va, te, mu, sd = notebook.decouper_et_normaliser(valeurs, 6, 2, 2)
        np.testing.assert_allclose(te * sd + mu, valeurs[8:10])

    def test_fenetres_type_copie_et_serie_trop_courte(self):
        serie = np.arange(10, dtype=np.float32)
        X, Y = self.f["creer_fenetres"](serie, 4, 2)
        self.assertEqual(X.dtype, np.float32)
        X[0, 0] = 99  # les fenêtres sont des copies : la série d'origine ne change pas
        self.assertEqual(serie[0], 0)
        with self.assertRaisesRegex(ValueError, "trop courte"):
            self.f["creer_fenetres"](serie, 8, 3)

    def test_baselines_listes_et_horizons_invalides(self):
        np.testing.assert_array_equal(self.f["prevision_naive"]([[1, 2, 3]], 2), [[3, 3]])
        X = np.arange(30, dtype=np.float32).reshape(1, 30)
        with self.assertRaises(ValueError):
            self.f["prevision_saisonniere"](X, 25, periode=24)
        with self.assertRaises(ValueError):
            self.f["prevision_saisonniere"](X[:, :20], 4, periode=24)
        resultat = self.f["prevision_saisonniere"](X, 4, periode=24)
        resultat[0, 0] = -1  # copie : X ne doit pas être modifié
        self.assertEqual(X[0, 6], 6)

    def test_patches_trois_dimensions(self):
        x = torch.arange(20, dtype=torch.float32).reshape(1, 1, 20)
        self.assertEqual(tuple(notebook.decouper_en_patches(x, 8, 4).shape), (1, 1, 4, 8))

    def test_normalisation_par_fenetre_laisse_passer_le_gradient(self):
        torch.manual_seed(0)
        modele = self.f["PrevisionNormalisee"](nn.Linear(6, 2))
        modele(torch.randn(3, 6)).sum().backward()
        self.assertIsNotNone(modele.modele.weight.grad)

    def test_erreur_reconstruction_modele_avec_poids(self):
        modele = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            modele.weight.copy_(torch.eye(2))
        X = np.ones((4, 3, 2), np.float32)
        erreurs = self.f["erreur_reconstruction"](modele, X)
        self.assertEqual(erreurs.shape, (4,))
        np.testing.assert_allclose(erreurs, 0)
        self.assertIsNone(modele.weight.grad)

    def test_precision_rappel_sans_anomalie_et_listes(self):
        self.assertEqual(self.f["precision_rappel"]([0.9, 0.1], [0, 0], 0.5), (0.0, 0.0))
        self.assertEqual(self.f["precision_rappel"]([0.9, 0.1], [1, 0], 0.5), (1.0, 1.0))

    def test_fiche_decision_affiche_les_mesures(self):
        tableau = [
            {"méthode": "régression linéaire (Ridge)", "famille": "classique", "MAE test (°C)": 1.146,
             "entraînement (s)": 0.01, "paramètres": 2328},
            {"méthode": "TCN, avec normalisation par fenêtre", "famille": "deep learning", "MAE test (°C)": 1.192,
             "entraînement (s)": 6.9, "paramètres": 28920},
            {"méthode": "naïve (dernière valeur)", "famille": "classique", "MAE test (°C)": 1.269,
             "entraînement (s)": 0.0, "paramètres": 0},
        ]
        y = np.array([0, 0, 1, 1])
        scores = {"Autoencodeur (deep learning)": np.array([0.1, 0.2, 0.9, 0.8]),
                  "PCA (classique)": np.array([0.1, 0.9, 0.2, 0.8]),
                  "Isolation Forest (classique)": np.array([0.9, 0.8, 0.1, 0.2])}
        fausse_tp = SimpleNamespace(
            appareil=lambda: "cpu", nombre_parametres=lambda _m: 1234,
            bilan_detection=lambda s, e: {"précision moyenne (AP)": float(np.mean(s[e == 1]) > np.mean(s[e == 0]))})
        sortie, _ = notebook.fiche_decision.run(
            Y_te=np.zeros((2, 24)), autoencodeur=None, centile_retenu=51, duree_autoencodeur=float("nan"),
            ecart_ot=9.2, mo=mo, ms_par_fenetre_ae=0.05, np=np, precision_rappel=self.f["precision_rappel"],
            predictions_classiques={"régression linéaire (Ridge)": np.ones((2, 24)) * 0.1},
            scores_anomalie=scores, seuil_anomalie=0.5, tableau_prevision=tableau, tp=fausse_tp, y_anomalie=y)
        for attendu in ("1.146", "1.269", "Centile 51", "durée non enregistrée", "12 fois moins", "100%"):
            self.assertIn(attendu, sortie.text)
        self.assertNotIn("nan s", sortie.text)
        self.assertNotIn("{_", sortie.text)


if __name__ == "__main__":
    unittest.main()
