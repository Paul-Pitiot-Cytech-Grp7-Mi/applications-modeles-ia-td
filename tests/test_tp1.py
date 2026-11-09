"""Tests fournis et régressions, sans téléchargement ni exécution des expériences."""
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import marimo as mo
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from outils import tests_tp1
import tp1_vision as notebook


def fonctions_tp1():
    """Réutilise les cellules nommées par l'API publique marimo."""
    fonctions = {}
    for cellule, dependances in (
        (notebook.exercice_tete, {"nn": torch.nn}),
        (notebook.exercice_descripteurs, {"np": np}),
        (notebook.exercice_optimiseur, {"torch": torch}),
        (notebook.exercice_gradcam, {"torch": torch}),
    ):
        _, definitions = cellule.run(**dependances)
        fonctions.update(definitions)
    return fonctions


class TestsFournis(unittest.TestCase):
    def test_exercices(self):
        f = fonctions_tp1()
        suites = (
            tests_tp1.tests_retirer_tete(f["retirer_tete"]),
            tests_tp1.tests_descripteurs(f["descripteurs_classiques"]),
            tests_tp1.tests_geler(notebook.geler_backbone),
            tests_tp1.tests_optimiseur(f["creer_optimiseur"], notebook.geler_backbone),
            tests_tp1.tests_entrainement(notebook.entrainer_une_epoque),
            tests_tp1.tests_confusions(notebook.paires_les_plus_confondues),
            tests_tp1.tests_gradcam(f["grad_cam"]),
        )
        for suite in suites:
            for nom, verifier in suite:
                with self.subTest(nom=nom):
                    verifier()


class RegressionsVision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = fonctions_tp1()

    def test_modele_inconnu_explicite(self):
        with self.assertRaisesRegex(ValueError, "Tête inconnue"):
            self.f["retirer_tete"](torch.nn.Linear(2, 2))

    def test_descripteurs_gris_et_transparence(self):
        for mode, couleur in (("L", 128), ("RGBA", (0, 255, 255, 0))):
            with self.subTest(mode=mode):
                v = self.f["descripteurs_classiques"](Image.new(mode, (30, 50), couleur))
                self.assertEqual(v.shape, (1812,))
                self.assertTrue(np.isfinite(v).all())
                np.testing.assert_allclose(v[-48:].reshape(3, 16).sum(1), 1)

    def test_nombre_etages_invalide_sans_mutation(self):
        modele = torch.nn.Module()
        modele.features = torch.nn.Sequential(torch.nn.Linear(2, 2))
        modele.classifier = torch.nn.Linear(2, 2)
        for n in (-1, 2, 0.5):
            with self.subTest(n=n), self.assertRaises(ValueError):
                notebook.geler_backbone(modele, n)
        self.assertTrue(all(p.requires_grad for p in modele.parameters()))

    def test_chargeur_vide_explicite(self):
        modele = torch.nn.Linear(2, 2)
        with self.assertRaisesRegex(ValueError, "vide"):
            notebook.entrainer_une_epoque(modele, [], torch.optim.SGD(modele.parameters(), lr=0.1),
                                         torch.nn.CrossEntropyLoss(), torch.device("cpu"))

    def test_confusions_sans_erreurs_et_ex_aequo(self):
        f = notebook.paires_les_plus_confondues
        matrice = np.array([[5, 2, 2], [0, 4, 0], [0, 0, 3]])
        copie = matrice.copy()
        self.assertEqual(f(np.eye(3), ["a", "b", "c"]), [])
        self.assertEqual(f(matrice, ["a", "b", "c"], k=0), [])
        self.assertEqual(f(matrice, ["a", "b", "c"]), [("a", "b", 2), ("a", "c", 2)])
        np.testing.assert_array_equal(matrice, copie)

    def test_gradcam_reseau_gele_preserve_etat_et_gradients(self):
        modele, couche, image = tests_tp1._petit_reseau()
        modele.train()
        couche.eval()  # conserver aussi un mode mixte
        for p in modele.parameters():
            p.requires_grad_(False)
            p.grad = torch.ones_like(p)
        avant = copy.deepcopy(modele.state_dict())
        carte = self.f["grad_cam"](modele, couche, image, classe=0)
        np.testing.assert_allclose(carte, [[0, 1], [0.5, 0]], atol=1e-6)
        self.assertTrue(modele.training)
        self.assertFalse(couche.training)
        self.assertFalse(image.requires_grad)
        for p in modele.parameters():
            self.assertFalse(p.requires_grad)
            torch.testing.assert_close(p.grad, torch.ones_like(p))
        for nom, valeur in modele.state_dict().items():
            torch.testing.assert_close(valeur, avant[nom])

    def test_gradcam_crochet_retire_apres_exception(self):
        modele, couche, image = tests_tp1._petit_reseau()
        modele.train()
        with self.assertRaises(ValueError):
            self.f["grad_cam"](modele, couche, image, classe=10)
        self.assertEqual(len(couche._forward_hooks), 0)
        self.assertTrue(modele.training)

    def test_gradcam_carte_nulle_finie(self):
        modele, couche, image = tests_tp1._petit_reseau()
        with torch.no_grad():
            modele[-1].weight.zero_()
        with torch.no_grad():
            carte = self.f["grad_cam"](modele, couche, image)
        np.testing.assert_array_equal(carte, np.zeros((2, 2)))

    def test_gradcam_refuse_plusieurs_images(self):
        modele, couche, image = tests_tp1._petit_reseau()
        with self.assertRaisesRegex(ValueError, "seule image"):
            self.f["grad_cam"](modele, couche, image.repeat(2, 1, 1, 1))

    def test_fiche_decision_affiche_les_mesures(self):
        sortie, _ = notebook.fiche_decision.run(
            historique_ft={"config": {"étages dégelés": 2}, "durée (s)": 30}, mo=mo, np=np,
            resultat_test_ft={"accuracy": 0.85, "ms": 3.2},
            resultats_test=[{"accuracy test": 0.4}],
            tp=SimpleNamespace(appareil=lambda: "cpu"), y_te=list(range(100)),
        )
        self.assertIn("85.0%", sortie.text)
        self.assertIn("40.0%", sortie.text)
        self.assertNotIn("{resultats_test", sortie.text)


if __name__ == "__main__":
    unittest.main()
