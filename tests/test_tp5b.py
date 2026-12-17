"""Tests fournis du TD 5b et quelques régressions, sans entraînement."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from outils import tests_tp5
import tp5b_renforcement as notebook


def fonctions_tp5b():
    """Exécute les cellules des exercices et renvoie leurs fonctions."""
    f = {"cibles_dqn": notebook.cibles_dqn}
    f.update(notebook.exercice_epsilon.run(np=np)[1])
    f.update(notebook.exercice_q_learning.run(np=np)[1])
    return f


class TestsFournis(unittest.TestCase):
    def test_exercices(self):
        f = fonctions_tp5b()
        suites = (
            tests_tp5.tests_epsilon(f["choisir_action"]),
            tests_tp5.tests_q_learning(f["mise_a_jour_q"]),
            tests_tp5.tests_cibles(f["cibles_dqn"]),
        )
        for suite in suites:
            for nom, verifier in suite:
                with self.subTest(nom=nom):
                    verifier()


class Regressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = fonctions_tp5b()

    def test_exploration_couvre_toutes_les_actions(self):
        rng = np.random.default_rng(0)
        actions = {self.f["choisir_action"](np.zeros(3), 1.0, rng) for _ in range(300)}
        self.assertEqual(actions, {0, 1, 2})  # MountainCar a trois actions

    def test_mise_a_jour_quand_l_etat_ne_change_pas(self):
        Q = np.array([[1.0, 3.0]])
        self.f["mise_a_jour_q"](Q, 0, 0, 0.0, 0, False, alpha=1.0, gamma=0.5)
        self.assertAlmostEqual(Q[0, 0], 1.5)  # cible calculée avec Q[0] avant la mise à jour
        self.assertEqual(Q[0, 1], 3.0)

    def test_cibles_sans_lien_avec_les_entrees(self):
        r = torch.zeros(2, requires_grad=True)
        q = torch.tensor([[1.0, 2.0], [3.0, 0.5]], requires_grad=True)
        c = self.f["cibles_dqn"](r, q, torch.zeros(2), 0.9)
        self.assertFalse(c.requires_grad)
        self.assertEqual(c.dtype, torch.float32)
        torch.testing.assert_close(c, torch.tensor([1.8, 2.7]))


if __name__ == "__main__":
    unittest.main()
