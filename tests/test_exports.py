"""Le contrôle des exports doit refuser une session vide, en erreur ou obsolète."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from urllib.parse import quote

from scripts.verifier_exports import verifier_export


class TestsExports(unittest.TestCase):
    def test_session_valide(self):
        with tempfile.TemporaryDirectory() as dossier:
            p = Path(dossier) / "export.html"
            p.write_text('"session": ' + json.dumps({"cells": [{"id": "a", "outputs": [{"type": "data", "data": {}}]}]}))
            with contextlib.redirect_stdout(io.StringIO()) as sortie:
                verifier_export(p)
            self.assertIn("aucune erreur", sortie.getvalue())

    def test_erreur_de_cellule_refusee(self):
        with tempfile.TemporaryDirectory() as dossier:
            p = Path(dossier) / "export.html"
            p.write_text('"session": ' + json.dumps({"cells": [{"id": "a", "outputs": [{"type": "error"}]}]}))
            with self.assertRaisesRegex(ValueError, "erreurs de cellule"):
                verifier_export(p)

    def test_session_vide_refusee(self):
        with tempfile.TemporaryDirectory() as dossier:
            p = Path(dossier) / "export.html"
            p.write_text('"session": {"cells": []}')
            with self.assertRaisesRegex(ValueError, "session vide"):
                verifier_export(p)

    def test_export_obsolete_refuse(self):
        with tempfile.TemporaryDirectory() as dossier:
            racine = Path(dossier)
            (racine / "__marimo__").mkdir()
            (racine / "tp.py").write_text('x = 2\n')
            p = racine / "__marimo__" / "tp.html"
            p.write_text('"session": {"cells": [{"id": "a", "outputs": []}]}'
                         + '<marimo-code hidden="">' + quote('x = 1\n') + '</marimo-code>')
            with self.assertRaisesRegex(ValueError, "obsolète"):
                verifier_export(p)

    def test_serialisation_marimo_preserve_corps_de_cellule(self):
        with tempfile.TemporaryDirectory() as dossier:
            racine = Path(dossier)
            (racine / "__marimo__").mkdir()
            source = racine / "tp.py"
            source.write_text('@app.cell\ndef cellule(x, inutilise):\n    y = x + 1\n    return (y,)\n')
            p = racine / "__marimo__" / "tp.html"
            code = '@app.cell\ndef cellule(x):\n    y = x + 1\n    return\n'
            p.write_text('"session": {"cells": [{"id": "a", "outputs": []}]}'
                         + '<marimo-code hidden="">' + quote(code) + '</marimo-code>')
            with contextlib.redirect_stdout(io.StringIO()):
                verifier_export(p)
            source.write_text(source.read_text().replace('x + 1', 'x + 2'))
            with self.assertRaisesRegex(ValueError, "obsolète"):
                verifier_export(p)


if __name__ == "__main__":
    unittest.main()
