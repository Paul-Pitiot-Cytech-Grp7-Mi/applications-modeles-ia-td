"""Vérifie que les exports HTML marimo contiennent une session sans erreur.

Usage : uv run --locked python scripts/verifier_exports.py __marimo__/*.html projet/__marimo__/*.html
"""
import argparse
import ast
import json
from pathlib import Path
from urllib.parse import unquote


def verifier_export(chemin):
    contenu = Path(chemin).read_text(encoding="utf-8")
    marqueur = '"session":'
    if marqueur not in contenu:
        raise ValueError(f"{chemin} : session marimo absente")
    session, _ = json.JSONDecoder().raw_decode(contenu.split(marqueur, 1)[1].lstrip())
    cellules = session["cells"]
    if not cellules:
        raise ValueError(f"{chemin} : session vide")
    erreurs = [(cellule["id"], sortie) for cellule in cellules for sortie in cellule["outputs"]
               if sortie.get("type") == "error" or "application/vnd.marimo+error" in sortie.get("data", {})]
    if erreurs:
        raise ValueError(f"{chemin} : erreurs de cellule : {erreurs}")
    chemin = Path(chemin)
    source = chemin.parent.parent / (chemin.stem + ".py")
    if chemin.parent.name == "__marimo__" and source.is_file():
        debut = contenu.index("<marimo-code ")
        debut = contenu.index(">", debut) + 1
        code = unquote(contenu[debut:contenu.index("</marimo-code>", debut)].strip())

        def syntaxe(texte):
            arbre = ast.parse(texte)
            # marimo réécrit sa version, le formatage et les arguments/retours
            # des cellules selon son graphe de dépendances. Leur corps exécuté
            # et les fonctions métier doivent en revanche rester identiques.
            arbre.body = [n for n in arbre.body if not (
                isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__generated_with"
                                                 for t in n.targets))]
            for noeud in arbre.body:
                if not isinstance(noeud, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                decorateurs = [d.func if isinstance(d, ast.Call) else d for d in noeud.decorator_list]
                if any(isinstance(d, ast.Attribute) and isinstance(d.value, ast.Name)
                       and d.value.id == "app" and d.attr == "cell" for d in decorateurs):
                    noeud.args = ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[])
                    if noeud.body and isinstance(noeud.body[-1], ast.Return):
                        noeud.body = noeud.body[:-1]
            return ast.dump(arbre, include_attributes=False)

        if syntaxe(code) != syntaxe(source.read_text(encoding="utf-8")):
            raise ValueError(f"{chemin} : export obsolète, réexporter {source}")
    print(f"{chemin} : {len(cellules)} cellules, aucune erreur enregistrée")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fichiers", nargs="+")
    args = parser.parse_args()
    for fichier in args.fichiers:
        verifier_export(fichier)


if __name__ == "__main__":
    main()
