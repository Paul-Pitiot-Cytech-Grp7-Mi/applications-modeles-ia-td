"""Reconstruit les annotations Pascal VOC (.xml) de NEU-DET à partir de ses étiquettes YOLO (.txt).

La copie de NEU-DET utilisée ici (voir projet/README.md) ne contient que des étiquettes YOLO : une ligne
`classe cx cy w h` par boîte, centre et taille divisés par la taille de l'image. L'étape 11 du TD 2 attend des
fichiers .xml (tp.voc_vers_yolo) : ce script les écrit dans donnees/NEU/annotations_voc/, sans toucher aux images
ni aux étiquettes d'origine.

Le numéro de classe des étiquettes est relié à son nom par le nom des images : crazing_12.jpg contient
surtout des défauts crazing. Quelques images contiennent aussi un autre type de défaut (des inclusions sur une
image de rayures, par exemple) : chaque numéro reçoit donc le type majoritaire des images où il apparaît. Le
script s'arrête si cette majorité n'est pas nette ou si deux numéros reçoivent le même type.

Usage : uv run --locked python scripts/neu_yolo_vers_voc.py
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

RACINE = Path(__file__).resolve().parent.parent
NEU = RACINE / "donnees" / "NEU"
CIBLE = NEU / "annotations_voc"
# Mêmes noms et même ordre que tp.NEU_CLASSES (outils/tp_utils.py).
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def classe_du_nom(nom):
    """Type de défaut écrit au début du nom de l'image (rolled-in_scale_10 -> rolled-in_scale)."""
    for classe in CLASSES:
        if nom.startswith(classe + "_"):
            return classe
    return None


def lire_etiquette(chemin):
    """Les boîtes d'un fichier YOLO : liste de (numéro de classe, cx, cy, w, h)."""
    boites = []
    for ligne in chemin.read_text().splitlines():
        champs = ligne.split()
        if not champs:
            continue
        if len(champs) != 5:
            sys.exit(f"{chemin} : ligne inattendue {ligne!r}")
        boites.append((int(champs[0]), *map(float, champs[1:])))
    return boites


def main():
    images = {}
    for chemin in NEU.rglob("*"):
        if chemin.suffix.lower() in EXTENSIONS:
            if chemin.stem in images:
                sys.exit(f"Deux images portent le nom {chemin.stem} : impossible de les distinguer.")
            images[chemin.stem] = chemin
    etiquettes = {p: lire_etiquette(p) for p in sorted(NEU.rglob("*.txt")) if p.parent.name == "labels"}
    if not etiquettes:
        sys.exit(f"Aucune étiquette YOLO (labels/*.txt) trouvée dans {NEU}.")

    # 1. Correspondance numéro de classe -> nom : le type majoritaire des images où le numéro apparaît.
    vus = defaultdict(Counter)
    for chemin, boites in etiquettes.items():
        for numero, *_ in boites:
            vus[numero][classe_du_nom(chemin.stem)] += 1
    correspondance = {}
    for numero, noms in sorted(vus.items()):
        nom, compte = noms.most_common(1)[0]
        if nom is None or compte < 0.8 * sum(noms.values()):
            sys.exit(f"Classe {numero} ambiguë : {dict(noms)}")
        correspondance[numero] = nom
    if len(set(correspondance.values())) != len(correspondance):
        sys.exit(f"Deux numéros pour le même type de défaut : {correspondance}")
    print("Correspondance des classes :", correspondance)

    # 2. Un fichier .xml par image, coordonnées en pixels (xmin, ymin, xmax, ymax).
    CIBLE.mkdir(parents=True, exist_ok=True)
    n_fichiers, n_boites, ecart_max, sans_image = 0, 0, 0.0, []
    for chemin, boites in etiquettes.items():
        image = images.get(chemin.stem)
        if image is None:
            sans_image.append(chemin.stem)
            continue
        with Image.open(image) as img:
            largeur, hauteur = img.size
            profondeur = len(img.getbands())
        objets = []
        for numero, cx, cy, w, h in boites:
            x1 = max(0, round((cx - w / 2) * largeur))
            y1 = max(0, round((cy - h / 2) * hauteur))
            x2 = min(largeur, round((cx + w / 2) * largeur))
            y2 = min(hauteur, round((cy + h / 2) * hauteur))
            # Écart dû à l'arrondi au pixel, mesuré sur le centre (en fraction de l'image).
            ecart_max = max(ecart_max, abs((x1 + x2) / 2 / largeur - cx), abs((y1 + y2) / 2 / hauteur - cy))
            objets.append(
                "  <object>\n"
                f"    <name>{correspondance[numero]}</name>\n"
                "    <bndbox>\n"
                f"      <xmin>{x1}</xmin>\n      <ymin>{y1}</ymin>\n      <xmax>{x2}</xmax>\n      <ymax>{y2}</ymax>\n"
                "    </bndbox>\n"
                "  </object>\n")
        (CIBLE / f"{chemin.stem}.xml").write_text(
            "<annotation>\n"
            f"  <filename>{image.name}</filename>\n"
            f"  <size>\n    <width>{largeur}</width>\n    <height>{hauteur}</height>\n    <depth>{profondeur}</depth>\n  </size>\n"
            + "".join(objets) + "</annotation>\n", encoding="utf-8")
        n_fichiers += 1
        n_boites += len(objets)
    if sans_image:
        print(f"{len(sans_image)} étiquettes sans image ignorées, par exemple {sans_image[:3]}")
    print(f"{n_fichiers} fichiers .xml, {n_boites} boîtes, écrits dans {CIBLE.relative_to(RACINE)} "
          f"(écart d'arrondi maximal : {ecart_max:.4f} de la taille de l'image)")


if __name__ == "__main__":
    main()
