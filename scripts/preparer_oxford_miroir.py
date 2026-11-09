"""Prépare les archives Oxford d'origine via un miroir si le serveur principal échoue.

Usage : uv run --locked python scripts/preparer_oxford_miroir.py
Le téléchargement est vérifié par les MD5 attendus par torchvision avant extraction.
"""
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from torchvision.datasets.utils import check_integrity, extract_archive

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "outils"))
import tp_utils as tp

REVISION = "54343e5ca7dfd59467ec1fdea7390b45171ca6cc"
ARCHIVES = {
    "images.tar.gz": "5c4f3ee8e5d25df40f4fd59a7f44e54c",
    "annotations.tar.gz": "95a8c909bbe2e81eed6a22bccdf3f68f",
}


def main():
    dossier = tp.DONNEES / "oxford-iiit-pet"
    dossier.mkdir(parents=True, exist_ok=True)
    for nom, md5 in ARCHIVES.items():
        source = dossier / nom
        if not check_integrity(source, md5):
            source = hf_hub_download("Shiym/ViT-FineTune", "oxford-iiit-pet/" + nom,
                                     repo_type="dataset", revision=REVISION)
        if not check_integrity(source, md5):
            raise ValueError(f"{nom} : archive différente de la référence torchvision")
        extract_archive(str(source), str(dossier))
        print(f"{nom} : empreinte vérifiée, archive extraite")
    jeux = tp.charger_oxford_pets()
    print(f"Oxford prêt : {len(jeux[0])} / {len(jeux[2])} / {len(jeux[4])} images, {len(jeux[6])} classes")


if __name__ == "__main__":
    main()
