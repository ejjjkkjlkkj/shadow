"""Construit un corpus UTF-8 a partir de la documentation Windows de MicrosoftDocs (CC BY 4.0).

Lit des archives tar.gz (depots GitHub MicrosoftDocs), ne garde que les fichiers .md,
retire le front-matter YAML, et s'arrete a la taille demandee. Les metadonnees sont ecrites a cote.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tarfile
from pathlib import Path

FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.S)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--archives", nargs="*", default=[], help="archives sans licence specifiee")
    p.add_argument("--archives-cc-by", nargs="*", default=[], help="archives sous CC BY 4.0")
    p.add_argument("--archives-mit", nargs="*", default=[], help="archives sous MIT")
    p.add_argument("--max-mb", type=float, default=10.0)
    p.add_argument("--sortie", type=Path, default=Path("corpus"))
    a = p.parse_args()

    if not math.isfinite(a.max_mb) or a.max_mb <= 0:
        p.error("--max-mb doit etre un nombre fini strictement positif")
    archives = (
        [(x, "non_precisee") for x in a.archives]
        + [(x, "CC BY 4.0") for x in a.archives_cc_by]
        + [(x, "MIT") for x in a.archives_mit]
    )
    if not archives:
        p.error("fournir au moins une archive")
    limite = int(a.max_mb * 1_000_000)
    a.sortie.mkdir(parents=True, exist_ok=True)
    chemin = a.sortie / "corpus.txt"
    ecrit = 0
    fichiers = 0
    with chemin.open("w", encoding="utf-8") as sortie:
        for archive, _licence in archives:
            if ecrit >= limite:
                break
            with tarfile.open(archive, "r:gz") as tar:
                for membre in tar:
                    if ecrit >= limite:
                        break
                    if not membre.isfile() or not membre.name.endswith(".md"):
                        continue
                    try:
                        texte = tar.extractfile(membre).read().decode("utf-8")
                    except UnicodeDecodeError:
                        continue
                    texte = FRONT_MATTER.sub("", texte, count=1)
                    texte = re.sub(r"\n{3,}", "\n\n", texte).strip() + "\n\n"
                    octets = texte.encode("utf-8")
                    if ecrit + len(octets) > limite:
                        reste = octets[: max(0, limite - ecrit)].decode("utf-8", errors="ignore")
                        sortie.write(reste)
                        ecrit += len(reste.encode("utf-8"))
                        break
                    sortie.write(texte)
                    ecrit += len(octets)
                    fichiers += 1

    meta = {
        "sources": [
            {"archive": Path(x).name, "licence": licence}
            for x, licence in archives
        ],
        "licence": "Voir les licences par archive dans le champ sources.",
        "transformations": ["front-matter-yaml-retire", "lignes-vides-normalisees", "fichiers-md-seulement"],
        "fichiers_md": fichiers,
        "octets": ecrit,
        "corpus_sha256": hashlib.sha256(chemin.read_bytes()).hexdigest(),
    }
    (a.sortie / "corpus.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()