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
    p.add_argument("--archives", nargs="+", required=True)
    p.add_argument("--max-mb", type=float, default=10.0)
    p.add_argument("--sortie", type=Path, default=Path("corpus"))
    a = p.parse_args()

    if not math.isfinite(a.max_mb) or a.max_mb <= 0:
        p.error("--max-mb doit etre un nombre fini strictement positif")
    limite = int(a.max_mb * 1_000_000)
    a.sortie.mkdir(parents=True, exist_ok=True)
    chemin = a.sortie / "corpus.txt"
    ecrit = 0
    fichiers = 0
    with chemin.open("w", encoding="utf-8") as sortie:
        for archive in a.archives:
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
        "sources": [Path(x).name for x in a.archives],
        "licence": "CC BY 4.0 (MicrosoftDocs, documentation Windows)",
        "transformations": ["front-matter-yaml-retire", "lignes-vides-normalisees", "fichiers-md-seulement"],
        "fichiers_md": fichiers,
        "octets": ecrit,
        "corpus_sha256": hashlib.sha256(chemin.read_bytes()).hexdigest(),
    }
    (a.sortie / "corpus.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()