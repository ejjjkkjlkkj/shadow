"""Construit un corpus UTF-8 a partir d'un dump Wikipedia (CC BY-SA 4.0).

Lit un fichier local (.xml.bz2, eventuellement tronque) et s'arrete proprement a la taille demandee.
Le telechargement est fait en amont par curl (voir le workflow), pour eviter les coupures en flux.
Les metadonnees (source, licence, transformations, empreinte) sont ecrites a cote du corpus.
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import math
import re
from pathlib import Path
from xml.etree import ElementTree as ET

NS = "{http://www.mediawiki.org/xml/schema/export-0.11/}"
MODELE_BALISE = re.compile(r"\{\{[^{}]*\}\}")
LIEN_WIKI = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
BALISE_HTML = re.compile(r"<[^>]+>")
BLANCS = re.compile(r"[ \t]+")


def nettoyer(texte: str) -> str:
    for _ in range(3):
        texte = MODELE_BALISE.sub("", texte)
    texte = LIEN_WIKI.sub(r"\1", texte)
    texte = BALISE_HTML.sub("", texte)
    texte = texte.replace("'''", "").replace("''", "")
    texte = BLANCS.sub(" ", texte)
    lignes = [ligne.strip() for ligne in texte.splitlines()]
    return "\n".join(ligne for ligne in lignes if ligne)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fichier", required=True, type=Path, help="dump .xml.bz2 local (peut etre tronque)")
    p.add_argument("--source", required=True, help="URL d'origine du dump, pour les metadonnees")
    p.add_argument("--max-mb", type=float, default=10.0)
    p.add_argument("--sortie", type=Path, default=Path("corpus"))
    a = p.parse_args()

    if not math.isfinite(a.max_mb) or a.max_mb <= 0:
        p.error("--max-mb doit etre un nombre fini strictement positif")
    limite = int(a.max_mb * 1_000_000)
    a.sortie.mkdir(parents=True, exist_ok=True)
    chemin = a.sortie / "corpus.txt"
    ecrit = 0
    pages = 0
    arret = "limite-atteinte"
    with chemin.open("w", encoding="utf-8") as sortie, bz2.BZ2File(a.fichier, "rb") as source:
        try:
            for _, element in ET.iterparse(source, events=("end",)):
                if element.tag != NS + "page":
                    continue
                ns = element.findtext(NS + "ns")
                redirection = element.find(NS + "redirect") is not None
                texte_brut = element.findtext(f"{NS}revision/{NS}text") or ""
                element.clear()
                if ns != "0" or redirection or not texte_brut:
                    continue
                bloc = nettoyer(texte_brut) + "\n\n"
                octets = bloc.encode("utf-8")
                if ecrit + len(octets) > limite:
                    reste = octets[: max(0, limite - ecrit)].decode("utf-8", errors="ignore")
                    sortie.write(reste)
                    ecrit += len(reste.encode("utf-8"))
                    break
                sortie.write(bloc)
                ecrit += len(octets)
                pages += 1
        except (EOFError, OSError, ET.ParseError) as exc:
            arret = "fichier-tronque-fin-atteinte (" + type(exc).__name__ + ")"

    empreinte = hashlib.sha256(chemin.read_bytes()).hexdigest()
    meta = {
        "source": a.source,
        "licence": "CC BY-SA 4.0 (Wikipedia)",
        "transformations": ["espaces-normalises", "modeles-retires", "liens-simplifies", "html-retire", "redirections-exclues"],
        "pages": pages,
        "octets": ecrit,
        "arret": arret,
        "corpus_sha256": empreinte,
    }
    (a.sortie / "corpus.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()