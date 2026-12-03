import bz2
import io
import tarfile

import numpy as np
import pytest
import torch

from entrainer_texte import Modele, exporter_hex, importer_hex, lot
from tools.build_docs_corpus import main as docs_main
from tools.build_wiki_corpus import nettoyer


def test_lot_rejects_short_segments():
    data = np.arange(10, dtype=np.uint8)
    with pytest.raises(ValueError, match="trop court"):
        lot(data, 0, len(data), 2, 9, np.random.default_rng(1))


def test_hex_checkpoint_round_trip(tmp_path):
    torch.manual_seed(7)
    original = Modele(ctx=8, d=16, couches=1, tetes=4)
    path = tmp_path / "checkpoint.hex"
    exporter_hex(original, path)
    restored = Modele(ctx=8, d=16, couches=1, tetes=4)
    importer_hex(restored, path)
    for name, tensor in original.state_dict().items():
        if name != "masque":
            assert torch.equal(tensor, restored.state_dict()[name])


def test_hex_checkpoint_rejects_non_finite_values(tmp_path):
    model = Modele(ctx=8, d=16, couches=1, tetes=4)
    path = tmp_path / "bad.hex"
    path.write_text(
        "EGSA-HEX v1\nT emb.weight 256 16\n" + ("00" * 4) + "\n",
        encoding="ascii",
    )
    with pytest.raises(ValueError):
        importer_hex(model, path)


def test_wiki_cleaner_removes_markup():
    cleaned = nettoyer("'''Titre''' [[Page|texte]] <ref>source</ref>")
    assert "Titre" in cleaned
    assert "texte" in cleaned
    assert "[[" not in cleaned
    assert "<ref>" not in cleaned


def test_docs_builder_creates_utf8_corpus_and_metadata(tmp_path, monkeypatch):
    archive = tmp_path / "docs.tar.gz"
    content = "---\ntitle: test\n---\n# Documentation\n\nTexte utile."
    with tarfile.open(archive, "w:gz") as tar:
        data = content.encode("utf-8")
        info = tarfile.TarInfo("docs/page.md")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        ignored = b"not markdown"
        info = tarfile.TarInfo("docs/ignore.txt")
        info.size = len(ignored)
        tar.addfile(info, io.BytesIO(ignored))

    import sys
    monkeypatch.setattr(sys, "argv", [
        "build_docs_corpus.py", "--archives", str(archive),
        "--max-mb", "1", "--sortie", str(tmp_path / "out"),
    ])
    docs_main()
    corpus = (tmp_path / "out/corpus.txt").read_text(encoding="utf-8")
    metadata = (tmp_path / "out/corpus.meta.json").read_text(encoding="utf-8")
    assert "Documentation" in corpus
    assert "title: test" not in corpus
    assert "CC BY 4.0" in metadata
