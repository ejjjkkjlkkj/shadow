import bz2
import io
import tarfile

import numpy as np
import pytest
import torch

from entrainer_texte import (
    Modele, charger_checkpoint, exporter_hex, importer_hex, lot, evaluer, sauvegarder_checkpoint,
)
from tools.build_docs_corpus import main as docs_main
from tools.build_wiki_corpus import nettoyer


def petit_modele():
    return Modele(ctx=8, d=16, couches=1, tetes=4)


def test_lot_rejects_short_segments():
    data = np.arange(10, dtype=np.uint8)
    with pytest.raises(ValueError, match="trop court"):
        lot(data, 0, len(data), 2, 9, np.random.default_rng(1))


def test_hex_checkpoint_round_trip(tmp_path):
    torch.manual_seed(7)
    original = petit_modele()
    path = tmp_path / "checkpoint.hex"
    exporter_hex(original, path)
    restored = petit_modele()
    importer_hex(restored, path)
    for name, tensor in original.state_dict().items():
        assert torch.equal(tensor, restored.state_dict()[name])


def test_hex_checkpoint_rejects_non_finite_values(tmp_path):
    model = petit_modele()
    path = tmp_path / "bad.hex"
    exporter_hex(model, path)
    lines = path.read_text(encoding="ascii").splitlines()
    lines[2] = ("0000c07f" * (256 * 16))
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    with pytest.raises(ValueError, match="non finies"):
        importer_hex(petit_modele(), path)


def test_hex_checkpoint_rejects_duplicate_and_missing_tensors(tmp_path):
    model = petit_modele()
    path = tmp_path / "duplicate.hex"
    path.write_text(
        "EGSA-HEX v1\nT emb.weight 256 16\n"
        + (bytes(256 * 16 * 4).hex()) + "\n"
        + "T emb.weight 256 16\n" + (bytes(256 * 16 * 4).hex()) + "\n",
        encoding="ascii",
    )
    with pytest.raises(ValueError, match="duplique"):
        importer_hex(model, path)


def test_checkpoint_round_trip_uses_safe_weights_only_loader(tmp_path, monkeypatch):
    model = petit_modele()
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "state.pt"
    sauvegarder_checkpoint({"modele": model.state_dict(), "opt": optimizer.state_dict(), "pas": 12}, path)
    original_load = torch.load
    seen = {}

    def guarded_load(*args, **kwargs):
        seen.update(kwargs)
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", guarded_load)
    restored = petit_modele()
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    assert charger_checkpoint(path, restored, restored_optimizer) == 12
    assert seen.get("weights_only") is True
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, restored.state_dict()[name])




def test_checkpoint_rejects_non_finite_optimizer_state(tmp_path):
    model = petit_modele()
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.randint(0, 256, (2, 8))).sum().backward()
    optimizer.step()
    state = optimizer.state_dict()
    first = next(iter(state["state"].values()))
    first["exp_avg"][0, 0] = float("nan")
    path = tmp_path / "nan-optimizer.pt"
    sauvegarder_checkpoint({"modele": model.state_dict(), "opt": state, "pas": 1}, path)
    with pytest.raises(ValueError, match="non finies"):
        charger_checkpoint(path, petit_modele(), torch.optim.AdamW(petit_modele().parameters()))

def test_checkpoint_rejects_invalid_step(tmp_path):
    model = petit_modele()
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "bad-state.pt"
    torch.save({"modele": model.state_dict(), "opt": optimizer.state_dict(), "pas": -1}, path)
    with pytest.raises(ValueError, match="compteur"):
        charger_checkpoint(path, petit_modele(), torch.optim.AdamW(petit_modele().parameters()))


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_training_rejects_non_finite_learning_rate(tmp_path, monkeypatch, value):
    import sys
    from entrainer_texte import main

    corpus = tmp_path / "corpus.txt"
    corpus.write_bytes(b"x" * 1000)
    monkeypatch.setattr(sys, "argv", [
        "entrainer_texte.py", "--corpus", str(corpus), "--lr", value,
    ])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_evaluation_restores_previous_training_mode():
    model = petit_modele()
    model.eval()
    data = np.arange(100, dtype=np.uint8)
    result = evaluer(model, data, 0, len(data), 8, np.random.default_rng(2), n=1)
    assert result["fenetres_evaluees"] == 16
    assert model.training is False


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
        "build_docs_corpus.py", "--archives-cc-by", str(archive),
        "--max-mb", "1", "--sortie", str(tmp_path / "out"),
    ])
    docs_main()
    corpus = (tmp_path / "out/corpus.txt").read_text(encoding="utf-8")
    metadata = (tmp_path / "out/corpus.meta.json").read_text(encoding="utf-8")
    assert "Documentation" in corpus
    assert "title: test" not in corpus
    assert "CC BY 4.0" in metadata
    assert "docs.tar.gz" in metadata
