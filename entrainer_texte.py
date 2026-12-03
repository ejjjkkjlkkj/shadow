"""Entrainement d'un petit transformer octet-par-octet sur un corpus UTF-8, reprenable.

Graine : fichier EGSA hexadecimal (graine/graine.hex, cree par generer_graine.py).
Sortie : checkpoint EGSA hexadecimal et evaluation hors entrainement (dernier 2 % du corpus).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

VOCAB = 256
FORMAT = "EGSA-HEX v1"


def ecriture_atomique(chemin, ecrire):
    temporaire = os.fspath(chemin) + ".tmp"
    try:
        with open(temporaire, "wb") as f:
            ecrire(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporaire, chemin)
    finally:
        if os.path.exists(temporaire):
            os.remove(temporaire)


def sauvegarder_checkpoint(etat, chemin):
    ecriture_atomique(chemin, lambda f: torch.save(etat, f))


def valeurs_finies(objet):
    if isinstance(objet, torch.Tensor):
        return not (torch.is_floating_point(objet) or torch.is_complex(objet)) or bool(torch.isfinite(objet).all())
    if isinstance(objet, float):
        return math.isfinite(objet)
    if isinstance(objet, dict):
        return all(valeurs_finies(v) for v in objet.values())
    if isinstance(objet, (list, tuple)):
        return all(valeurs_finies(v) for v in objet)
    return True


class Modele(nn.Module):
    def __init__(self, ctx=256, d=128, couches=4, tetes=4):
        super().__init__()
        self.ctx = ctx
        self.emb = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(ctx, d)
        bloc = nn.TransformerEncoderLayer(d, tetes, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.corps = nn.TransformerEncoder(bloc, couches, enable_nested_tensor=False)
        self.norme = nn.LayerNorm(d)
        self.tete = nn.Linear(d, VOCAB, bias=False)
        self.register_buffer("masque", torch.triu(torch.full((ctx, ctx), float("-inf")), diagonal=1), persistent=False)

    def forward(self, x):
        t = x.size(1)
        h = self.emb(x) + self.pos(torch.arange(t, device=x.device))[None]
        h = self.corps(h, mask=self.masque[:t, :t])
        return self.tete(self.norme(h))


def exporter_hex(modele, chemin):
    lignes = [FORMAT]
    for nom, tenseur in modele.state_dict().items():
        t = tenseur.detach().cpu().to(torch.float32).contiguous()
        lignes.append("T " + nom + " " + " ".join(str(s) for s in t.shape))
        lignes.append(t.numpy().astype("<f4").tobytes().hex())
    contenu = ("\n".join(lignes) + "\n").encode("ascii")
    ecriture_atomique(chemin, lambda f: f.write(contenu))


def importer_hex(modele, chemin):
    with open(chemin, encoding="ascii") as f:
        lignes = [ligne.strip() for ligne in f if ligne.strip()]
    if not lignes or lignes[0] != FORMAT:
        raise ValueError("format de graine inconnu")
    attendu = modele.state_dict()
    charge = {}
    i = 1
    while i < len(lignes):
        morceaux = lignes[i].split()
        if len(morceaux) < 3 or morceaux[0] != "T" or i + 1 >= len(lignes):
            raise ValueError("graine mal formee")
        nom = morceaux[1]
        try:
            forme = tuple(int(dim) for dim in morceaux[2:])
            donnees = np.frombuffer(bytes.fromhex(lignes[i + 1]), dtype="<f4")
        except (ValueError, OverflowError) as exc:
            raise ValueError("forme ou donnees hexadecimales invalides : " + nom) from exc
        if any(dim <= 0 for dim in forme):
            raise ValueError("dimension invalide : " + nom)
        if nom in charge:
            raise ValueError("tenseur duplique : " + nom)
        if nom not in attendu or tuple(attendu[nom].shape) != forme or donnees.size != int(np.prod(forme)):
            raise ValueError("tenseur incompatible : " + nom)
        if not np.isfinite(donnees).all():
            raise ValueError("valeurs non finies dans le tenseur : " + nom)
        charge[nom] = torch.from_numpy(donnees.copy()).reshape(forme)
        i += 2
    manquants = set(attendu) - set(charge)
    supplementaires = set(charge) - set(attendu)
    if manquants or supplementaires:
        raise ValueError("tenseurs manquants ou supplementaires")
    modele.load_state_dict(charge, strict=True)


def charger_checkpoint(chemin, modele, opt):
    """Charge un checkpoint PyTorch sans autoriser la deserialisation pickle arbitraire."""
    try:
        etat = torch.load(chemin, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError("PyTorch doit prendre en charge torch.load(weights_only=True)") from exc
    if not isinstance(etat, dict) or set(etat) != {"modele", "opt", "pas"}:
        raise ValueError("structure de checkpoint invalide")
    if type(etat["pas"]) is not int or etat["pas"] < 0:
        raise ValueError("compteur de pas invalide")
    if not isinstance(etat["modele"], dict) or not isinstance(etat["opt"], dict):
        raise ValueError("etats modele/optimiseur invalides")
    if not valeurs_finies(etat["modele"]) or not valeurs_finies(etat["opt"]):
        raise ValueError("checkpoint contenant des valeurs non finies")
    modele.load_state_dict(etat["modele"], strict=True)
    opt.load_state_dict(etat["opt"])
    return etat["pas"]


def lot(data, debut, fin, taille, ctx, rng):
    if taille < 1 or ctx < 1 or debut < 0 or fin > len(data) or fin - debut < ctx + 2:
        raise ValueError("segment de donnees trop court ou parametres de lot invalides")
    idx = rng.integers(debut, fin - ctx - 1, size=taille)
    x = np.stack([data[i:i + ctx] for i in idx]).astype(np.int64)
    y = np.stack([data[i + 1:i + ctx + 1] for i in idx]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def evaluer(modele, data, debut, fin, ctx, rng, n=200):
    if n < 1:
        raise ValueError("n doit etre superieur a zero")
    if debut < 0 or fin > len(data) or fin - debut < ctx + 2:
        raise ValueError("corpus de validation trop court ou bornes invalides")
    etait_en_entrainement = modele.training
    modele.eval()
    total = 0.0
    try:
        with torch.no_grad():
            for _ in range(n):
                x, y = lot(data, debut, fin, 16, ctx, rng)
                total += F.cross_entropy(modele(x).reshape(-1, VOCAB), y.reshape(-1)).item()
    finally:
        modele.train(etait_en_entrainement)
    perte = total / n
    return {"perte_moyenne_nats": perte, "bits_par_octet": perte / math.log(2), "fenetres_evaluees": n * 16}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="corpus/corpus.txt")
    p.add_argument("--graine", default="")
    p.add_argument("--sortie", default="run")
    p.add_argument("--minutes", type=float, default=5.0)
    p.add_argument("--lot", type=int, default=32)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    if (not math.isfinite(a.minutes) or a.minutes <= 0
            or a.lot < 1 or a.ctx < 2
            or not math.isfinite(a.lr) or a.lr <= 0):
        p.error("--minutes et --lr doivent etre finis et positifs ; --lot >= 1 et --ctx >= 2")
    if not os.path.isfile(a.corpus) or os.path.getsize(a.corpus) == 0:
        p.error("corpus absent ou vide : " + a.corpus)
    data = np.memmap(a.corpus, dtype=np.uint8, mode="r")
    coupe = int(len(data) * 0.98)
    if coupe < a.ctx + 2 or len(data) - coupe < a.ctx + 2:
        p.error("corpus insuffisant : il faut au moins --ctx + 2 octets dans chaque partition (entrainement et evaluation)")

    modele = Modele(ctx=a.ctx)
    opt = torch.optim.AdamW(modele.parameters(), lr=a.lr, weight_decay=0.01)
    os.makedirs(a.sortie, exist_ok=True)
    point = os.path.join(a.sortie, "dernier.pt")
    pas = 0
    if os.path.exists(point):
        pas = charger_checkpoint(point, modele, opt)
        print("reprise au pas " + str(pas))
    elif a.graine:
        importer_hex(modele, a.graine)
        print("graine chargee : " + a.graine)

    print("parametres : {:,}  octets : {:,}  entrainement : {:,}".format(
        sum(p.numel() for p in modele.parameters()), len(data), coupe), flush=True)
    limite = time.time() + a.minutes * 60
    moy = None
    while time.time() < limite:
        x, y = lot(data, 0, coupe, a.lot, a.ctx, rng)
        perte = F.cross_entropy(modele(x).reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad()
        perte.backward()
        torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        opt.step()
        pas += 1
        v = perte.item()
        moy = v if moy is None else 0.98 * moy + 0.02 * v
        if pas % 200 == 0:
            print("pas {}  perte {:.4f}  bits/octet {:.3f}".format(pas, moy, moy / math.log(2)), flush=True)
        if pas % 500 == 0:
            sauvegarder_checkpoint({"modele": modele.state_dict(), "opt": opt.state_dict(), "pas": pas}, point)

    sauvegarder_checkpoint({"modele": modele.state_dict(), "opt": opt.state_dict(), "pas": pas}, point)
    exporter_hex(modele, os.path.join(a.sortie, "checkpoint.hex"))
    ev = evaluer(modele, data, coupe, len(data), a.ctx, rng)
    ev.update({"pas": pas, "octets_entrainement": coupe, "octets_evaluation": len(data) - coupe})
    with open(os.path.join(a.sortie, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(ev, f, ensure_ascii=False, indent=2)
    print(json.dumps(ev))


if __name__ == "__main__":
    main()