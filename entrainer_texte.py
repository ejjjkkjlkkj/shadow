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
        if nom == "masque":
            continue
        t = tenseur.detach().cpu().to(torch.float32).contiguous()
        lignes.append("T " + nom + " " + " ".join(str(s) for s in t.shape))
        lignes.append(t.numpy().astype("<f4").tobytes().hex())
    with open(chemin, "w", encoding="ascii") as f:
        f.write("\n".join(lignes) + "\n")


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
        if morceaux[0] != "T" or i + 1 >= len(lignes):
            raise ValueError("graine mal formee")
        nom = morceaux[1]
        forme = tuple(int(s) for s in morceaux[2:])
        donnees = np.frombuffer(bytes.fromhex(lignes[i + 1]), dtype="<f4")
        if nom not in attendu or tuple(attendu[nom].shape) != forme or donnees.size != int(np.prod(forme)):
            raise ValueError("tenseur incompatible : " + nom)
        charge[nom] = torch.from_numpy(donnees.copy()).reshape(forme)
        i += 2
    manquants = set(attendu) - set(charge) - {"masque"}
    if manquants:
        raise ValueError("tenseurs manquants : " + ", ".join(sorted(manquants)))
    modele.load_state_dict(charge, strict=False)


def lot(data, debut, fin, taille, ctx, rng):
    idx = rng.integers(debut, fin - ctx - 1, size=taille)
    x = np.stack([data[i:i + ctx] for i in idx]).astype(np.int64)
    y = np.stack([data[i + 1:i + ctx + 1] for i in idx]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def evaluer(modele, data, debut, fin, ctx, rng, n=200):
    modele.eval()
    total = 0.0
    with torch.no_grad():
        for _ in range(n):
            x, y = lot(data, debut, fin, 16, ctx, rng)
            total += F.cross_entropy(modele(x).reshape(-1, VOCAB), y.reshape(-1)).item()
    modele.train()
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
    data = np.memmap(a.corpus, dtype=np.uint8, mode="r")
    coupe = int(len(data) * 0.98)

    modele = Modele(ctx=a.ctx)
    opt = torch.optim.AdamW(modele.parameters(), lr=a.lr, weight_decay=0.01)
    os.makedirs(a.sortie, exist_ok=True)
    point = os.path.join(a.sortie, "dernier.pt")
    pas = 0
    if os.path.exists(point):
        etat = torch.load(point, map_location="cpu")
        modele.load_state_dict(etat["modele"])
        opt.load_state_dict(etat["opt"])
        pas = etat["pas"]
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
            torch.save({"modele": modele.state_dict(), "opt": opt.state_dict(), "pas": pas}, point)

    torch.save({"modele": modele.state_dict(), "opt": opt.state_dict(), "pas": pas}, point)
    exporter_hex(modele, os.path.join(a.sortie, "checkpoint.hex"))
    ev = evaluer(modele, data, coupe, len(data), a.ctx, rng)
    ev.update({"pas": pas, "octets_entrainement": coupe, "octets_evaluation": len(data) - coupe})
    with open(os.path.join(a.sortie, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(ev, f, ensure_ascii=False, indent=2)
    print(json.dumps(ev))


if __name__ == "__main__":
    main()