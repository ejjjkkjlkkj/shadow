"""Cree la graine : poids initiaux deterministes du modele, au format EGSA hexadecimal."""
import argparse
import os

import torch

from entrainer_texte import Modele, exporter_hex

p = argparse.ArgumentParser()
p.add_argument("--graine", type=int, default=20261130)
p.add_argument("--sortie", default="graine/graine.hex")
a = p.parse_args()

torch.manual_seed(a.graine)
modele = Modele()
os.makedirs(os.path.dirname(a.sortie) or ".", exist_ok=True)
exporter_hex(modele, a.sortie)
print("graine ecrite : " + a.sortie + " (graine aleatoire " + str(a.graine) + ")")