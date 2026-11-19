"""
Etape 7 - Demander au modele la bonne position de travail pour un employe.

    python predire_position.py 158 --epaule patho --poignet douleur

Le poste predit est ensuite controle par le moteur biomecanique exact (garde-fou).
L'employe ne change jamais : seul le poste est adapte. Aucune comparaison entre personnes.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"     # evite l'erreur de memoire OpenBLAS sur les PC a nombreux coeurs

import argparse

import joblib
import pandas as pd

from moteur import corps_depuis_taille
from position_commun import ANTECEDENTS, LIM_EPAULE, LIM_POIGNET, SORTIES, ZONES, Personne, arrondir, bilan, garde_fou

NOMS = {"tapis_hauteur": "Hauteur du tapis", "tapis_distance": "Distance du tapis", "goulotte_hauteur": "Hauteur de la goulotte",
        "goulotte_distance": "Distance de la goulotte", "support_hauteur": "Hauteur du support", "support_distance": "Distance du support",
        "avance": "Position : avance vers le tapis", "plateforme": "Position : plateforme"}


def main():
    p = argparse.ArgumentParser(); p.add_argument("taille", type=float)
    for z in ZONES:
        p.add_argument("--" + z, choices=list(ANTECEDENTS), default="aucun")
    a = p.parse_args()
    ant = {z: getattr(a, z) for z in ZONES}
    c = corps_depuis_taille(a.taille)
    m = joblib.load("modele_position.joblib")
    poids = [ANTECEDENTS[ant[z]] for z in ZONES]; le, lp = LIM_EPAULE[ant["epaule"]], LIM_POIGNET[ant["poignet"]]
    x = pd.DataFrame([[a.taille, c["hauteur_epaule"], c["bras"], c["avant_bras"], c["main"] * 2] + poids + [le, lp]], columns=m["entrees"])
    P = Personne(c); K, ok = P.couts(poids, le, lp)
    r = garde_fou(P, K, ok, arrondir(m["modele"].predict(x)[0])); b = bilan(P, K, ok, r)
    for s, v in zip(SORTIES, r):
        print(f"  {NOMS[s]:34s}{v:5d} cm")
    print(f"  Limites du medecin : {'respectees' if b['limites_ok'] else 'depassees'} | zones a risque eleve : {b['rouges']} | alertes moyennes et elevees : {b['alertes']}")


if __name__ == "__main__":
    main()
