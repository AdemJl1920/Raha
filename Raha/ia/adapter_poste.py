"""
Etape 4 - Utiliser le modele d'IA entraine pour adapter le poste a un employe.

Le modele predit la posture ; ce script teste les dimensions possibles du poste
(tapis, goulotte, support de controle) et garde celles qui respectent les limites du medecin.
L'employe ne change jamais : seul le poste est modifie.

    python adapter_poste.py 158
"""
import json
import sys

from moteur import SCORES, corps_depuis_taille
from optimiser import Foret

ZONES = ["epaule", "coude", "poignet", "cou", "tronc"]
REPRISE, AVANCE = 12, 20      # la main reste 12 cm au-dessus du tapis, 20 cm apres son bord


def niveau(zone, s):
    return 1 if s == 1 else 2 if SCORES[zone][2] <= 2 else 3 if s >= 3 else 2


def cout_prise(foret, corps, h, d, limites, poids):
    x = [corps["taille"], corps["hauteur_epaule"], corps["bras"], corps["avant_bras"], h, d]
    a = foret.predire(x)
    s = {z: SCORES[z][0](a[SCORES[z][1]]) for z in ZONES}
    ok = a["angle_epaule"] <= limites["epaule"] and a["angle_tronc"] <= limites["tronc"] and a["angle_poignet"] <= limites["poignet"]
    ecart = {"epaule": max(a["angle_epaule"], 0) / 45, "coude": abs(a["angle_coude"] - 80) / 40, "poignet": a["angle_poignet"] / 15,
             "cou": max(-a["angle_cou"], 0) / 20 + max(a["angle_cou"], 0) / 5, "tronc": a["angle_tronc"] / 20}
    coude = corps["hauteur_epaule"] - corps["bras"]
    return (0 if ok else 1000) + (2000 if h > coude + 18 else 0) + sum(
        (s[z] - 1) * poids[z] * 3 + (20 if niveau(z, s[z]) == 3 else 0) + ecart[z] ** 2 * poids[z] for z in ZONES)


def adapter(taille, limites, poids, foret):
    corps = corps_depuis_taille(taille)
    cout = lambda h, d: cout_prise(foret, corps, h, d, limites, poids)
    tapis = [min(({"k": cout(h + REPRISE, d + AVANCE), "tapis_h": h, "tapis_d": d} for d in range(20, 41, 2)), key=lambda t: t["k"]) for h in range(76, 105, 2)]
    goulotte = min(((cout(h, d), h, d) for h in range(90, 119, 2) for d in range(28, 51, 2)), key=lambda g: g[0])
    meilleur = None
    for h in range(96, 119, 2):
        for d in range(24, 41, 2):
            ks = 2 * cout(h, d) + cout(h + 4, d)
            for t in tapis:
                if t["tapis_h"] <= h - 11 and (meilleur is None or ks + t["k"] < meilleur[0]):
                    meilleur = (ks + t["k"], h, d, t["tapis_h"], t["tapis_d"])
    return {"tapis_hauteur": meilleur[3], "tapis_distance": meilleur[4], "goulotte_hauteur": goulotte[1], "goulotte_distance": goulotte[2],
            "support_hauteur": meilleur[1], "support_distance": meilleur[2]}


if __name__ == "__main__":
    taille = float(sys.argv[1]) if len(sys.argv) > 1 else 158
    limites = {"epaule": 60, "tronc": 20, "poignet": 15}                 # limites fixees par le medecin (exemple)
    poids = {"epaule": 2.0, "coude": 1.0, "poignet": 1.6, "cou": 1.0, "tronc": 1.0}   # zones fragiles (exemple)
    print(json.dumps(adapter(taille, limites, poids, Foret()), indent=2, ensure_ascii=False))
