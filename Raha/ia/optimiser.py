"""
Etape 3 - Optimiser le poste pour un travailleur, avec le modele d'IA.

1. Charge le profil fixe du medecin (travailleur_demo.json, sinon Travailleuse A integree).
2. Le modele predit les angles pour des milliers de configurations du poste.
3. Garde celles qui respectent les limites du medecin et ne creent aucun transfert de risque.
4. Calcule 3 reglages S/M/L du support pour toute une equipe (sans comparer les personnes).
5. Projette l'exposition a 6 mois : poste actuel vs poste adapte.
Sortie : resultats_optimisation.json
"""
import json
import os
from itertools import combinations

import numpy as np

from moteur import SCORES, corps_depuis_taille

ZONES = ["epaule", "coude", "poignet", "cou", "tronc"]

PROFIL_DEFAUT = {  # Profil entierement fictif
    "id": "TRV-DEMO-001", "nom": "Travailleuse A", "taille_cm": 158, "poids_kg": 66,
    "zones_fragiles": {"epaule": 2.0, "poignet": 1.5},   # poids du risque pour ses zones atteintes
    "limites_medecin": {"angle_epaule_max": 60, "angle_tronc_max": 20, "angle_poignet_max": 15},
    "travail": {"chaussures_par_jour": 340, "jours_par_mois": 22, "part_prises_haut": 0.5},
}
POSTE_ACTUEL = {"niveau_bas": 128, "niveau_haut": 170, "distance": 40}


class Foret:
    """Lit modele.json et predit comme scikit-learn (moyenne des arbres)."""
    def __init__(self, chemin="modele.json"):
        m = json.load(open(chemin))
        self.entrees, self.sorties, self.arbres = m["entrees"], m["sorties"], m["arbres"]

    def predire(self, x):
        total = np.zeros(len(self.sorties))
        for a in self.arbres:
            n = 0
            while a["g"][n] != -1:
                n = a["g"][n] if x[a["f"][n]] <= a["s"][n] else a["d"][n]
            total += a["v"][n]
        return dict(zip(self.sorties, total / len(self.arbres)))


def evaluer(foret, corps, hauteur, distance):
    x = [corps["taille"], corps["hauteur_epaule"], corps["bras"], corps["avant_bras"], hauteur, distance]
    angles = foret.predire(x)
    scores = {z: SCORES[z][0](angles[SCORES[z][1]]) for z in ZONES}
    return angles, scores


def risque(scores, fragiles):
    return sum((scores[z] - 1) * fragiles.get(z, 1.0) for z in ZONES)


def cout_continu(angles, fragiles):
    """Ecart a la posture neutre, zone par zone (0 = neutre). Sert a departager
    les configurations qui ont les memes scores, et a calculer les reglages S/M/L."""
    ecarts = {"epaule": max(angles["angle_epaule"], 0) / 45,
              "coude": abs(angles["angle_coude"] - 80) / 40,
              "poignet": angles["angle_poignet"] / 15,
              "cou": (max(-angles["angle_cou"], 0) / 20) + (max(angles["angle_cou"], 0) / 5),
              "tronc": angles["angle_tronc"] / 20}
    return sum(e**2 * fragiles.get(z, 1.0) for z, e in ecarts.items())


def respecte(angles, lim):
    return (angles["angle_epaule"] <= lim["angle_epaule_max"]
            and angles["angle_tronc"] <= lim["angle_tronc_max"]
            and angles["angle_poignet"] <= lim["angle_poignet_max"])


def optimiser_personne(foret, profil):
    corps = corps_depuis_taille(profil["taille_cm"])
    lim, frag = profil["limites_medecin"], profil["zones_fragiles"]
    ref_angles, ref_scores = evaluer(foret, corps, POSTE_ACTUEL["niveau_haut"], POSTE_ACTUEL["distance"])
    candidats = []
    for h in range(80, 201):
        for d in range(25, 51, 5):
            a, s = evaluer(foret, corps, h, d)
            if not respecte(a, lim):
                continue
            # Transfert de risque : une zone pire qu'au niveau bas actuel est refusee
            _, s_bas = evaluer(foret, corps, POSTE_ACTUEL["niveau_bas"], POSTE_ACTUEL["distance"])
            if any(s[z] > max(s_bas[z], 2) for z in ZONES):
                continue
            candidats.append((risque(s, frag), cout_continu(a, frag), h, d, a, s))
    candidats.sort(key=lambda c: (c[0], c[1]))
    meilleur = candidats[0]
    plage = sorted(c[2] for c in candidats if c[0] == meilleur[0] and c[3] == meilleur[3])
    return corps, ref_angles, ref_scores, meilleur, (plage[0], plage[-1]), len(candidats)


def reglages_sml(foret, tailles, distance=40):
    """Cherche 3 hauteurs du support ; chaque operatrice choisit le reglage le plus confortable."""
    hauteurs = list(range(100, 151, 2))
    cout = {}
    for t in tailles:
        corps = corps_depuis_taille(t)
        for h in hauteurs:
            a, _ = evaluer(foret, corps, h, distance)
            cout[(t, h)] = cout_continu(a, {})
    meilleur = min(combinations(hauteurs, 3),
                   key=lambda tri: sum(min(cout[(t, h)] for h in tri) for t in tailles))
    return dict(zip(("S", "M", "L"), meilleur))


def projection_6_mois(foret, corps, profil, niveaux, distance):
    """Compte, par zone, les prises a risque eleve (score >= 3) et moyen (score 2) sur 6 mois."""
    tr = profil["travail"]
    prises = tr["chaussures_par_jour"] * tr["jours_par_mois"] * 6
    parts = {"haut": tr["part_prises_haut"], "bas": 1 - tr["part_prises_haut"]}
    resultat = {"eleve": {z: 0 for z in ZONES}, "moyen": {z: 0 for z in ZONES}}
    for niveau, part in parts.items():
        _, s = evaluer(foret, corps, niveaux[niveau], distance)
        for z in ZONES:
            if s[z] >= 3:
                resultat["eleve"][z] += round(prises * part)
            elif s[z] == 2:
                resultat["moyen"][z] += round(prises * part)
    return resultat


def main():
    foret = Foret()
    profil = json.load(open("travailleur_demo.json")) if os.path.exists("travailleur_demo.json") else PROFIL_DEFAUT
    profil = {**PROFIL_DEFAUT, **profil}
    corps, ref_a, ref_s, best, plage, n_ok = optimiser_personne(foret, profil)
    r, c, h, d, a, s = best

    avant = projection_6_mois(foret, corps, profil,
                              {"haut": POSTE_ACTUEL["niveau_haut"], "bas": POSTE_ACTUEL["niveau_bas"]},
                              POSTE_ACTUEL["distance"])
    apres = projection_6_mois(foret, corps, profil, {"haut": h, "bas": h}, d)
    equipe = [152, 155, 158, 161, 164, 167, 170, 173, 176, 180]   # exemple d'equipe, hypothese
    sml = reglages_sml(foret, equipe)

    print(f"Profil : {profil['nom']} ({profil['taille_cm']} cm)")
    print(f"Poste actuel, prise a {POSTE_ACTUEL['niveau_haut']} cm : epaule {ref_a['angle_epaule']:.0f} deg, scores {ref_s}")
    print(f"Poste adapte : prise a {h} cm, distance {d} cm -> epaule {a['angle_epaule']:.0f} deg, scores {s}")
    print(f"Plage acceptable : {plage[0]} a {plage[1]} cm ({n_ok} configurations valides)")
    print(f"Prises a risque sur 6 mois, avant : {avant}")
    print(f"Prises a risque sur 6 mois, apres : {apres}")
    print(f"Reglages S/M/L du support pour l'equipe exemple : {sml}")

    json.dump({"profil": profil["id"], "poste_actuel": POSTE_ACTUEL,
               "recommandation": {"hauteur_prise": h, "distance": d, "plage": plage,
                                  "angles": {k: round(v, 1) for k, v in a.items()}, "scores": s},
               "projection_6_mois": {"avant": avant, "apres": apres},
               "reglages_sml": sml},
              open("resultats_optimisation.json", "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
