"""
Etape 5 - Generer le dataset du modele de position.

Pour chaque cas (une morphologie + des antecedents + des limites du medecin), une recherche exhaustive
avec le moteur biomecanique trouve le poste et la position de travail les moins exposants.
Morphologies : statistiques publiees ANSUR II. Antecedents : tires au hasard, entierement fictifs.

    python generer_positions.py
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"     # evite l'erreur de memoire OpenBLAS sur les PC a nombreux coeurs

import csv
import random

from generer_dataset import corps, morphologie_statistique
from position_commun import ANTECEDENTS, LIM_EPAULE, LIM_POIGNET, SORTIES, ZONES, Personne, optimiser

N_PERSONNES, CAS_PAR_PERSONNE, GRAINE = 2000, 10, 7


def main():
    rng = random.Random(GRAINE)
    cols = ["id_personne", "sexe", "taille", "hauteur_epaule", "bras", "avant_bras", "main"] + ["poids_" + z for z in ZONES] + ["limite_epaule", "limite_poignet"] + SORTIES
    with open("dataset_positions.tmp", "w", newline="") as f:   # le dataset existant reste intact si on interrompt
        w = csv.writer(f); w.writerow(cols)
        for idp in range(N_PERSONNES):
            sexe = "FH"[idp % 2]
            t, seg = morphologie_statistique(sexe, rng)
            c = corps(t, seg); P = Personne(c)
            for _ in range(CAS_PAR_PERSONNE):
                ant = {z: rng.choices(list(ANTECEDENTS), weights=(55, 20, 15, 10))[0] for z in ZONES}
                poids = [ANTECEDENTS[ant[z]] for z in ZONES]
                le, lp = LIM_EPAULE[ant["epaule"]], LIM_POIGNET[ant["poignet"]]
                K, _ = P.couts(poids, le, lp)
                w.writerow([idp, sexe, round(t, 1), round(c["hauteur_epaule"], 1), round(c["bras"], 1), round(c["avant_bras"], 1), round(seg["main"], 1)] + poids + [le, lp] + optimiser(P, K))
            if idp % 500 == 0:
                print(idp, "personnes", flush=True)
    os.replace("dataset_positions.tmp", "dataset_positions.csv")
    print("dataset_positions.csv :", N_PERSONNES * CAS_PAR_PERSONNE, "cas")


if __name__ == "__main__":
    main()
