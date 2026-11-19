"""
Etape 2 - Entrainer et evaluer le modele d'IA de Raha.

Le modele (Random Forest) predit les 5 angles du haut du corps a partir de la
morphologie et des dimensions du poste. Les scores sont ensuite calcules avec
la notation inspiree de RULA, ce qui garde le resultat explicable.

Evaluation honnete : les personnes du test ne sont JAMAIS vues a l'entrainement.
Sorties : modele.json (lu par les pages web, sans serveur), modele.joblib (scikit-learn, pour Python) et rapport_modele.txt
"""
import json

import joblib

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

from moteur import SCORES

ENTREES = ["taille", "hauteur_epaule", "bras", "avant_bras", "hauteur_prise", "distance"]
SORTIES = ["angle_epaule", "angle_coude", "angle_poignet", "angle_cou", "angle_tronc"]
ZONES = ["epaule", "coude", "poignet", "cou", "tronc"]


def arbre_vers_dict(arbre):
    t = arbre.tree_
    return {"g": t.children_left.tolist(), "d": t.children_right.tolist(),
            "f": t.feature.tolist(), "s": np.round(t.threshold, 3).tolist(),
            "v": np.round(t.value[:, :, 0], 2).tolist()}


def main():
    df = pd.read_csv("dataset_poste15.csv")
    X, Y, groupes = df[ENTREES], df[SORTIES], df["id_personne"]

    # 80 % des personnes pour apprendre, 20 % de personnes inconnues pour tester
    tr, te = next(GroupShuffleSplit(test_size=0.2, random_state=0).split(X, Y, groupes))
    modele = RandomForestRegressor(n_estimators=20, max_depth=10, min_samples_leaf=3,
                                   random_state=0, n_jobs=-1)
    modele.fit(X.iloc[tr], Y.iloc[tr])
    pred = pd.DataFrame(modele.predict(X.iloc[te]), columns=SORTIES)

    lignes = ["RAPPORT DU MODELE RAHA",
              f"Personnes : {df.id_personne.nunique()} | lignes : {len(df)}",
              f"Test sur {groupes.iloc[te].nunique()} personnes jamais vues", "",
              "Erreur moyenne par angle (degres) et accord du score par zone :"]
    for zone, col in zip(ZONES, SORTIES):
        f = SCORES[zone][0]
        mae = mean_absolute_error(Y.iloc[te][col], pred[col])
        vrai = Y.iloc[te][col].map(f).values
        predit = pred[col].map(f).values
        accord = (vrai == predit).mean() * 100
        lignes.append(f"  {zone:8s} erreur {mae:5.2f} deg | score identique {accord:5.1f} %")

    lignes += ["", "Importance des variables (ce qui pese le plus sur les angles) :"]
    for nom, imp in sorted(zip(ENTREES, modele.feature_importances_), key=lambda x: -x[1]):
        lignes.append(f"  {nom:15s} {imp*100:5.1f} %")
    rapport = "\n".join(lignes)
    print(rapport)
    open("rapport_modele.txt", "w").write(rapport + "\n")

    # Reentrainement sur toutes les personnes pour le modele final
    modele.fit(X, Y)
    json.dump({"entrees": ENTREES, "sorties": SORTIES,
               "importance": dict(zip(ENTREES, np.round(modele.feature_importances_, 4).tolist())),
               "arbres": [arbre_vers_dict(a) for a in modele.estimators_]},
              open("modele.json", "w"), separators=(",", ":"))
    joblib.dump({"modele": modele, "entrees": ENTREES, "sorties": SORTIES}, "modele.joblib", compress=3)
    print("Modele exporte -> modele.json et modele.joblib")


if __name__ == "__main__":
    main()
