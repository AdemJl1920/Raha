"""
Etape 6 - Entrainer le modele de position.

Entree : morphologie, zones fragiles et limites du medecin.
Sortie : hauteur et distance du tapis, de la goulotte et du support, position de travail de l'employe.

Evaluation honnete : les personnes du test ne sont jamais vues a l'entrainement, et chaque poste
predit est rejoue dans le moteur biomecanique exact.

    python entrainer_position.py
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"     # evite l'erreur de memoire OpenBLAS sur les PC a nombreux coeurs

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

from generer_dataset import corps
from position_commun import SORTIES, ZONES, Personne, arrondir, bilan, bilan_actuel, garde_fou

ENTREES = ["taille", "hauteur_epaule", "bras", "avant_bras", "main"] + ["poids_" + z for z in ZONES] + ["limite_epaule", "limite_poignet"]
REGLAGES = dict(n_estimators=24, max_depth=11, min_samples_leaf=4, random_state=0, n_jobs=2)


def arbre_vers_dict(a):
    t = a.tree_
    return {"g": t.children_left.tolist(), "d": t.children_right.tolist(), "f": t.feature.tolist(),
            "s": np.round(t.threshold, 2).tolist(), "v": np.round(t.value[:, :, 0], 1).tolist()}


def resumer(lignes):
    d = pd.DataFrame(lignes)
    return {"limites": d.limites_ok.mean() * 100, "sans_rouge": (d.rouges == 0).mean() * 100, "alertes": d.alertes.mean(), "rouges": d.rouges.mean()}


def main():
    df = pd.read_csv("dataset_positions.csv")
    X, Y, G = df[ENTREES], df[SORTIES], df["id_personne"]
    tr, te = next(GroupShuffleSplit(test_size=.2, random_state=0).split(X, Y, G))
    m = RandomForestRegressor(**REGLAGES).fit(X.iloc[tr], Y.iloc[tr])
    pred = m.predict(X.iloc[te])
    fixe = arrondir(Y.iloc[tr].median().values)      # reference : un seul poste moyen pour tout le monde

    res = {k: [] for k in ("actuel", "optimum", "ia", "ia_garde_fou", "poste_moyen")}
    dfte = df.iloc[te].reset_index(drop=True)
    P, courant = None, None
    for i, l in dfte.iterrows():
        idp = l.id_personne
        if idp != courant:                # une seule personne en memoire a la fois
            P, courant = Personne(corps(l.taille, {"hauteur_epaule": l.hauteur_epaule, "bras": l.bras, "avant_bras": l.avant_bras, "main": l.main})), idp
        K, ok = P.couts([l["poids_" + z] for z in ZONES], l.limite_epaule, l.limite_poignet)
        r = arrondir(pred[i])
        res["actuel"].append(bilan_actuel(P, K, ok))
        res["optimum"].append(bilan(P, K, ok, [int(l[s]) for s in SORTIES]))
        res["ia"].append(bilan(P, K, ok, r))
        res["ia_garde_fou"].append(bilan(P, K, ok, garde_fou(P, K, ok, r)))
        res["poste_moyen"].append(bilan(P, K, ok, fixe))

    L = ["RAPPORT DU MODELE DE POSITION RAHA", f"Cas : {len(df)} | personnes : {G.nunique()}",
         f"Test sur {G.iloc[te].nunique()} personnes jamais vues ({len(te)} cas)", "", "Erreur moyenne par dimension (cm) :"]
    for j, s in enumerate(SORTIES):
        L.append(f"  {s:18s} {mean_absolute_error(Y.iloc[te][s], pred[:, j]):5.2f}")
    L += ["", "Postes predits rejoues dans le moteur biomecanique exact (5 gestes) :",
          f"  {'':26s}{'limites respectees':>20s}{'sans zone rouge':>18s}{'alertes/cycle':>15s}"]
    noms = {"actuel": "Poste actuel (video)", "poste_moyen": "Poste moyen unique", "ia": "Modele seul", "ia_garde_fou": "Modele + garde-fou", "optimum": "Recherche exhaustive"}
    for k, n in noms.items():
        r = resumer(res[k]); L.append(f"  {n:26s}{r['limites']:19.1f}%{r['sans_rouge']:17.1f}%{r['alertes']:15.2f}")
    L += ["", "Importance des variables :"]
    for n, v in sorted(zip(ENTREES, m.feature_importances_), key=lambda x: -x[1])[:8]:
        L.append(f"  {n:18s} {v*100:5.1f} %")
    L += ["", "Limite : donnees simulees. Le modele reduit une exposition calculee ; il ne garantit pas l'absence de TMS."]
    rapport = "\n".join(L); print(rapport)
    open("rapport_position.txt", "w", encoding="utf-8").write(rapport + "\n")

    m.fit(X, Y)
    json.dump({"entrees": ENTREES, "sorties": SORTIES, "arbres": [arbre_vers_dict(a) for a in m.estimators_]}, open("modele_position.json", "w"), separators=(",", ":"))
    joblib.dump({"modele": m, "entrees": ENTREES, "sorties": SORTIES}, "modele_position.joblib", compress=3)


if __name__ == "__main__":
    main()
