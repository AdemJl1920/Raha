"""
Exemple : utiliser le modele d'IA entraine depuis Python.

    python utiliser_modele.py 158 170 40
        -> taille 158 cm, prise a 170 cm, 40 cm devant l'epaule
"""
import sys
import joblib
import pandas as pd
from moteur import corps_depuis_taille, SCORES

def predire(taille, hauteur_prise, distance):
    m = joblib.load("modele.joblib")
    c = corps_depuis_taille(taille)
    x = pd.DataFrame([[c["taille"], c["hauteur_epaule"], c["bras"], c["avant_bras"], hauteur_prise, distance]], columns=m["entrees"])
    angles = dict(zip(m["sorties"], m["modele"].predict(x)[0]))
    scores = {z: f(angles[col]) for z, (f, col, _) in SCORES.items()}
    return angles, scores

if __name__ == "__main__":
    t, h, d = (float(v) for v in (sys.argv[1:4] if len(sys.argv) >= 4 else (158, 170, 40)))
    angles, scores = predire(t, h, d)
    print(f"Taille {t:.0f} cm, prise a {h:.0f} cm, {d:.0f} cm devant l'epaule")
    for k, v in angles.items():
        print(f"  {k:14s} {v:7.1f} deg")
    print("  Scores (inspires de RULA) :", scores)
