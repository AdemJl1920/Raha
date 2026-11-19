"""
Etape 1 - Generer le dataset de Raha a partir d'ANSUR II.

ANSUR II (2012 Anthropometric Survey of U.S. Army Personnel) : 93 mesures sur
1 986 femmes et 4 082 hommes. Deux modes :

  python generer_dataset.py --ansur ANSUR_II_FEMALE_Public.csv ANSUR_II_MALE_Public.csv
      -> utilise les MESURES REELLES de chaque personne (taille, hauteur acromiale,
         longueur du bras, de l'avant-bras et de la main).

  python generer_dataset.py
      -> sans les fichiers : tire 2 000 morphologies avec les moyennes et ecarts-types
         publies dans le rapport ANSUR II (Gordon et al., 2014). Chaque segment suit la
         proportion moyenne a la taille + une variation individuelle calculee a partir
         de l'ecart-type publie. La dispersion des tailles est elargie (x1,4) pour couvrir
         aussi les tailles tunisiennes (environ 157 cm pour les femmes, 171 cm pour les hommes).

Chaque personne est placee sur 25 configurations du poste ATTEIGNABLES (les prises hors
de portee sont ecartees, car une personne reelle se deplacerait). Aucune donnee medicale.
"""
import argparse, csv, math, random
from moteur import simuler_prise, noter

N_PERSONNES, N_CONFIGS, GRAINE = 2000, 25, 42
# Statistiques publiees ANSUR II, en cm : (moyenne, ecart-type)
ANSUR = {
  "F": {"taille": (162.85, 6.42), "hauteur_epaule": (133.51, 5.81), "bras": (31.12, 1.72), "avant_bras": (24.13, 1.52), "main": (18.11, 1.01)},
  "H": {"taille": (175.62, 6.86), "hauteur_epaule": (144.07, 6.33), "bras": (33.52, 1.75), "avant_bras": (26.79, 1.54), "main": (19.33, 0.99)},
}

def morphologie_statistique(sexe, rng):
    a = ANSUR[sexe]; mt, st = a["taille"]
    t = min(max(rng.gauss(mt, st * 1.4), 140), 200)
    seg = {}
    for k in ("hauteur_epaule", "bras", "avant_bras", "main"):
        m, s = a[k]; ratio = m / mt
        resid = math.sqrt(max(s**2 - (ratio * st)**2, 0)) / m      # variation non expliquee par la taille
        seg[k] = t * ratio * (1 + rng.gauss(0, resid))
    return t, seg

def morphologies_csv(fichiers):
    out = []
    for chemin, sexe in zip(fichiers, ("F", "H")):
        with open(chemin, newline="", encoding="latin-1") as f:
            for l in csv.DictReader(f):
                g = lambda c: float(l[c]) / 10                         # mm -> cm
                out.append((sexe, g("stature"), {"hauteur_epaule": g("acromialheight"), "bras": g("acromionradialelength"),
                                                  "avant_bras": g("radialestylionlength"), "main": g("handlength")}))
    return out

def corps(t, seg):
    return {"taille": t, "hauteur_epaule": seg["hauteur_epaule"], "bras": seg["bras"], "avant_bras": seg["avant_bras"],
            "main": seg["main"] / 2, "tronc": 0.288 * t, "hauteur_yeux": 0.936 * t}

def main():
    p = argparse.ArgumentParser(); p.add_argument("--ansur", nargs=2, metavar=("FEMMES", "HOMMES")); p.add_argument("--sortie", default="dataset_poste15.csv")
    args = p.parse_args(); rng = random.Random(GRAINE)
    if args.ansur: personnes = morphologies_csv(args.ansur); source = "mesures reelles ANSUR II"
    else:
        personnes = [(s, *morphologie_statistique(s, rng)) for s in ("F", "H") * (N_PERSONNES // 2)]; source = "statistiques publiees ANSUR II"
    cols = ["id_personne","sexe","taille","hauteur_epaule","bras","avant_bras","main","hauteur_prise","distance",
            "angle_epaule","angle_coude","angle_poignet","angle_cou","angle_tronc","score_epaule","score_coude","score_poignet","score_cou","score_tronc"]
    n = ecartees = 0
    with open(args.sortie, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for idp, (sexe, t, seg) in enumerate(personnes):
            c = corps(t, seg); gardees = essais = 0
            while gardees < N_CONFIGS and essais < 200:
                essais += 1
                h, d = rng.uniform(80, 200), rng.uniform(20, 60)
                a = simuler_prise(c, h, d)
                if a["hors_portee"]: ecartees += 1; continue
                s = noter(a); gardees += 1; n += 1
                w.writerow([idp, sexe, round(t,1), round(c["hauteur_epaule"],1), round(c["bras"],1), round(c["avant_bras"],1), round(seg["main"],1),
                            round(h,1), round(d,1), a["angle_epaule"], a["angle_coude"], a["angle_poignet"], a["angle_cou"], a["angle_tronc"],
                            s["epaule"], s["coude"], s["poignet"], s["cou"], s["tronc"]])
    print(f"Source : {source} | {len(personnes)} personnes | {n} lignes | {ecartees} prises hors de portee ecartees -> {args.sortie}")

if __name__ == "__main__":
    main()
