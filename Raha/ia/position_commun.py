"""
Raha - outils communs au modele de position.

Pour une personne, on calcule une fois pour toutes sa posture (moteur biomecanique exact)
sur une grille de hauteurs et de distances. On peut ensuite evaluer un poste complet tres vite.

Un poste = 5 gestes : prendre sur la goulotte, poser et controler sur le support (x3), poser sur le tapis.
"""
import numpy as np

from moteur import simuler_prise

ZONES = ["epaule", "coude", "poignet", "cou", "tronc"]
SORTIES = ["tapis_hauteur", "tapis_distance", "goulotte_hauteur", "goulotte_distance",
           "support_hauteur", "support_distance", "avance", "plateforme"]
HS = np.arange(50, 161)      # hauteurs de prise testees (cm)
DS = np.arange(20, 61)       # distances de prise testees (cm)
REPRISE, AVANCE = 12, 20     # main 12 cm au-dessus du tapis, 20 cm apres son bord
BORNES = {"tapis_hauteur": (70, 126), "tapis_distance": (20, 40), "goulotte_hauteur": (84, 140), "goulotte_distance": (28, 50),
          "support_hauteur": (90, 140), "support_distance": (24, 52), "avance": (-10, 10), "plateforme": (0, 20)}
ANTECEDENTS = {"aucun": 1.0, "gene": 1.3, "douleur": 1.6, "patho": 2.0}
LIM_EPAULE = {"aucun": 90, "gene": 75, "douleur": 60, "patho": 60}
LIM_POIGNET = {"aucun": 30, "gene": 20, "douleur": 15, "patho": 15}


class Personne:
    """Posture et notes d'une personne sur toute la grille."""
    def __init__(self, corps):
        self.corps = corps
        A = np.zeros((len(HS), len(DS), 5))
        for i, h in enumerate(HS):
            for j, d in enumerate(DS):
                a = simuler_prise(corps, float(h), float(d))
                A[i, j] = [a["angle_epaule"], a["angle_coude"], a["angle_poignet"], a["angle_cou"], a["angle_tronc"]]
        self.A = A
        ep, co, po, cou, tr = (A[..., k] for k in range(5))
        S = np.stack([1 + (ep >= 20) * 1 + (ep >= 45) + (ep >= 90),
                      np.where((co >= 60) & (co <= 100), 1, 2),
                      np.where(po < 1, 1, np.where(po <= 15, 2, 3)),
                      np.where(cou > 5, 4, np.where(-cou < 10, 1, np.where(-cou < 20, 2, 3))),
                      1 + (tr >= 1) * 1 + (tr >= 20) + (tr >= 60)], axis=-1)
        self.S = S
        self.rouges = (S >= 3).sum(-1)                      # zones a risque eleve (le coude plafonne a 2)
        self.alertes = (S > 1).sum(-1)
        self.E = np.stack([np.maximum(ep, 0) / 45, np.abs(co - 80) / 40, po / 15,
                           np.maximum(-cou, 0) / 20 + np.maximum(cou, 0) / 5, tr / 20], axis=-1) ** 2
        self.h_coude = corps["hauteur_epaule"] - corps["bras"]

    def couts(self, poids, lim_epaule, lim_poignet):
        """Cout de chaque prise : limites du medecin d'abord, puis zones fragiles, puis confort."""
        f = np.asarray(poids)
        ok = (self.A[..., 0] <= lim_epaule) & (self.A[..., 4] <= 20) & (self.A[..., 2] <= lim_poignet)
        trop_haut = HS[:, None] > self.h_coude + 18
        K = (~ok) * 1000.0 + trop_haut * 2000.0 + 100.0 * self.rouges + ((3 * (self.S - 1) + self.E) * f).sum(-1)
        return K, ok


def ij(h, d):
    return int(np.clip(round(h), 50, 160)) - 50, int(np.clip(round(d), 20, 60)) - 20


def gestes(r, oD=None, oH=None):
    oD = r[6] if oD is None else oD
    oH = r[7] if oH is None else oH
    return [ij(h - oH, d - oD) for h, d in ((r[2], r[3]), (r[4], r[5]), (r[4], r[5]), (r[4] + 4, r[5]), (r[0] + REPRISE, r[1] + AVANCE))]


def rang_position(P, K, r, oD, oH):
    g = gestes(r, oD, oH)
    return sum(200 * P.rouges[x] + 50 * P.alertes[x] + K[x] for x in g) + oH * .05 + abs(oD) * .02


def meilleure_position(P, K, r):
    return min(((rang_position(P, K, r, oD, oH), oD, oH) for oH in range(0, 21, 2) for oD in range(-10, 11, 2)))[1:]


def optimiser(P, K):
    """Recherche exhaustive : c'est la reponse que le modele apprend a reproduire."""
    tapis = []
    for h in range(70, 127, 2):
        k, d = min((K[ij(h + REPRISE, d + AVANCE)], d) for d in range(20, 41, 2))
        tapis.append((k, h, d))
    _, gH, gD = min((K[ij(h, d)], h, d) for h in range(84, 141, 2) for d in range(28, 51, 2))
    meilleur = None
    for h in range(90, 141, 2):
        for d in range(24, 53, 2):
            ks = 2 * K[ij(h, d)] + K[ij(h + 4, d)]
            for kt, tH, tD in tapis:
                if tH <= h - 11 and (meilleur is None or ks + kt < meilleur[0]):
                    meilleur = (ks + kt, h, d, tH, tD)
    r = [meilleur[3], meilleur[4], gH, gD, meilleur[1], meilleur[2], 0, 0]
    r[6], r[7] = meilleure_position(P, K, r)
    return r


def arrondir(v):
    """Ramene une prediction sur des dimensions realisables (pas de 2 cm, support au-dessus du tapis)."""
    r = [int(np.clip(2 * round(x / 2), *BORNES[n])) for x, n in zip(v, SORTIES)]
    r[4] = max(r[4], min(r[0] + 12, 140))
    r[0] = min(r[0], r[4] - 12)
    return r


def bilan(P, K, ok, r):
    g = gestes(r)
    return {"limites_ok": all(ok[x] for x in g), "rouges": int(sum(P.rouges[x] for x in g)),
            "alertes": int(sum(P.alertes[x] for x in g)), "cout": float(sum(K[x] for x in g))}


def bilan_actuel(P, K, ok):
    """Poste de la video : la prise derriere l'operatrice ajoute une rotation du tronc (+1 point, comme dans RULA)."""
    g = [ij(104, 60), ij(105, 32), ij(112, 30), ij(118, 28), ij(88, 52)]
    tronc = P.S[g[0]][4]
    return {"limites_ok": all(ok[x] for x in g), "rouges": int(sum(P.rouges[x] for x in g)) + int(tronc == 2),
            "alertes": int(sum(P.alertes[x] for x in g)) + int(tronc == 1), "cout": float(sum(K[x] for x in g))}


def garde_fou(P, K, ok, r):
    """Controle la prediction avec le moteur exact et l'ajuste de +/- 4 cm seulement si un risque reste."""
    b = bilan(P, K, ok, r)
    if b["limites_ok"] and b["rouges"] == 0:
        return r
    r = list(r)
    cout = lambda x: sum(200 * P.rouges[g] + K[g] for g in gestes(x))
    for a, c in ((0, 1), (2, 3), (4, 5), (6, 7)):
        essais = []
        for da in (-4, -2, 0, 2, 4):
            for dc in (-4, -2, 0, 2, 4):
                x = list(r); x[a] += da; x[c] += dc
                x = arrondir(x)
                essais.append((cout(x), x))
        r = min(essais, key=lambda e: e[0])[1]
    return r
