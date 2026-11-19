"""
Raha - moteur de simulation biomecanique (haut du corps uniquement).

Il place une personne virtuelle devant le support du poste 1.5 Lancement
et calcule les angles du cou, du tronc, de l'epaule, du coude et du poignet
pour une prise a une hauteur et une distance donnees.

Modele simplifie (vue de profil, prise a deux dimensions). Toutes les valeurs
sont des hypotheses a valider par un ergonome.
"""
import math

# Proportions du corps en fraction de la taille.
# Epaule, bras, avant-bras et main : moyennes ANSUR II (2012), femmes et hommes confondus
#   (Gordon et al., NATICK/TR-15/007) : hauteur acromiale, acromion-radiale, radiale-stylion, longueur de main.
# Yeux et tronc : Drillis et Contini (ANSUR II ne donne pas directement ces segments ici).
PROPORTIONS = {
    "hauteur_epaule": 0.820,
    "hauteur_yeux": 0.936,
    "bras": 0.191,          # epaule -> coude
    "avant_bras": 0.150,    # coude -> poignet
    "main": 0.111 / 2,      # poignet -> centre de la prise
    "tronc": 0.288,         # hanche -> epaule
}


def corps_depuis_taille(taille_cm, facteurs=None):
    """Construit les segments du corps a partir de la taille (en cm)."""
    f = facteurs or {}
    return {k: taille_cm * v * f.get(k, 1.0) for k, v in PROPORTIONS.items()} | {"taille": taille_cm}


def _ik_bras(dx, dy, L1, L2):
    """Cinematique inverse a deux segments, coude vers le bas.
    dx : distance horizontale vers l'avant, dy : hauteur relative a l'epaule (cm).
    Retourne (angle_epaule, flexion_coude) en degres.
    angle_epaule = 0 bras le long du corps, 90 = horizontal, 180 = vertical."""
    r = math.hypot(dx, dy)
    r = min(max(r, abs(L1 - L2) + 1e-6), L1 + L2 - 1e-6)
    cos_coude = (L1**2 + L2**2 - r**2) / (2 * L1 * L2)
    interieur = math.degrees(math.acos(max(-1, min(1, cos_coude))))
    flexion_coude = 180 - interieur
    dir_cible = math.degrees(math.atan2(dx, -dy))   # 0 = vers le bas, 90 = vers l'avant
    cos_a = (L1**2 + r**2 - L2**2) / (2 * L1 * r)
    decalage = math.degrees(math.acos(max(-1, min(1, cos_a))))
    angle_epaule = dir_cible - decalage           # le coude reste sous la ligne epaule-main
    return angle_epaule, flexion_coude


def simuler_prise(corps, hauteur_prise, distance):
    """Simule une prise. distance = distance horizontale entre l'epaule et l'objet (cm)."""
    L1, L2 = corps["bras"], corps["avant_bras"] + corps["main"]
    portee = 0.97 * (L1 + L2)
    tronc = 0.0
    hors_portee = False
    # Si l'objet est trop loin, le tronc se penche vers l'avant (par pas de 1 degre)
    while True:
        t = math.radians(tronc)
        x_ep = corps["tronc"] * math.sin(t)
        y_ep = corps["hauteur_epaule"] - corps["tronc"] * (1 - math.cos(t))
        dx, dy = distance - x_ep, hauteur_prise - y_ep
        if math.hypot(dx, dy) <= portee or tronc >= 60:
            break
        if dy > 0 and tronc >= 10:   # se pencher n'aide plus pour un objet en hauteur
            break
        tronc += 1
    if math.hypot(dx, dy) > portee:
        hors_portee = True
    epaule, coude = _ik_bras(dx, dy, L1, L2)       # angle du bras par rapport a la verticale
    # Inclinaison de l'avant-bras : le poignet compense pour garder la main horizontale
    a = math.radians(epaule)
    xc, yc = L1 * math.sin(a), -L1 * math.cos(a)
    pente_avant_bras = abs(math.degrees(math.atan2(dy - yc, dx - xc)))
    poignet = max(0.0, pente_avant_bras - 30)       # droit jusqu'a 30 degres de pente
    # Cou : regard vers l'objet, le cou prend 50 % de l'inclinaison du regard, les yeux font le reste
    regard = math.degrees(math.atan2(hauteur_prise - corps["hauteur_yeux"], max(distance, 5)))
    cou = 0.5 * regard                               # positif = extension, negatif = flexion
    return {
        "angle_epaule": round(epaule, 2),
        "angle_coude": round(coude, 2),
        "angle_poignet": round(poignet, 2),
        "angle_cou": round(cou, 2),
        "angle_tronc": round(tronc, 2),
        "hors_portee": hors_portee,
    }


# ---- Notation inspiree de RULA (1 = acceptable ... 4 = tres eleve) ----
def score_epaule(a):
    return 1 if a < 20 else 2 if a < 45 else 3 if a < 90 else 4

def score_coude(a):
    return 1 if 60 <= a <= 100 else 2

def score_poignet(a):
    return 1 if a < 1 else 2 if a <= 15 else 3

def score_cou(a):
    if a > 5:            # extension (tete en arriere)
        return 4
    f = -a               # flexion
    return 1 if f < 10 else 2 if f < 20 else 3

def score_tronc(a):
    return 1 if a < 1 else 2 if a < 20 else 3 if a < 60 else 4

SCORES = {
    "epaule": (score_epaule, "angle_epaule", 4),
    "coude": (score_coude, "angle_coude", 2),
    "poignet": (score_poignet, "angle_poignet", 3),
    "cou": (score_cou, "angle_cou", 4),
    "tronc": (score_tronc, "angle_tronc", 4),
}


def noter(angles):
    return {z: f(angles[col]) for z, (f, col, _) in SCORES.items()}


def couleur(zone, s):
    maxi = SCORES[zone][2]
    if s == 1:
        return "vert"
    return "rouge" if s >= min(3, maxi) else "orange"
