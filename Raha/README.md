# Raha — Jumeau numérique du poste pour prévenir les TMS

> Ajuster le poste, épargner le corps. — Équipe Fekra 3tayer

SSTHack · poste 1.5 Lancement (MARTEK). Raha simule le poste de travail et la personne (haut du corps),
évalue le risque par zone avec un modèle d'IA, puis propose les dimensions du poste qui respectent les
limites fixées par le médecin du travail. Aucune sélection de personnes : on adapte toujours le poste.

## Lancer l'application
Ouvrir **`app/raha_medecin.html`** dans Chrome (double-clic). Aucun serveur ni Internet nécessaire.
Profil démo : `dr.guetari@raha.tn` / `demo2026`.

| Fichier | Contenu |
|---|---|
| `app/raha_medecin.html` | **Application principale** : espace médecin, employés, antécédents et TMS par zone, jumeau numérique 3D, résultats |
| `app/operatrice.glb.js`, `app/atelier.glb.js` | Opératrice et atelier modélisés dans Blender |
| `livrables/` | Fiche solution, calcul économique, protocole terrain, dépôt Git, architecture, pitch |
| `logo/` | Logos Raha (sombre, clair, icône, symbole) |

## Structure
```
Raha/
├── ia/                      Intelligence artificielle (Python)
│   ├── moteur.py            Moteur biomécanique : corps, cinématique du bras, notation RULA
│   ├── generer_dataset.py   Génère le dataset (morphologies ANSUR II)
│   ├── entrainer.py         Entraîne et évalue le Random Forest
│   ├── optimiser.py         Poste adapté, réglages S/M/L, projection à 6 mois
│   ├── utiliser_modele.py   Exemple d'utilisation du modèle entraîné
│   ├── dataset_poste15.csv  Dataset d'entraînement (50 000 lignes)
│   ├── modele.joblib        MODÈLE ENTRAÎNÉ (scikit-learn)
│   ├── modele.json          Même modèle, exporté pour les pages web
│   ├── rapport_modele.txt   Précision du modèle
│   └── requirements.txt
├── app/                     Application prête à l'emploi (Three.js MIT et modèles intégrés)
├── livrables/               Livrables du hackathon
└── logo/                    Identité visuelle
```

## Environnement 3D Blender et poste adapté par l'IA
L'application principale affiche l'opératrice et l'atelier modélisés dans Blender, côte à côte : poste actuel et poste adapté.
Copier **`operatrice.glb.js`** et **`atelier.glb.js`** dans le dossier `app/`, à côté de `raha_medecin.html`.
Sans ces deux fichiers, un mannequin et un atelier simplifiés s'affichent.

Le modèle entraîné prédit la posture pour chaque dimension testée du tapis, de la goulotte et du support.
On garde le poste qui respecte les limites du médecin : `python adapter_poste.py 158` (dossier `ia/`).
La rotation du tronc n'est pas apprise par le modèle : elle ajoute un point au score du tronc, comme dans RULA.

## Modèle de position
Un second modèle prédit directement le poste et la position de travail adaptés à un employé.
- **Entrées :** morphologie, zones fragiles et limites du médecin.
- **Sorties :** hauteur et distance du tapis, de la goulotte et du support, avance et plateforme.
- **Données :** 20 000 cas simulés (2 000 morphologies ANSUR II × 10 profils fictifs), résolus par recherche exhaustive.
- **Contrôle :** chaque poste prédit est rejoué dans le moteur biomécanique ; un garde-fou l'ajuste de ±4 cm si un risque élevé reste.
- **Résultats :** voir `ia/rapport_position.txt`. Le modèle réduit une exposition calculée ; il ne garantit pas l'absence de TMS.

```bash
cd ia
python generer_positions.py     # -> dataset_positions.csv
python entrainer_position.py    # -> modele_position.joblib, modele_position.json, rapport_position.txt
python predire_position.py 158 --epaule patho --poignet douleur
```

## Refaire toute la chaîne
```bash
cd ia
pip install -r requirements.txt
python generer_dataset.py     # 2 000 morphologies × 25 postes atteignables = 50 000 lignes
python entrainer.py           # -> modele.joblib, modele.json, rapport_modele.txt
python optimiser.py           # exemple : Travailleuse A
python utiliser_modele.py 158 170 40
```
Avec les fichiers individuels ANSUR II :
`python generer_dataset.py --ansur ANSUR_II_FEMALE_Public.csv ANSUR_II_MALE_Public.csv`

## Le modèle d'IA
- **Type :** Random Forest (scikit-learn), 20 arbres, profondeur 10.
- **Entrées :** taille, hauteur d'épaule, longueur du bras et de l'avant-bras, hauteur et distance de prise.
- **Sorties :** angles de l'épaule, du coude, du poignet, du cou et du tronc, puis score par zone (grille RULA).
- **Données :** 50 000 simulations. Morphologies tirées des moyennes et écarts-types publiés de l'enquête ANSUR II
  (Gordon et al., 2014 ; 1 986 femmes, 4 082 hommes), dispersion des tailles élargie pour couvrir les tailles tunisiennes.
  Les prises hors de portée sont écartées.
- **Évaluation :** sur 400 personnes jamais vues à l'entraînement : 91 à 94 % de scores identiques au calcul exact,
  erreur moyenne de 0,5 à 3,7° selon la zone (voir `ia/rapport_modele.txt`).

## Limites
- Les postures sont **calculées**, pas mesurées : à valider sur le terrain (protocole de 12 semaines) et par un ergonome.
- Vue de profil, côté dominant ; rotation du tronc ajoutée par une règle (+1, comme RULA), pas d'écartement du bras ; score RULA partiel par zone.
- Le modèle évalue une **exposition**, il ne prédit pas de maladie.
- Démo : authentification simulée ; les employés ne sont pas enregistrés (session uniquement).

## Données et éthique
Profils fictifs. Aucune caméra, aucun capteur, rien n'est envoyé. Les antécédents restent chez le médecin ;
l'entreprise ne reçoit que les dimensions du poste. Déploiement réel : consentement et loi 2004-63.
