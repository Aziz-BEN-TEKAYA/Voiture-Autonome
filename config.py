"""Configuration centralisée du projet : graines, réseau, demande, ANN, agents, évaluation."""
from pathlib import Path

RACINE = Path(__file__).resolve().parent
DOSSIER_DATA = RACINE / "data"
DOSSIER_MODELES = RACINE / "resultats" / "modeles"
DOSSIER_RESULTATS = RACINE / "resultats"

GRAINE = 42

# ---------------------------------------------------------------- Réseau
RESEAU = {
    "lignes": 7,
    "colonnes": 7,
    "espacement_m": 1000,          # distance de base entre deux carrefours
    "facteur_detour": (1.0, 1.35),  # longueur réelle = espacement * U(a, b)
    # Axes principaux (ligne et colonne du milieu) : plus rapides, plus capacitaires
    "axe_vitesse_kmh": 70, "axe_capacite": 1800,
    "rue_vitesse_kmh": 50, "rue_capacite": 900,
    # Position sur la carte (centre de la grille). Modifiable librement.
    "centre_lat": 36.835, "centre_lon": 10.14,   # Bardo - El Menzah : zone entièrement sur terre
    # Sens de circulation : seules les rues listées (indices de ligne / colonne) sont à sens unique,
    # en sens alternés de part et d'autre de l'axe principal. Les autres rues, les axes principaux
    # et le boulevard périphérique restent à double sens.
    "sens_unique": True,
    "rues_sens_unique": [2, 4],
    "demi_tour_interdit": True,
}

# ---------------------------------------------------------------- Carrefours
# Feux aux carrefours des axes principaux, stops ailleurs (la rue non prioritaire marque l'arrêt)
CARREFOURS = {
    "feu_cycle_s": 90,          # durée d'un cycle complet
    "feu_vert_axe": 0.55,       # part du vert donnée à l'axe principal
    "feu_perte_s": 3,           # temps de redémarrage après un arrêt au rouge
    "stop_base_s": 6,           # arrêt obligatoire + redémarrage
    "stop_coef_s": 30,          # attente d'un créneau : coef * (volume/capacité de la rue prioritaire)^2
    "stop_attente_max_s": 60,
}

# ---------------------------------------------------------------- Virages et sécurité
# Le véhicule ralentit pour tourner : temps perdu par rapport au tout droit
VIRAGES = {"droite_s": 4, "gauche_s": 7}
# Points de risque d'une manoeuvre, pénalisés dans la récompense (l'agent arbitre temps / sécurité)
SECURITE = {
    "poids_min": 0.5,          # 1 point de risque coûte l'équivalent de 0,5 min
    "droite": 1,               # tourner à droite
    "gauche_feu": 1,           # tourner à gauche à un feu (mouvement protégé par le cycle)
    "gauche_sans_feu": 3,      # tourner à gauche sans feu : on coupe le flux d'en face
    "sortie_stop": 1,          # repartir d'un stop en coupant la route prioritaire
    "incident": 2,             # s'engager sur un tronçon où un incident est en cours
}
RISQUE_MAX = 6                 # gauche sans feu + sortie de stop + incident (normalisation de l'état)

# ---------------------------------------------------------------- Demande
DEMANDE = {
    "pas_minutes": 1,
    "minutes_par_jour": 1440,
    "taux_base": 0.30,            # volume / capacité hors pointe
    "pointe_matin": (8.0, 1.2),   # (heure du pic, largeur en heures)
    "pointe_soir": (17.5, 1.5),
    "amplitude_pointe": 0.85,     # ajout max au taux en pointe
    "biais_directionnel": 0.45,   # pointe matin vers le centre, soir vers l'extérieur
    "bruit_ar": 0.97,             # coefficient AR(1) du bruit (corrélation temporelle)
    "bruit_sigma": 0.015,
    "facteur_weekend": 0.6,
    # Incidents : la capacité baisse progressivement (le bouchon se forme)
    "incidents_par_jour": 120,
    "incident_duree_min": (30, 90),
    "incident_reduction": (0.55, 0.8),  # part de capacité perdue
    "incident_montee_min": 8,
    "part_incidents_pointe": 0.6,
    # Propagation de la congestion vers l'amont (remontée de file)
    "propagation_amont": 0.8,     # part de la perte de capacité transmise à chaque tronçon amont
    "propagation_delai_min": 4,
    "propagation_niveaux": 2,
}

BPR_ALPHA, BPR_BETA = 0.15, 4

# ---------------------------------------------------------------- Données / ANN
HORIZON_PRED = 5  # minutes
DONNEES = {"jours_historique": 21, "graine_jours": 1000}
ANN = {
    "couches": [128, 64],
    "lr": 1e-3,
    "epochs": 25,
    "batch": 1024,
    "part_train": 0.7, "part_val": 0.15,  # découpage temporel par jours
}

# ---------------------------------------------------------------- Environnement RL
ENV = {
    "max_etapes": 40,
    "bonus_arrivee": 20.0,
    "penalite_revisite": 5.0,
    "echelle_recompense": 0.1,   # récompense multipliée par ce facteur pour l'apprentissage
    "heures_depart": (6.0, 21.0),
    # Scénarios « durcis » : trajets longs, départs surtout en pointe
    "distance_min_od": 5,                      # distance de Manhattan minimale (en carrefours)
    "part_pointe": 0.7,                        # part des départs tirés dans les pointes
    "fenetres_pointe": [(7.0, 9.5), (16.5, 19.0)],
    "jours_train": list(range(0, 40)),        # graines des journées d'entraînement
    "jours_test": list(range(500, 520)),      # journées jamais vues
}

# ---------------------------------------------------------------- Agents
QLEARNING = {"episodes": 20000, "alpha": 0.1, "gamma": 0.95,
             "eps_debut": 1.0, "eps_fin": 0.05, "eps_decroissance": 0.9997, "tranches_heure": 24}

DQN = {
    "episodes": 4000,
    "gamma": 0.95,
    "lr": 5e-4,
    "batch": 64,
    "memoire": 50000,
    "debut_apprentissage": 1000,
    "maj_cible": 500,          # pas entre deux copies du réseau cible
    "eps_debut": 1.0, "eps_fin": 0.05, "eps_decroissance": 0.999,  # par épisode
    "couches": [128, 128],
}

# DQN résiduel : Q(s,a) = échelle * a_priori_Dijkstra(s,a) + correction apprise f(s,a).
# Il part de la politique de Dijkstra (f = 0 au départ) et apprend à la corriger : peu d'exploration nécessaire.
# gamma = 1 : épisodes finis, l'objectif est le temps total non actualisé (cohérent avec l'a priori).
DQN_RESIDUEL = dict(DQN, gamma=1.0, lr=1e-4, eps_debut=0.2, eps_fin=0.02, eps_decroissance=0.999, episodes=3000,
                    penalite_correction=0.5)

EVALUATION = {"graines": [0, 1, 2], "episodes_test": 400}
