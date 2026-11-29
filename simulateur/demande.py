"""Demande de trafic variable dans le temps : pointes, bruit AR(1), incidents.

Une « journée » est entièrement déterminée par sa graine : on la calcule d'un bloc
(1440 minutes x nb_troncons), ce qui rend la simulation rapide et reproductible.
"""
from dataclasses import dataclass, field
import numpy as np

import config
from simulateur.reseau import temps_bpr

JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


@dataclass
class Incident:
    troncon: int
    debut: int          # minute
    duree: int          # minutes
    reduction: float    # part de capacité perdue (0-1)
    manuel: bool = False

    def to_dict(self):
        return {"troncon": self.troncon, "debut": self.debut, "duree": self.duree,
                "reduction": round(self.reduction, 2), "manuel": self.manuel}


@dataclass
class Journee:
    graine: int
    jour_semaine: int
    volume: np.ndarray       # (T, E) véh/h
    capacite: np.ndarray     # (T, E) véh/h
    temps: np.ndarray        # (T, E) minutes = temps de parcours + attente moyenne au carrefour d'arrivée
    incident: np.ndarray     # (T, E) bool
    incidents: list = field(default_factory=list)
    route: np.ndarray = None    # (T, E) temps de parcours seul (BPR)
    delai: np.ndarray = None    # (T, E) attente moyenne au feu / stop en bout de tronçon
    predictions: np.ndarray = None   # (T, E) temps prédit à t + horizon (rempli par l'ANN)

    @property
    def nb_minutes(self):
        return self.temps.shape[0]


def _gauss(h, centre, largeur):
    return np.exp(-0.5 * ((h - centre) / largeur) ** 2)


def profil_horaire(heures, sens, weekend, p=config.DEMANDE):
    """Taux volume/capacité attendu, selon l'heure et le sens du tronçon par rapport au centre."""
    amp = p["amplitude_pointe"] * (p["facteur_weekend"] if weekend else 1.0)
    b = p["biais_directionnel"]
    matin = _gauss(heures[:, None], *p["pointe_matin"]) * (1 + b * sens[None, :])
    soir = _gauss(heures[:, None], *p["pointe_soir"]) * (1 - b * sens[None, :])
    # Creux nocturne
    nuit = 0.35 + 0.65 * np.clip((heures[:, None] - 5) / 2, 0, 1) * np.clip((24 - heures[:, None]) / 2.5, 0, 1)
    return (p["taux_base"] + amp * (matin + soir)) * nuit


def generer_journee(reseau, graine, incidents_manuels=(), p=config.DEMANDE):
    rng = np.random.default_rng(10_000 + graine)
    T, E = p["minutes_par_jour"], reseau.nb_troncons
    jour = graine % 7
    weekend = jour >= 5
    heures = np.arange(T) / 60
    sens = np.array([t["sens_centre"] for t in reseau.troncons], dtype=float)
    attract = np.array([t["attractivite"] for t in reseau.troncons])

    taux = profil_horaire(heures, sens, weekend) * attract[None, :]
    # Niveau général du jour (certains jours sont plus chargés)
    taux *= rng.uniform(0.9, 1.1)

    # Bruit AR(1) corrélé dans le temps
    bruit = np.zeros((T, E))
    phi, sigma = p["bruit_ar"], p["bruit_sigma"]
    eps = rng.normal(0, sigma, size=(T, E))
    for t in range(1, T):
        bruit[t] = phi * bruit[t - 1] + eps[t]
    volume = np.clip(taux * (1 + bruit), 0.02, None) * reseau.capacite[None, :]

    # Incidents aléatoires + incidents ajoutés à la main (application carte)
    incidents = []
    fen = config.ENV["fenetres_pointe"]
    for _ in range(p["incidents_par_jour"]):
        if rng.random() < p["part_incidents_pointe"]:   # les incidents sont plus fréquents en pointe
            a, b = fen[int(rng.integers(len(fen)))]
            debut = int(rng.uniform(a - 0.5, b) * 60)
        else:
            debut = int(rng.integers(6 * 60, 21 * 60))
        incidents.append(Incident(
            troncon=int(rng.integers(E)),
            debut=debut,
            duree=int(rng.integers(*p["incident_duree_min"])),
            reduction=float(rng.uniform(*p["incident_reduction"])),
        ))
    incidents += list(incidents_manuels)

    facteur_cap = np.ones((T, E))
    flag = np.zeros((T, E), dtype=bool)
    montee = p["incident_montee_min"]
    for inc in incidents:
        t0, t1 = inc.debut, min(inc.debut + inc.duree, T)
        for t in range(t0, min(t1 + 5, T)):
            if t < t0 + montee:           # le bouchon se forme progressivement
                f = (t - t0 + 1) / montee
            elif t < t1:
                f = 1.0
            else:                          # résorption en 5 minutes
                f = max(0.0, 1 - (t - t1 + 1) / 5)
            facteur_cap[t, inc.troncon] = min(facteur_cap[t, inc.troncon], 1 - inc.reduction * f)
            flag[t, inc.troncon] = flag[t, inc.troncon] or t < t1

    facteur_cap = propager_amont(reseau, facteur_cap, p)
    capacite = reseau.capacite[None, :] * facteur_cap
    route = temps_bpr(reseau.t_libre[None, :], volume, capacite)
    delai = reseau.delais_moyens(volume, capacite)
    return Journee(graine, jour, volume, capacite, route + delai, flag, incidents, route=route, delai=delai)


def amont(reseau):
    """amont[e] = tronçons qui se déversent dans e (sans demi-tour)."""
    return [[f for f in range(reseau.nb_troncons) if reseau.v[f] == reseau.u[e] and reseau.u[f] != reseau.v[e]]
            for e in range(reseau.nb_troncons)]


def propager_amont(reseau, facteur_cap, p=config.DEMANDE):
    """La file d'attente d'un tronçon bloqué remonte vers les tronçons amont, avec un retard.

    perte_amont(t) = coef * perte_aval(t - délai), sur plusieurs niveaux. Le bouchon est donc visible
    en aval quelques minutes avant d'atteindre l'amont : c'est ce que l'ANN peut apprendre à anticiper.
    """
    coef, delai = p["propagation_amont"], p["propagation_delai_min"]
    if coef <= 0:
        return facteur_cap
    am = amont(reseau)
    perte = 1 - facteur_cap
    niveau = perte
    for _ in range(p["propagation_niveaux"]):
        decale = np.vstack([np.zeros((delai, perte.shape[1])), niveau[:-delai]]) * coef
        suivant = np.zeros_like(perte)
        for e, fs in enumerate(am):
            for f in fs:
                np.maximum(suivant[:, f], decale[:, e], out=suivant[:, f])
        perte = np.maximum(perte, suivant)
        niveau = suivant
    return 1 - perte
