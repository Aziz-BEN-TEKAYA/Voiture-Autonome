"""Références de comparaison fondées sur Dijkstra."""
import numpy as np

import config
from agents.commun import Politique


class _DijkstraFixe(Politique):
    """Chemin calculé une fois au départ, puis suivi sans changement."""

    def poids(self, env):
        raise NotImplementedError

    def debut_episode(self, env):
        self.chemin = env.reseau.plus_court_chemin(self.poids(env), env.noeud, env.destination)
        self.k = 0

    def choisir(self, env, etat):
        e = self.chemin[self.k]
        self.k += 1
        return env.reseau.troncons[e]["direction"]

    def scores(self, env, etat):
        return self._scores_cout(env, self.poids(env))

    @staticmethod
    def _scores_cout(env, poids):
        """Score = -(coût du tronçon + coût restant), pour l'explication sur la carte."""
        cout = env.reseau.cout_vers(poids, env.destination)
        sc = np.full(4, np.nan)
        autorise = env.masque()
        for a, e in enumerate(env.reseau.sortants[env.noeud]):
            if autorise[a]:
                sc[a] = -(poids[e] + cout[env.reseau.v[e]])
        return sc


class DijkstraDistance(_DijkstraFixe):
    nom = "Dijkstra distance"

    def poids(self, env):
        return env.reseau.longueur


class DijkstraTraficActuel(_DijkstraFixe):
    nom = "Dijkstra trafic actuel"

    def debut_episode(self, env):
        self.p0 = env.temps_actuels().copy()  # photo du trafic au départ
        super().debut_episode(env)

    def poids(self, env):
        return self.p0


class DijkstraRecalcul(Politique):
    """Recalcule le plus court chemin à chaque carrefour (type GPS), sur le trafic actuel ou prédit."""

    NOMS = {"actuel": "trafic actuel", "predit": "prédictions ANN", "oracle": "oracle t+5"}

    def __init__(self, source="actuel"):
        self.source = source
        self.utilise_ann = source == "predit"
        self.nom = f"Dijkstra recalcul ({self.NOMS[source]})"

    def poids(self, env):
        if self.source == "predit":
            return env.temps_predits()
        if self.source == "oracle":  # vrais temps à t+5 : plafond de ce qu'une prédiction parfaite apporterait
            return env.j.temps[min(int(env.minute) + config.HORIZON_PRED, env.j.nb_minutes - 1)]
        return env.temps_actuels()

    def choisir(self, env, etat):
        sc = self.scores(env, etat)
        return int(np.nanargmax(sc))

    def scores(self, env, etat):
        """Comme un GPS : temps du tronçon + temps restant + ralentissement du virage immédiat."""
        sc = _DijkstraFixe._scores_cout(env, self.poids(env))
        for a in np.flatnonzero(env.masque()):
            sc[a] -= env.manoeuvre(a)[1]
        return sc


class OracleDependantDuTemps(Politique):
    """Plafond théorique : Dijkstra dépendant du temps sur le trafic futur réel.

    Chaque tronçon est coûté au temps qu'il aura quand le véhicule l'atteindra (connaissance parfaite
    du futur, impossible en pratique), virages compris. Sert uniquement à mesurer la marge de gain possible.
    Les états sont des tronçons (et non des carrefours) pour compter exactement les virages et le demi-tour.
    """
    nom = "Oracle (futur connu)"

    def choisir(self, env, etat):
        import heapq
        R, j = env.reseau, env.j
        autorise = env.masque()
        t0 = env.minute
        arrivee, premier, tas = {}, {}, []
        for a, e in enumerate(R.sortants[env.noeud]):
            if e is not None and autorise[a]:
                t = t0 + R.manoeuvre(env.entrant, e)[1]
                t2 = t + _temps_parcours(R, j, e, t)
                arrivee[e], premier[e] = t2, a
                heapq.heappush(tas, (t2, e))
        while tas:
            t, e = heapq.heappop(tas)
            if t > arrivee[e]:
                continue
            u = int(R.v[e])
            if u == env.destination:
                return premier[e]
            for f in R.sortants[u]:
                if f is None or (config.RESEAU.get("demi_tour_interdit") and R.v[f] == R.u[e]):
                    continue
                tf = t + R.manoeuvre(e, f)[1]
                t2 = tf + _temps_parcours(R, j, f, tf)
                if t2 < arrivee.get(f, np.inf):
                    arrivee[f], premier[f] = t2, premier[e]
                    heapq.heappush(tas, (t2, f))
        return int(np.flatnonzero(autorise)[0])


def _temps_parcours(R, j, e, t):
    """Même calcul que TrafficEnv._parcourir : parcours minute par minute + attente réelle au carrefour."""
    T = j.route
    prog, m = 0.0, t
    while prog < 1 - 1e-9:
        tt = T[min(int(m), T.shape[0] - 1), e]
        reste = 1 - (m - np.floor(m))
        dp = reste / tt
        if prog + dp >= 1:
            m += (1 - prog) * tt
            prog = 1.0
        else:
            prog += dp
            m += reste
    return m + R.attente(e, m, j.delai) - t
