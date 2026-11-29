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
        return _DijkstraFixe._scores_cout(env, self.poids(env))


class OracleDependantDuTemps(Politique):
    """Plafond théorique : Dijkstra dépendant du temps sur le trafic futur réel.

    Chaque tronçon est coûté au temps qu'il aura quand le véhicule l'atteindra (connaissance parfaite
    du futur, impossible en pratique). Sert uniquement à mesurer la marge de gain possible.
    """
    nom = "Oracle (futur connu)"

    def choisir(self, env, etat):
        import heapq
        R, j = env.reseau, env.j
        autorise = env.masque()
        t0 = env.minute
        arrivee = {env.noeud: t0}
        premier = {env.noeud: None}
        tas = [(t0, env.noeud)]
        while tas:
            t, u = heapq.heappop(tas)
            if t > arrivee.get(u, np.inf) or u == env.destination:
                if u == env.destination:
                    break
                continue
            for a, e in enumerate(R.sortants[u]):
                if e is None or (u == env.noeud and not autorise[a]):
                    continue
                t2 = t + _temps_parcours(R, j, e, t)
                v = int(R.v[e])
                if t2 < arrivee.get(v, np.inf):
                    arrivee[v] = t2
                    premier[v] = a if u == env.noeud else premier[u]
                    heapq.heappush(tas, (t2, v))
        return premier[env.destination]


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
