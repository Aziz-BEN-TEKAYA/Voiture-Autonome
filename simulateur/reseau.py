"""Réseau routier : graphe orienté en grille, attributs des tronçons, fonction BPR."""
import math
import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import config

# Ordre des actions : index de la route sortante selon sa direction
DIRECTIONS = ["Nord", "Est", "Sud", "Ouest"]
NB_ACTIONS = 4


def temps_bpr(t_libre, volume, capacite):
    """t = t_libre * (1 + 0.15 * (volume / capacite) ** 4), plafonné à 12 x t_libre."""
    ratio = np.asarray(volume) / np.maximum(np.asarray(capacite), 1e-6)
    return t_libre * np.minimum(1 + config.BPR_ALPHA * ratio ** config.BPR_BETA, 12.0)


class Reseau:
    """Grille lignes x colonnes. Axes principaux et périphérique à double sens, rues intérieures à sens
    unique ; feux sur les axes principaux, stops ailleurs."""

    def __init__(self, graine=config.GRAINE, params=config.RESEAU):
        rng = np.random.default_rng(graine)
        self.lignes, self.colonnes = params["lignes"], params["colonnes"]
        self.nb_noeuds = self.lignes * self.colonnes
        L, C = self.lignes, self.colonnes
        centre = ((L - 1) / 2, (C - 1) / 2)

        # Coordonnées géographiques des carrefours (pour la carte)
        dlat = params["espacement_m"] / 111_320
        dlon = params["espacement_m"] / (111_320 * math.cos(math.radians(params["centre_lat"])))
        self.coords = {}
        for r in range(L):
            for c in range(C):
                lat = params["centre_lat"] + (centre[0] - r) * dlat + rng.normal(0, dlat * 0.06)
                lon = params["centre_lon"] + (c - centre[1]) * dlon + rng.normal(0, dlon * 0.06)
                self.coords[self.id(r, c)] = (lat, lon)

        self.troncons = []        # liste de dict
        self.sortants = {n: [None] * NB_ACTIONS for n in range(self.nb_noeuds)}
        self.G = nx.DiGraph()
        self.G.add_nodes_from(range(self.nb_noeuds))
        deplacements = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}  # N, E, S, O (ligne 0 = nord)
        self.sens_impose_ligne = self._sens_uniques(L, 1, 3, params)   # ligne -> direction autorisée (Est/Ouest)
        self.sens_impose_col = self._sens_uniques(C, 2, 0, params)     # colonne -> direction autorisée (Sud/Nord)
        for r in range(L):
            for c in range(C):
                u = self.id(r, c)
                for d, (dr, dc) in deplacements.items():
                    r2, c2 = r + dr, c + dc
                    if not (0 <= r2 < L and 0 <= c2 < C):
                        continue
                    # Rue à sens unique : on ne crée que le tronçon dans le sens autorisé
                    impose = self.sens_impose_ligne.get(r) if dr == 0 else self.sens_impose_col.get(c)
                    if impose is not None and d != impose:
                        continue
                    v = self.id(r2, c2)
                    # Axe principal : ligne ou colonne du milieu
                    axe = (dr == 0 and r == L // 2) or (dc == 0 and c == C // 2)
                    vitesse = params["axe_vitesse_kmh"] if axe else params["rue_vitesse_kmh"]
                    capacite = params["axe_capacite"] if axe else params["rue_capacite"]
                    longueur = params["espacement_m"] * rng.uniform(*params["facteur_detour"])
                    # Sens du tronçon par rapport au centre : +1 entrant, -1 sortant, 0 neutre
                    d_u = abs(r - centre[0]) + abs(c - centre[1])
                    d_v = abs(r2 - centre[0]) + abs(c2 - centre[1])
                    sens = 1 if d_v < d_u else (-1 if d_v > d_u else 0)
                    e = len(self.troncons)
                    self.troncons.append({
                        "id": e, "u": u, "v": v, "direction": d,
                        "longueur": longueur, "vitesse_libre": vitesse, "capacite": capacite,
                        "t_libre": longueur / (vitesse / 3.6) / 60,  # minutes
                        "axe": axe, "sens_centre": sens, "sens_unique": impose is not None,
                        "attractivite": rng.uniform(0.8, 1.2) * (1.15 if axe else 1.0),
                    })
                    self.sortants[u][d] = e
                    self.G.add_edge(u, v, id=e, longueur=longueur)

        self.nb_troncons = len(self.troncons)
        self.t_libre = np.array([t["t_libre"] for t in self.troncons])
        self.capacite = np.array([t["capacite"] for t in self.troncons], dtype=float)
        self.longueur = np.array([t["longueur"] for t in self.troncons])
        self.u = np.array([t["u"] for t in self.troncons])
        self.v = np.array([t["v"] for t in self.troncons])
        self.horizontal = np.array([t["direction"] in (1, 3) for t in self.troncons])
        assert nx.is_strongly_connected(self.G), "le plan de circulation doit permettre d'aller partout"
        self._regler_carrefours(rng)
        # Temps libre minimal (avec l'attente moyenne aux carrefours) vers chaque destination
        self.cout_libre = self.couts_vers_toutes_destinations(self.t_libre + self.delai_fixe)
        self.cout_libre_max = float(self.cout_libre[np.isfinite(self.cout_libre)].max())
        # aval[e] = tronçons dans lesquels e se déverse (sans demi-tour)
        self.aval = [[f for f in range(self.nb_troncons) if self.u[f] == self.v[e] and self.v[f] != self.u[e]]
                     for e in range(self.nb_troncons)]

    # ------------------------------------------------------------ plan de circulation
    @staticmethod
    def _sens_uniques(n, sens_a, sens_b, params):
        """Rues listées dans params["rues_sens_unique"] (hors périphérique et axe principal) : sens unique,
        en alternant (sens_a, sens_b, sens_a...)."""
        if not params.get("sens_unique", False):
            return {}
        defaut = [i for i in range(1, n - 1) if i != n // 2]
        rues = [i for i in params.get("rues_sens_unique", defaut) if 0 < i < n - 1 and i != n // 2]
        return {i: (sens_a if k % 2 == 0 else sens_b) for k, i in enumerate(rues)}

    def _regler_carrefours(self, rng, p=config.CARREFOURS):
        """Type de régulation de chaque carrefour et paramètres vus par chaque tronçon qui y arrive.

        - feu : carrefours situés sur un axe principal. Cycle fixe, l'axe principal a plus de vert,
          décalage aléatoire entre carrefours (pas d'onde verte).
        - stop : les autres carrefours. Une des deux rues est prioritaire (le périphérique, sinon en damier) ;
          l'autre marque l'arrêt et attend un créneau, d'autant plus long que la rue prioritaire est chargée.
        - aucun : les 4 coins (simple virage).
        """
        L, C = self.lignes, self.colonnes
        cycle = p["feu_cycle_s"]
        self.controle = []                       # par carrefour
        for n in range(self.nb_noeuds):
            r, c = self.position(n)
            sur_axe_l, sur_axe_c = r == L // 2, c == C // 2
            bord_l, bord_c = r in (0, L - 1), c in (0, C - 1)
            if sur_axe_l or sur_axe_c:
                vert_h = 0.5 if (sur_axe_l and sur_axe_c) else (p["feu_vert_axe"] if sur_axe_l else 1 - p["feu_vert_axe"])
                self.controle.append({"type": "feu", "cycle": cycle, "vert_h": vert_h,
                                      "decalage": float(rng.uniform(0, cycle))})
            elif bord_l and bord_c:
                self.controle.append({"type": "aucun"})
            else:
                prio_h = True if bord_l else False if bord_c else (r + c) % 2 == 0
                self.controle.append({"type": "stop", "prioritaire": "h" if prio_h else "v"})

        E = self.nb_troncons
        self.type_arrivee = np.zeros(E, int)     # 0 aucun, 1 feu, 2 stop, 3 prioritaire
        self.feu_vert = np.zeros(E)              # durée du vert pour ce tronçon (s)
        self.feu_debut = np.zeros(E)             # début du vert dans le cycle (s)
        self.prio_entrants = [[] for _ in range(E)]
        delai_s = np.zeros(E)
        for e in range(E):
            ct = self.controle[self.v[e]]
            h = bool(self.horizontal[e])
            if ct["type"] == "feu":
                vert = ct["vert_h"] * cycle if h else (1 - ct["vert_h"]) * cycle
                self.type_arrivee[e] = 1
                self.feu_vert[e] = vert
                self.feu_debut[e] = (ct["decalage"] + (0 if h else ct["vert_h"] * cycle)) % cycle
                rouge = cycle - vert
                delai_s[e] = rouge ** 2 / (2 * cycle) + p["feu_perte_s"] * rouge / cycle   # attente moyenne
            elif ct["type"] == "stop":
                if (ct["prioritaire"] == "h") == h:
                    self.type_arrivee[e] = 3
                else:
                    self.type_arrivee[e] = 2
                    self.prio_entrants[e] = [f for f in range(E) if self.v[f] == self.v[e] and self.horizontal[f] != h]
                    delai_s[e] = p["stop_base_s"]
        self.delai_fixe = delai_s / 60           # minutes (hors attente d'un créneau au stop)
        self.delai_max = (cycle + p["feu_perte_s"] + p["stop_attente_max_s"]) / 60

    def delais_moyens(self, volume, capacite, p=config.CARREFOURS):
        """Attente moyenne (minutes) en arrivant au bout de chaque tronçon, pour chaque minute : (T, E)."""
        d = np.broadcast_to(self.delai_fixe, volume.shape).copy()
        x = volume / np.maximum(capacite, 1e-6)
        for e in np.flatnonzero(self.type_arrivee == 2):
            xp = np.minimum(x[:, self.prio_entrants[e]].max(axis=1), 1.5) if self.prio_entrants[e] else 0
            d[:, e] = np.minimum(p["stop_base_s"] + p["stop_coef_s"] * xp ** 2, p["stop_attente_max_s"]) / 60
        return d

    def attente(self, e, minute, delai, p=config.CARREFOURS):
        """Attente réelle (minutes) d'un véhicule arrivant au bout du tronçon e à l'instant minute.

        Au feu : il attend le vert selon la phase exacte du cycle (inconnue des agents, qui ne voient
        que l'attente moyenne). Au stop : arrêt + attente d'un créneau (delai = tableau (T, E) moyen).
        """
        t = self.type_arrivee[e]
        if t == 1:
            cycle = p["feu_cycle_s"]
            pos = (minute * 60 - self.feu_debut[e]) % cycle
            return 0.0 if pos < self.feu_vert[e] else (cycle - pos + p["feu_perte_s"]) / 60
        if t == 2:
            return float(delai[min(int(minute), delai.shape[0] - 1), e])
        return 0.0

    def manoeuvre(self, e_in, e_out, pv=config.VIRAGES, ps=config.SECURITE):
        """Manoeuvre pour passer du tronçon e_in au tronçon e_out : (type, ralentissement en minutes,
        points de risque hors incident). e_in = None au départ (pas de virage)."""
        if e_in is None:
            return "départ", 0.0, 0
        d = (self.troncons[e_out]["direction"] - self.troncons[e_in]["direction"]) % 4
        ctrl = self.controle[self.v[e_in]]["type"]
        if d == 0:
            typ, s, r = "tout droit", 0, 0
        elif d == 1:
            typ, s, r = "à droite", pv["droite_s"], ps["droite"]
        else:
            typ, s = "à gauche", pv["gauche_s"]
            r = ps["gauche_feu"] if ctrl == "feu" else ps["gauche_sans_feu"]
        if ctrl == "aucun":          # coin de la grille : simple virage, pas de trafic à couper
            r = 0
        if self.type_arrivee[e_in] == 2:
            r += ps["sortie_stop"]
        return typ, s / 60, r

    def ratio_aval_max(self, temps):
        """Pour chaque minute et tronçon : congestion maximale (temps / temps libre) des tronçons aval."""
        ratio = temps / self.t_libre[None, :]
        out = np.ones_like(ratio)
        for e, fs in enumerate(self.aval):
            if fs:
                out[:, e] = ratio[:, fs].max(axis=1)
        return out

    def id(self, r, c):
        return r * self.colonnes + c

    def position(self, n):
        return divmod(n, self.colonnes)

    def matrice(self, poids):
        return csr_matrix((poids, (self.u, self.v)), shape=(self.nb_noeuds, self.nb_noeuds))

    def couts_vers_toutes_destinations(self, poids):
        """cout[i, j] = coût minimal de i vers j avec les poids donnés."""
        return dijkstra(self.matrice(poids), directed=True)

    def cout_vers(self, poids, destination):
        """Coût minimal de chaque carrefour vers la destination (Dijkstra sur le graphe inversé)."""
        return dijkstra(self.matrice(poids).T, directed=True, indices=destination)

    def plus_court_chemin(self, poids, origine, destination):
        """Liste des tronçons du plus court chemin."""
        _, pred = dijkstra(self.matrice(poids), directed=True, indices=origine, return_predecessors=True)
        chemin, n = [], destination
        while n != origine:
            p = pred[n]
            if p < 0:
                return None
            chemin.append(self.troncon_entre(p, n))
            n = p
        return chemin[::-1]

    def troncon_entre(self, u, v):
        return self.G.edges[u, v]["id"]
