"""Environnement de type Gym : un véhicule choisit son prochain tronçon à chaque carrefour."""
import numpy as np

import config
from simulateur.reseau import Reseau, NB_ACTIONS
from simulateur.demande import generer_journee


class TrafficEnv:
    """
    État (normalisé min-max dans [0, 1]) :
      - position courante, destination, écart, heure (sin/cos)
      - pour chacune des 4 routes sortantes (N, E, S, O) :
        valide, mène à la destination, carrefour déjà visité, temps actuel du tronçon,
        temps restant en vitesse libre depuis le carrefour suivant,
        temps restant estimé avec le trafic actuel,
        [+ avec ANN : temps prédit à t+5 du tronçon, temps restant estimé avec les prédictions],
        ralentissement du virage, points de risque de la manoeuvre
    Action : index de la route sortante (0=N, 1=E, 2=S, 3=O), les actions invalides sont masquées.
    Récompense : -(minutes passées, virage compris) - poids x risque, + bonus à l'arrivée, - pénalité si revisite.
    """

    def __init__(self, reseau=None, predicteur=None, utiliser_ann=True, jours=None,
                 graine=config.GRAINE, params=config.ENV):
        self.reseau = reseau or Reseau()
        self.predicteur = predicteur
        self.utiliser_ann = utiliser_ann and predicteur is not None
        self.jours = list(jours if jours is not None else params["jours_train"])
        self.p = params
        self.rng = np.random.default_rng(graine)
        self._cache = {}
        # Bornes min-max : le BPR est plafonné à 12 x t_libre, donc aucun temps de tronçon n'est écrêté
        self.t_norm = float(self.reseau.t_libre.max() * 12 + self.reseau.delai_max)
        self.c_norm = self.reseau.cout_libre_max * 4
        self.prior = np.zeros(NB_ACTIONS)
        self.nb_actions = NB_ACTIONS

    @staticmethod
    def dim_etat_pour(utiliser_ann):
        return 8 + NB_ACTIONS * (10 if utiliser_ann else 8)

    @property
    def dim_etat(self):
        return self.dim_etat_pour(self.utiliser_ann)

    # ------------------------------------------------------------ journées
    def journee(self, graine, incidents_manuels=()):
        cle = (graine, tuple((i.troncon, i.debut, i.duree, round(i.reduction, 3)) for i in incidents_manuels))
        if cle not in self._cache:
            j = generer_journee(self.reseau, graine, incidents_manuels)
            if self.predicteur is not None:
                j.predictions = self.predicteur.predire_journee(self.reseau, j)
            else:
                j.predictions = j.temps.copy()
            if len(self._cache) > 60:
                self._cache.pop(next(iter(self._cache)))
            self._cache[cle] = j
        return self._cache[cle]

    def temps_actuels(self):
        return self.j.temps[self._m()]

    def temps_predits(self):
        return self.j.predictions[self._m()]

    def _m(self, minute=None):
        m = self.minute if minute is None else minute
        return min(int(m), self.j.nb_minutes - 1)

    # ------------------------------------------------------------ scénarios
    def tirer_od(self, rng=None):
        """Origine et destination éloignées d'au moins distance_min_od carrefours (Manhattan)."""
        rng = rng or self.rng
        R, dmin = self.reseau, self.p.get("distance_min_od", 1)
        while True:
            o, d = (int(x) for x in rng.integers(R.nb_noeuds, size=2))
            (r1, c1), (r2, c2) = R.position(o), R.position(d)
            if o != d and abs(r1 - r2) + abs(c1 - c2) >= dmin:
                return o, d

    def tirer_heure(self, rng=None):
        """Départ dans une pointe avec la probabilité part_pointe, sinon uniforme sur la journée."""
        rng = rng or self.rng
        if rng.random() < self.p.get("part_pointe", 0.0):
            fen = self.p["fenetres_pointe"]
            return float(rng.uniform(*fen[int(rng.integers(len(fen)))]))
        return float(rng.uniform(*self.p["heures_depart"]))

    # ------------------------------------------------------------ interface Gym
    def reset(self, origine=None, destination=None, heure=None, jour=None, incidents_manuels=()):
        if origine is None or destination is None:
            o, d = self.tirer_od()
            origine = o if origine is None else origine
            destination = d if destination is None else destination
        self.origine, self.destination = int(origine), int(destination)
        if heure is None:
            heure = self.tirer_heure()
        jour = self.jours[int(self.rng.integers(len(self.jours)))] if jour is None else jour
        self.j = self.journee(jour, incidents_manuels)
        self.minute = float(heure * 60)
        self.minute_depart = self.minute
        self.noeud = self.origine
        self.visites = {self.origine}
        self.precedent = None   # carrefour d'où l'on vient (demi-tour interdit)
        self.entrant = None     # tronçon par lequel on est arrivé (pour le type de virage)
        self.risque_total, self.nb_gauche, self.nb_droite = 0.0, 0, 0
        self.etapes = 0
        self.termine = False
        self.chemin = [self.origine]
        return self.etat()

    def actions_valides(self):
        return [int(a) for a in np.flatnonzero(self.masque())]

    def masque(self):
        """Routes autorisées : elles existent (sens unique respecté) et ne ramènent pas en arrière."""
        interdit = self.precedent if self.reseau_demi_tour_interdit else None
        return np.array([e is not None and (interdit is None or self.reseau.v[e] != interdit)
                         for e in self.reseau.sortants[self.noeud]])

    @property
    def reseau_demi_tour_interdit(self):
        return config.RESEAU.get("demi_tour_interdit", False)

    def manoeuvre(self, action):
        """(type, ralentissement en minutes, points de risque) si l'on prend la route `action` maintenant."""
        e = self.reseau.sortants[self.noeud][action]
        typ, ralenti, risque = self.reseau.manoeuvre(self.entrant, e)
        if self.j.incident[self._m(), e]:
            risque += config.SECURITE["incident"]
        return typ, ralenti, risque

    def step(self, action):
        assert not self.termine, "épisode terminé : appeler reset()"
        e = self.reseau.sortants[self.noeud][action]
        if e is None or not self.masque()[action]:
            raise ValueError(f"action interdite {action} au carrefour {self.noeud}")
        typ, ralenti, risque = self.manoeuvre(action)
        t0 = self.minute
        trajectoire = self._parcourir(e, ralenti)
        duree = self.minute - t0
        v = int(self.reseau.v[e])
        recompense = -duree - config.SECURITE["poids_min"] * risque
        self.risque_total += risque
        self.nb_gauche += typ == "à gauche"
        self.nb_droite += typ == "à droite"
        self.entrant = e
        if v in self.visites:
            recompense -= self.p["penalite_revisite"]
        self.visites.add(v)
        self.precedent = self.noeud
        self.noeud = v
        self.chemin.append(v)
        self.etapes += 1
        arrive = v == self.destination
        if arrive:
            recompense += self.p["bonus_arrivee"]
        self.termine = arrive or self.etapes >= self.p["max_etapes"]
        info = {"troncon": e, "duree": duree, "minute": self.minute, "arrive": arrive,
                "temps_total": self.minute - self.minute_depart, "trajectoire": trajectoire,
                "manoeuvre": typ, "risque": risque, "ralenti": ralenti}
        return self.etat(), recompense, self.termine, info

    def _parcourir(self, e, ralenti=0.0):
        """Ralentit pour tourner, avance minute par minute sur le tronçon (la vitesse suit la congestion
        du moment), puis attend au feu ou au stop du carrefour d'arrivée."""
        progression, points = 0.0, [(self.minute, 0.0)]
        if ralenti > 0:   # virage : le véhicule reste au carrefour le temps de ralentir et tourner
            self.minute += ralenti
            points.append((self.minute, 0.0))
        while progression < 1 - 1e-9:
            tt = self.j.route[self._m(), e]
            reste_minute = 1 - (self.minute - np.floor(self.minute))
            dp = reste_minute / tt
            if progression + dp >= 1:
                self.minute += (1 - progression) * tt
                progression = 1.0
            else:
                progression += dp
                self.minute += reste_minute
            points.append((self.minute, progression))
        attente = self.reseau.attente(e, self.minute, self.j.delai)
        if attente > 0:   # le véhicule reste arrêté au bout du tronçon
            self.minute += attente
            points.append((self.minute, 1.0))
        return points

    # ------------------------------------------------------------ état
    def etat(self):
        R = self.reseau
        r, c = R.position(self.noeud)
        rd, cd = R.position(self.destination)
        L, C = R.lignes - 1, R.colonnes - 1
        h = 2 * np.pi * (self.minute % 1440) / 1440
        base = [c / C, r / L, cd / C, rd / L, (cd - c) / C / 2 + .5, (rd - r) / L / 2 + .5,
                (np.sin(h) + 1) / 2, (np.cos(h) + 1) / 2]
        t_act = self.temps_actuels()
        cout_act = R.cout_vers(t_act, self.destination)
        if self.utiliser_ann:
            t_pred = self.temps_predits()
            cout_pred = R.cout_vers(t_pred, self.destination)
        # A priori pour le DQN résiduel : -(temps du tronçon + temps restant) estimé par Dijkstra,
        # sur les prédictions ANN si l'agent y a accès, sinon sur le trafic actuel
        t_ref, c_ref = (t_pred, cout_pred) if self.utiliser_ann else (t_act, cout_act)
        self.prior = np.zeros(NB_ACTIONS)
        feats = []
        autorise = self.masque()
        ps, vmax = config.SECURITE, max(config.VIRAGES.values()) / 60
        for a, e in enumerate(R.sortants[self.noeud]):
            if not autorise[a]:
                feats += [0.0] * (10 if self.utiliser_ann else 8)
                continue
            v = R.v[e]
            _, ralenti, risque = self.manoeuvre(a)
            # A priori : temps (virage compris) + coût de sécurité de la manoeuvre immédiate
            self.prior[a] = -(t_ref[e] + c_ref[v] + ralenti + ps["poids_min"] * risque)
            f = [1.0, float(v == self.destination), float(v in self.visites),
                 min(t_act[e] / self.t_norm, 1), min(R.cout_libre[v, self.destination] / self.c_norm, 1),
                 min(cout_act[v] / self.c_norm, 1)]
            if self.utiliser_ann:
                f += [min(t_pred[e] / self.t_norm, 1), min(cout_pred[v] / self.c_norm, 1)]
            f += [ralenti / vmax, min(risque / config.RISQUE_MAX, 1)]
            feats += f
        return np.array(base + feats, dtype=np.float32)
