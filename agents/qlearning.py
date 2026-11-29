"""Q-learning tabulaire : état discret = (carrefour, destination, tranche horaire)."""
import numpy as np

import config
from agents.commun import Politique, actions_masquees


class QLearning(Politique):
    nom = "Q-learning tabulaire"

    def __init__(self, nb_noeuds, nb_actions=4, params=config.QLEARNING, graine=config.GRAINE):
        self.p = params
        self.H = params["tranches_heure"]
        self.Q = np.zeros((nb_noeuds, nb_noeuds, self.H, nb_actions))
        self.eps = params["eps_debut"]
        self.rng = np.random.default_rng(graine)
        self.apprentissage = False

    def cle(self, env):
        return env.noeud, env.destination, int(env.minute % 1440 / 1440 * self.H)

    def choisir(self, env, etat):
        masque = env.masque()
        if self.apprentissage and self.rng.random() < self.eps:
            return int(self.rng.choice(np.flatnonzero(masque)))
        return int(np.argmax(actions_masquees(self.Q[self.cle(env)], masque)))

    def scores(self, env, etat):
        q = self.Q[self.cle(env)].copy()
        q[~env.masque()] = np.nan
        return q

    def entrainer(self, env, episodes=None, callback=None):
        episodes = episodes or self.p["episodes"]
        self.apprentissage = True
        env.utiliser_ann = False
        recompenses = []
        echelle = config.ENV["echelle_recompense"]
        for ep in range(episodes):
            env.reset()
            total, fini = 0.0, False
            while not fini:
                s = self.cle(env)
                a = self.choisir(env, None)
                _, r, fini, _ = env.step(a)
                total += r
                cible = r * echelle
                if not fini:
                    cible += self.p["gamma"] * np.max(actions_masquees(self.Q[self.cle(env)], env.masque()))
                self.Q[s + (a,)] += self.p["alpha"] * (cible - self.Q[s + (a,)])
            self.eps = max(self.p["eps_fin"], self.eps * self.p["eps_decroissance"])
            recompenses.append(total)
            if callback and (ep + 1) % 1000 == 0:
                callback(ep + 1, np.mean(recompenses[-1000:]))
        self.apprentissage = False
        return recompenses

    def sauvegarder(self, chemin):
        np.save(chemin, self.Q)

    def charger(self, chemin):
        self.Q = np.load(chemin)
        return self
