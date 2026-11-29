"""DQN (réseau cible + mémoire de rejeu + epsilon-greedy) et sa variante D3QN (Double + Dueling).

Mise à jour (équation 13 de l'article) : Q(s,a) <- r + gamma * max_a' Q_cible(s', a'), perte MSE.
Double DQN : a* = argmax_a' Q(s', a') choisi par le réseau en ligne, évalué par le réseau cible.
Dueling : Q(s,a) = V(s) + A(s,a) - moyenne_a A(s,a).
Résiduel : Q(s,a) = échelle * a_priori(s,a) + f(s,a), où a_priori = -(temps estimé jusqu'à l'arrivée en passant
par a) calculé par Dijkstra. La dernière couche de f est initialisée à zéro : l'agent commence exactement comme
Dijkstra et n'apprend que les corrections (anticiper ce que Dijkstra ne voit pas).
"""
import numpy as np
import torch
import torch.nn as nn

import config
from agents.commun import Politique, actions_masquees


class ReseauQ(nn.Module):
    def __init__(self, dim_etat, nb_actions, couches, dueling=False):
        super().__init__()
        blocs, d = [], dim_etat
        for c in couches:
            blocs += [nn.Linear(d, c), nn.ReLU()]
            d = c
        self.tronc = nn.Sequential(*blocs)
        self.dueling = dueling
        if dueling:
            self.valeur = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))
            self.avantage = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, nb_actions))
        else:
            self.tete = nn.Linear(d, nb_actions)

    def forward(self, x):
        h = self.tronc(x)
        if self.dueling:
            a = self.avantage(h)
            return self.valeur(h) + a - a.mean(dim=-1, keepdim=True)
        return self.tete(h)


class MemoireRejeu:
    def __init__(self, taille, dim_etat, nb_actions):
        self.taille, self.i, self.n = taille, 0, 0
        self.s = np.zeros((taille, dim_etat), np.float32)
        self.a = np.zeros(taille, np.int64)
        self.r = np.zeros(taille, np.float32)
        self.s2 = np.zeros((taille, dim_etat), np.float32)
        self.p = np.zeros((taille, nb_actions), np.float32)    # a priori de s
        self.p2 = np.zeros((taille, nb_actions), np.float32)   # a priori de s'
        self.m2 = np.zeros((taille, nb_actions), bool)
        self.fin = np.zeros(taille, np.float32)

    def ajouter(self, s, a, r, s2, m2, fin, p=0.0, p2=0.0):
        k = self.i
        self.s[k], self.a[k], self.r[k], self.s2[k], self.m2[k], self.fin[k] = s, a, r, s2, m2, fin
        self.p[k], self.p2[k] = p, p2
        self.i = (self.i + 1) % self.taille
        self.n = min(self.n + 1, self.taille)

    def echantillon(self, batch, rng):
        idx = rng.integers(0, self.n, batch)
        return (torch.from_numpy(self.s[idx]), torch.from_numpy(self.a[idx]), torch.from_numpy(self.r[idx]),
                torch.from_numpy(self.s2[idx]), torch.from_numpy(self.m2[idx]), torch.from_numpy(self.fin[idx]),
                torch.from_numpy(self.p[idx]), torch.from_numpy(self.p2[idx]))


class AgentDQN(Politique):
    def __init__(self, dim_etat, nb_actions=4, utilise_ann=True, double=False, dueling=False, residuel=False,
                 params=None, graine=config.GRAINE, nom=None):
        params = params or (config.DQN_RESIDUEL if residuel else config.DQN)
        torch.manual_seed(graine)
        self.rng = np.random.default_rng(graine)
        self.p = params
        self.utilise_ann = utilise_ann
        self.double, self.dueling, self.residuel = double, dueling, residuel
        self.dim_etat, self.nb_actions = dim_etat, nb_actions
        variante = "D3QN" if (double and dueling) else "DQN"
        if residuel:
            variante += " résiduel"
        self.nom = nom or f"{variante} {'avec' if utilise_ann else 'sans'} ANN"
        self.q = ReseauQ(dim_etat, nb_actions, params["couches"], dueling)
        if residuel:  # f = 0 au départ : la politique initiale est celle de Dijkstra
            derniere = self.q.avantage[-1] if dueling else self.q.tete
            nn.init.zeros_(derniere.weight)
            nn.init.zeros_(derniere.bias)
        self.q_cible = ReseauQ(dim_etat, nb_actions, params["couches"], dueling)
        self.q_cible.load_state_dict(self.q.state_dict())
        self.echelle = config.ENV["echelle_recompense"]
        self.opt = torch.optim.Adam(self.q.parameters(), lr=params["lr"])
        self.memoire = MemoireRejeu(params["memoire"], dim_etat, nb_actions)
        self.eps = params["eps_debut"]
        self.apprentissage = False
        self.pas = 0

    # ------------------------------------------------------------ décision
    @torch.no_grad()
    def valeurs_q(self, etat, prior=None):
        q = self.q(torch.from_numpy(etat).unsqueeze(0)).squeeze(0).numpy()
        if self.residuel:
            q = q + self.echelle * prior
        return q

    def choisir(self, env, etat):
        masque = env.masque()
        if self.apprentissage and self.rng.random() < self.eps:
            return int(self.rng.choice(np.flatnonzero(masque)))
        return int(np.argmax(actions_masquees(self.valeurs_q(etat, env.prior), masque)))

    def scores(self, env, etat):
        q = self.valeurs_q(etat, env.prior).astype(float)
        q[~env.masque()] = np.nan
        return q

    # ------------------------------------------------------------ apprentissage
    def _optimiser(self):
        s, a, r, s2, m2, fin, p, p2 = self.memoire.echantillon(self.p["batch"], self.rng)
        k = self.echelle if self.residuel else 0.0
        f = self.q(s)
        q_sa = (f + k * p).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_cible_s2 = (self.q_cible(s2) + k * p2).masked_fill(~m2, -1e9)
            if self.double:
                a_star = (self.q(s2) + k * p2).masked_fill(~m2, -1e9).argmax(1, keepdim=True)
                max_q2 = q_cible_s2.gather(1, a_star).squeeze(1)
            else:
                max_q2 = q_cible_s2.max(1).values
            cible = r + self.p["gamma"] * max_q2 * (1 - fin)
        perte = nn.functional.mse_loss(q_sa, cible)
        if self.residuel and self.p.get("penalite_correction", 0) > 0:
            # On ne s'écarte de Dijkstra que si c'est payant de façon répétée : pénalité sur la partie
            # de la correction qui dépend de l'action (la partie commune à toutes les actions est libre)
            ecart = f - f.mean(dim=1, keepdim=True)
            perte = perte + self.p["penalite_correction"] * (ecart ** 2).mean()
        self.opt.zero_grad()
        perte.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        return perte.item()

    def entrainer(self, env, episodes=None, callback=None):
        episodes = episodes or self.p["episodes"]
        env.utiliser_ann = self.utilise_ann
        assert env.dim_etat == self.dim_etat, "l'environnement doit fournir les prédictions ANN"
        echelle = config.ENV["echelle_recompense"]
        self.apprentissage = True
        recompenses, temps, arrivees = [], [], []
        for ep in range(episodes):
            s = env.reset()
            total, fini = 0.0, False
            while not fini:
                a = self.choisir(env, s)
                p = env.prior.copy()
                s2, r, fini, info = env.step(a)
                total += r
                # Un épisode coupé par la limite d'étapes n'est pas un état terminal du MDP
                terminal = float(info["arrive"])
                self.memoire.ajouter(s, a, r * echelle, s2, env.masque(), terminal, p, env.prior)
                s = s2
                self.pas += 1
                if self.memoire.n >= self.p["debut_apprentissage"]:
                    self._optimiser()
                if self.pas % self.p["maj_cible"] == 0:
                    self.q_cible.load_state_dict(self.q.state_dict())
            self.eps = max(self.p["eps_fin"], self.eps * self.p["eps_decroissance"])
            recompenses.append(total)
            temps.append(info["temps_total"])
            arrivees.append(info["arrive"])
            if callback and (ep + 1) % 250 == 0:
                callback(ep + 1, np.mean(recompenses[-250:]), np.mean(arrivees[-250:]), self.eps)
        self.apprentissage = False
        return recompenses

    def sauvegarder(self, chemin):
        torch.save({"etat": self.q.state_dict(), "dim_etat": self.dim_etat, "utilise_ann": self.utilise_ann,
                    "double": self.double, "dueling": self.dueling, "residuel": self.residuel,
                    "nom": self.nom}, chemin)

    @classmethod
    def charger(cls, chemin):
        d = torch.load(chemin, weights_only=False)
        ag = cls(d["dim_etat"], utilise_ann=d["utilise_ann"], double=d["double"], dueling=d["dueling"],
                 residuel=d.get("residuel", False), nom=d["nom"])
        ag.q.load_state_dict(d["etat"])
        ag.q.eval()
        return ag


def creer_dqn(env, utilise_ann, d3qn=False, residuel=False, graine=config.GRAINE):
    env.utiliser_ann = utilise_ann
    return AgentDQN(env.dim_etat_pour(utilise_ann), utilise_ann=utilise_ann, double=d3qn, dueling=d3qn,
                    residuel=residuel, graine=graine)
