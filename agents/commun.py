"""Interface commune des politiques et exécution d'un épisode (utilisée par l'évaluation et l'application)."""
import numpy as np

from simulateur.reseau import DIRECTIONS


class Politique:
    nom = "politique"
    utilise_ann = False

    def debut_episode(self, env):
        pass

    def choisir(self, env, etat):
        raise NotImplementedError

    def scores(self, env, etat):
        """Score de chaque action (Q-valeurs ou -coût) pour expliquer la décision. None si invalide."""
        return None


def executer_episode(env, politique, origine, destination, heure, jour, incidents_manuels=(), detail=False):
    env.utiliser_ann = politique.utilise_ann and env.predicteur is not None
    etat = env.reset(origine, destination, heure, jour, incidents_manuels)
    politique.debut_episode(env)
    total_r, decisions, trajectoire, troncons = 0.0, [], [], []
    fini = False
    info = {"arrive": False, "temps_total": 0.0}
    while not fini:
        if detail:
            sc = politique.scores(env, etat)
            t_act, t_pred = env.temps_actuels(), env.temps_predits()
            options = []
            autorise = env.masque()
            for a, e in enumerate(env.reseau.sortants[env.noeud]):
                if not autorise[a]:
                    continue
                typ, ralenti, risque = env.manoeuvre(a)
                options.append({
                    "action": a, "direction": DIRECTIONS[a], "troncon": int(e),
                    "manoeuvre": typ, "ralenti_s": round(ralenti * 60), "risque": int(risque),
                    "vers": int(env.reseau.v[e]),
                    "temps_actuel": round(float(t_act[e]), 2), "temps_predit": round(float(t_pred[e]), 2),
                    "score": None if sc is None else round(float(sc[a]), 3),
                })
        a = politique.choisir(env, etat)
        noeud, minute = env.noeud, env.minute
        etat, r, fini, info = env.step(a)
        total_r += r
        troncons.append(info["troncon"])
        trajectoire += [(round(m, 3), info["troncon"], round(p, 4)) for m, p in info["trajectoire"]]
        if detail:
            decisions.append({"carrefour": int(noeud), "minute": round(minute, 2), "choix": int(a),
                              "direction": DIRECTIONS[a], "troncon": int(info["troncon"]),
                              "duree": round(info["duree"], 2), "options": options,
                              "manoeuvre": info["manoeuvre"], "risque": int(info["risque"])})
    res = {"methode": politique.nom, "arrive": bool(info["arrive"]), "temps": float(info["temps_total"]),
           "etapes": env.etapes, "recompense": total_r, "chemin": [int(n) for n in env.chemin],
           "risque": float(env.risque_total), "gauches": env.nb_gauche, "droites": env.nb_droite,
           "troncons": [int(e) for e in troncons]}
    if detail:
        res["decisions"] = decisions
        res["trajectoire"] = trajectoire
    return res


def actions_masquees(q, masque):
    q = np.array(q, dtype=float)
    q[~masque] = -np.inf
    return q
