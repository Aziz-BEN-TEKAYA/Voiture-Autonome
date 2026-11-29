"""Entraînement des agents qui combinent ANN + RL, pour plusieurs graines.

Usage : python -m experiences.entrainer [--graines 0 1 2] [--episodes 3000] [--agents dqn_ann d3qn_ann d3qnr_ann]
(les agents sans ANN, qlearning dqn d3qnr, restent disponibles avec --agents)
Modèles -> resultats/modeles/, courbes de récompense -> resultats/courbes_<agent>_g<graine>.json
"""
import argparse
import json
import time

import config
from simulateur.reseau import Reseau
from simulateur.env import TrafficEnv
from prediction.ann import PredicteurANN
from agents.qlearning import QLearning
from agents.dqn import creer_dqn

AGENTS = {
    "qlearning": None,
    "dqn": dict(utilise_ann=False, d3qn=False),
    "dqn_ann": dict(utilise_ann=True, d3qn=False),
    "d3qn_ann": dict(utilise_ann=True, d3qn=True),
    "d3qnr": dict(utilise_ann=False, d3qn=True, residuel=True),
    "d3qnr_ann": dict(utilise_ann=True, d3qn=True, residuel=True),
}


AGENTS_ANN_RL = ["dqn_ann", "d3qn_ann", "d3qnr_ann"]   # solutions retenues : ANN + RL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graines", type=int, nargs="+", default=config.EVALUATION["graines"])
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--agents", nargs="+", default=AGENTS_ANN_RL)
    args = ap.parse_args()

    reseau = Reseau()
    ann = PredicteurANN.charger(config.DOSSIER_MODELES / "ann.pt")
    config.DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
    for g in args.graines:
        for nom in args.agents:
            env = TrafficEnv(reseau, predicteur=ann, graine=g)
            t0 = time.time()
            print(f"\n=== {nom} | graine {g} ===")
            if nom == "qlearning":
                ag = QLearning(reseau.nb_noeuds, graine=g)
                courbe = ag.entrainer(env, episodes=args.episodes and args.episodes * 6,
                                      callback=lambda ep, r: print(f"  ep {ep:6d}  récompense moy {r:7.2f}"))
                ag.sauvegarder(config.DOSSIER_MODELES / f"qlearning_g{g}.npy")
            else:
                ag = creer_dqn(env, graine=g, **AGENTS[nom])
                courbe = ag.entrainer(env, episodes=args.episodes, callback=lambda ep, r, arr, eps: print(
                    f"  ep {ep:5d}  récompense moy {r:7.2f}  arrivée {arr:5.1%}  eps {eps:.3f}"))
                ag.sauvegarder(config.DOSSIER_MODELES / f"{nom}_g{g}.pt")
            with open(config.DOSSIER_RESULTATS / f"courbes_{nom}_g{g}.json", "w") as f:
                json.dump(courbe, f)
            print(f"  terminé en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
