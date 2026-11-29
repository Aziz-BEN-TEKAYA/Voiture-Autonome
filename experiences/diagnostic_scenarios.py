"""Diagnostic rapide (sans RL) : les scénarios laissent-ils de la place à l'anticipation ?

On compare des Dijkstra qui recalculent à chaque carrefour sur :
  - le trafic actuel ;
  - les prédictions de l'ANN ;
  - les vrais temps à t+5 (oracle : plafond d'une prédiction parfaite).
Si l'oracle ne gagne rien sur le trafic actuel, aucun agent ne pourra tirer parti de l'ANN.
Usage : python -m experiences.diagnostic_scenarios [nb_scenarios]
"""
import sys
import numpy as np
import pandas as pd

import config
from simulateur.reseau import Reseau
from simulateur.env import TrafficEnv
from prediction.ann import PredicteurANN
from agents.commun import executer_episode
from agents.baselines import DijkstraDistance, DijkstraTraficActuel, DijkstraRecalcul, OracleDependantDuTemps
from experiences.comparer import scenarios


def main(n=300):
    R = Reseau()
    env = TrafficEnv(R, predicteur=PredicteurANN.charger(config.DOSSIER_MODELES / "ann.pt"), jours=config.ENV["jours_test"])
    specs = scenarios(env, n)
    pols = [DijkstraDistance(), DijkstraTraficActuel(), DijkstraRecalcul("actuel"),
            DijkstraRecalcul("predit"), DijkstraRecalcul("oracle"), OracleDependantDuTemps()]
    res = {p.nom: np.array([executer_episode(env, p, *s)["temps"] for s in specs]) for p in pols}
    ref = res["Dijkstra recalcul (trafic actuel)"]
    df = pd.DataFrame({k: {"temps moyen": v.mean(), "gain vs recalcul actuel (%)": 100 * (ref - v).mean() / ref.mean(),
                           "trajets différents (%)": 100 * (np.abs(v - ref) > 1e-6).mean()} for k, v in res.items()}).T
    print(f"{n} scénarios, durée moyenne {ref.mean():.1f} min")
    print(df.round(2).to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
