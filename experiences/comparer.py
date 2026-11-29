"""Étape 7 : comparaison finale sur des journées de test jamais vues.

Usage : python -m experiences.comparer
Sorties : resultats/comparaison_detail.csv, comparaison_resume.csv/.md, tests_statistiques.json, figures.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config
from simulateur.reseau import Reseau
from simulateur.env import TrafficEnv
from prediction.ann import PredicteurANN
from agents.commun import executer_episode
from agents.baselines import DijkstraDistance, DijkstraTraficActuel, DijkstraRecalcul, OracleDependantDuTemps
from agents.dqn import AgentDQN

PENALITE_NON_ARRIVEE = 30.0  # minutes ajoutées si le véhicule n'arrive pas

# Solutions retenues : les agents qui combinent ANN + RL. Les Dijkstra et l'oracle servent de références.
AGENTS_ANN_RL = ["dqn_ann", "d3qn_ann", "d3qnr_ann"]
ORDRE = ["Dijkstra distance", "Dijkstra trafic actuel", "DQN avec ANN", "D3QN avec ANN",
         "Dijkstra recalcul (trafic actuel)", "D3QN résiduel avec ANN", "Dijkstra recalcul (prédictions ANN)",
         "Oracle (futur connu)"]


def scenarios(env, n, graine=1234):
    """Mêmes règles de tirage que l'entraînement, mais sur les journées de test et une graine dédiée."""
    rng = np.random.default_rng(graine)
    out = []
    for _ in range(n):
        o, d = env.tirer_od(rng)
        out.append((o, d, env.tirer_heure(rng), int(rng.choice(config.ENV["jours_test"]))))
    return out


def evaluer(env, politique, specs, graine=None):
    lignes = []
    for k, (o, d, h, j) in enumerate(specs):
        r = executer_episode(env, politique, o, d, h, j)
        lignes.append({"scenario": k, "methode": politique.nom, "graine": graine, "origine": o, "destination": d,
                       "heure": h, "jour": j, "arrive": r["arrive"], "temps": r["temps"], "etapes": r["etapes"],
                       "risque": r["risque"], "gauches": r["gauches"], "droites": r["droites"],
                       "temps_penalise": r["temps"] + (0 if r["arrive"] else PENALITE_NON_ARRIVEE)})
    return lignes


def main():
    R = Reseau()
    ann = PredicteurANN.charger(config.DOSSIER_MODELES / "ann.pt")
    env = TrafficEnv(R, predicteur=ann, jours=config.ENV["jours_test"])
    specs = scenarios(env, config.EVALUATION["episodes_test"])
    M = config.DOSSIER_MODELES
    lignes = []
    for pol in [DijkstraDistance(), DijkstraTraficActuel(), DijkstraRecalcul("actuel"), DijkstraRecalcul("predit"),
                OracleDependantDuTemps()]:
        print("évaluation :", pol.nom)
        lignes += evaluer(env, pol, specs)
    for g in config.EVALUATION["graines"]:
        pols = [AgentDQN.charger(M / f"{n}_g{g}.pt") for n in AGENTS_ANN_RL if (M / f"{n}_g{g}.pt").exists()]
        for pol in pols:
            print(f"évaluation : {pol.nom} (graine {g})")
            lignes += evaluer(env, pol, specs, g)
    df = pd.DataFrame(lignes)
    df["pointe"] = df.heure.between(7, 9.5) | df.heure.between(16.5, 19)
    df.to_csv(config.DOSSIER_RESULTATS / "comparaison_detail.csv", index=False)

    # Résumé
    def resume(d):
        arr = d[d.arrive]
        return pd.Series({"temps_moyen": arr.temps.mean(), "ecart_type": arr.temps.std(),
                          "temps_pointe": arr[arr.pointe].temps.mean(),
                          "temps_penalise": d.temps_penalise.mean(),
                          "taux_arrivee": d.arrive.mean(), "etapes": d.etapes.mean(),
                          "risque_moyen": d.risque.mean(), "virages_gauche": d.gauches.mean(),
                          "virages_droite": d.droites.mean()})
    res = df.groupby("methode").apply(resume, include_groups=False).reindex([m for m in ORDRE if m in df.methode.unique()])
    res.to_csv(config.DOSSIER_RESULTATS / "comparaison_resume.csv")
    with open(config.DOSSIER_RESULTATS / "comparaison_resume.md", "w", encoding="utf-8") as f:
        f.write(res.round(3).to_markdown())
    print(res.round(3).to_string())

    # Tests appariés (moyenne des graines par scénario) : chaque agent ANN + RL face aux références
    piv = df.pivot_table(index="scenario", columns="methode", values="temps_penalise", aggfunc="mean")
    pivr = df.pivot_table(index="scenario", columns="methode", values="risque", aggfunc="mean")
    tests = {}
    for a, b in [("Dijkstra recalcul (trafic actuel)", "D3QN résiduel avec ANN"),
                 ("Dijkstra recalcul (trafic actuel)", "DQN avec ANN"),
                 ("Dijkstra recalcul (trafic actuel)", "D3QN avec ANN"),
                 ("Dijkstra trafic actuel", "D3QN résiduel avec ANN"),
                 ("Dijkstra recalcul (prédictions ANN)", "D3QN résiduel avec ANN"),
                 ("DQN avec ANN", "D3QN résiduel avec ANN"), ("D3QN avec ANN", "D3QN résiduel avec ANN"),
                 ("Dijkstra recalcul (trafic actuel)", "Dijkstra recalcul (prédictions ANN)")]:
        x, y = piv[a].values, piv[b].values
        diff = x - y
        w = stats.wilcoxon(x, y) if np.any(diff != 0) else None
        t = stats.ttest_rel(x, y)
        tests[f"{a} vs {b}"] = {"gain_moyen_min": float(diff.mean()), "gain_relatif": float(diff.mean() / x.mean()),
                                "p_wilcoxon": None if w is None else float(w.pvalue), "p_student_apparie": float(t.pvalue),
                                "part_scenarios_ameliores": float((diff > 1e-6).mean()),
                                "part_scenarios_degrades": float((diff < -1e-6).mean()),
                                "risque_a": float(pivr[a].mean()), "risque_b": float(pivr[b].mean()),
                                "p_wilcoxon_risque": float(stats.wilcoxon(pivr[a], pivr[b]).pvalue)
                                if np.any(pivr[a].values != pivr[b].values) else None}
    # Écart par graine (variabilité de l'entraînement)
    par_graine = df[df.graine.notna()].groupby(["methode", "graine"]).temps_penalise.mean().unstack().round(3)
    tests["par_graine"] = par_graine.to_dict()
    with open(config.DOSSIER_RESULTATS / "tests_statistiques.json", "w", encoding="utf-8") as f:
        json.dump(tests, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in tests.items() if k != "par_graine"}, indent=2, ensure_ascii=False))
    print(par_graine)
    figures(df, res)


def figures(df, res):
    # Barres : temps moyen ± écart-type
    fig, ax = plt.subplots(figsize=(11, 4.5))
    palette = {"DQN avec ANN": "#34a853", "D3QN avec ANN": "#0f9d58", "D3QN résiduel avec ANN": "#137333",
               "Oracle (futur connu)": "#202124"}
    couleurs = [palette.get(m, "#c5c8cc") for m in res.index]
    ax.bar(range(len(res)), res.temps_moyen, yerr=res.ecart_type, color=couleurs, capsize=3)
    ax.set_xticks(range(len(res)), [m.replace(" (", "\n(") for m in res.index], rotation=20, ha="right", fontsize=8)
    ax.set(ylabel="temps de trajet (min)", title="Temps de trajet moyen sur les journées de test (± écart-type)")
    for i, v in enumerate(res.temps_moyen):
        ax.text(i, v + 0.3, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(config.DOSSIER_RESULTATS / "comparaison_temps.png", dpi=120)

    # Courbes de récompense par épisode (moyenne glissante)
    fig, ax = plt.subplots(figsize=(8, 4))
    for nom, lab in [("dqn_ann", "DQN avec ANN"), ("d3qn_ann", "D3QN avec ANN"), ("d3qnr_ann", "D3QN résiduel avec ANN")]:
        cs = [json.load(open(config.DOSSIER_RESULTATS / f"courbes_{nom}_g{g}.json")) for g in config.EVALUATION["graines"]]
        c = np.mean([pd.Series(x).rolling(100).mean().values for x in cs], axis=0)
        ax.plot(c, label=lab)
    ax.set(title="Récompense par épisode (moy. glissante 100, moy. des graines)", xlabel="épisode", ylim=(-40, None))
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.DOSSIER_RESULTATS / "courbes_recompense.png", dpi=120)


if __name__ == "__main__":
    main()
