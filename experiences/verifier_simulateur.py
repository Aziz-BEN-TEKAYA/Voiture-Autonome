"""Étape 2 : vérifications du simulateur.

- le temps BPR augmente avec le volume ;
- les pointes du matin et du soir sont visibles ;
- Dijkstra donne des chemins cohérents (distance <= tout autre chemin, et trajet simulé cohérent).
Usage : python -m experiences.verifier_simulateur
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from simulateur.reseau import Reseau, temps_bpr
from simulateur.demande import generer_journee
from simulateur.env import TrafficEnv


def main():
    R = Reseau()
    print(f"Réseau : {R.nb_noeuds} carrefours, {R.nb_troncons} tronçons")

    # 1. BPR croissante
    vols = np.linspace(0, 2000, 50)
    t = temps_bpr(1.0, vols, 900)
    assert np.all(np.diff(t) >= 0), "BPR non croissante"
    print("OK  BPR croissante avec le volume")

    # 2. Pointes visibles
    j = generer_journee(R, graine=0)  # lundi
    ratio = (j.temps / R.t_libre[None, :]).mean(axis=1)
    h = np.arange(len(ratio)) / 60
    pic_matin = ratio[(h > 7) & (h < 9.5)].max()
    creux = ratio[(h > 11) & (h < 14)].mean()
    pic_soir = ratio[(h > 16.5) & (h < 19)].max()
    assert pic_matin > 1.1 * creux and pic_soir > 1.1 * creux, "pointes peu visibles"
    print(f"OK  pointes : matin x{pic_matin:.2f}, creux x{creux:.2f}, soir x{pic_soir:.2f} (temps / temps libre)")

    # 3. Dijkstra cohérent
    o, d = 0, R.nb_noeuds - 1
    chemin = R.plus_court_chemin(R.longueur, o, d)
    dist = R.longueur[chemin].sum()
    assert abs(dist - R.couts_vers_toutes_destinations(R.longueur)[o, d]) < 1e-6
    env = TrafficEnv(R, jours=[0])
    env.reset(o, d, heure=8.0, jour=0)
    for e in chemin:
        a = R.troncons[e]["direction"]
        _, _, fini, info = env.step(a)
    assert info["arrive"]
    print(f"OK  Dijkstra distance {o}->{d} : {len(chemin)} tronçons, {dist:.0f} m, "
          f"{info['temps_total']:.1f} min simulées à 8h")

    # Figure
    config.DOSSIER_RESULTATS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for g, lab in [(0, "lundi"), (5, "samedi")]:
        jj = generer_journee(R, g)
        ax[0].plot(h, (jj.temps / R.t_libre).mean(axis=1), label=lab)
    sens = np.array([t["sens_centre"] for t in R.troncons])
    ax[0].set(xlabel="heure", ylabel="temps / temps libre (moyenne)", title="Congestion moyenne")
    ax[0].legend()
    ax[1].plot(h, (j.temps / R.t_libre)[:, sens == 1].mean(axis=1), label="vers le centre")
    ax[1].plot(h, (j.temps / R.t_libre)[:, sens == -1].mean(axis=1), label="vers l'extérieur")
    ax[1].set(xlabel="heure", title="Effet directionnel des pointes (lundi)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(config.DOSSIER_RESULTATS / "verification_simulateur.png", dpi=120)
    print("Figure : resultats/verification_simulateur.png")


if __name__ == "__main__":
    main()
