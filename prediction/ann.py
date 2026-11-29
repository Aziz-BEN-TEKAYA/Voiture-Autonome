"""ANN de prédiction du temps de parcours à t + 5 min (MLP PyTorch).

Le réseau prédit la variation du rapport temps/temps_libre entre t et t+5,
à partir de l'heure, du jour, du volume, des temps récents du tronçon et de la congestion
des tronçons aval (un bouchon en aval remonte vers l'amont quelques minutes plus tard).
Usage : python -m prediction.ann   (entraînement + évaluation + figures)
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config
from simulateur.reseau import Reseau

NOMS_VARIABLES = ["sin_heure", "cos_heure", "weekend", "taux_volume", "ratio_t",
                  "delta_1", "delta_5", "axe", "sens_centre", "aval_max", "aval_delta_4"]


def construire_variables(reseau, troncon, minute, jour_semaine, volume, t_act, t_m1, t_m5, aval, aval_m4):
    """Toutes les entrées sont des tableaux de même forme (aplatis)."""
    tl = reseau.t_libre[troncon]
    h = 2 * np.pi * (np.asarray(minute) % 1440) / 1440
    ratio = t_act / tl
    X = np.column_stack([
        np.sin(h), np.cos(h), (np.asarray(jour_semaine) >= 5).astype(float) * np.ones_like(ratio),
        volume / reseau.capacite[troncon], ratio, ratio - t_m1 / tl, ratio - t_m5 / tl,
        np.array([reseau.troncons[e]["axe"] for e in range(reseau.nb_troncons)], dtype=float)[troncon],
        np.array([reseau.troncons[e]["sens_centre"] for e in range(reseau.nb_troncons)], dtype=float)[troncon],
        aval, aval - aval_m4,
    ]).astype(np.float32)
    return X


class MLP(nn.Module):
    def __init__(self, dim_entree, couches):
        super().__init__()
        blocs, d = [], dim_entree
        for c in couches:
            blocs += [nn.Linear(d, c), nn.ReLU()]
            d = c
        blocs.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*blocs)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class PredicteurANN:
    """Enveloppe : normalisation min-max + MLP + reconstruction du temps prédit."""

    def __init__(self, xmin=None, xmax=None, couches=config.ANN["couches"]):
        self.xmin, self.xmax = xmin, xmax
        self.modele = MLP(len(NOMS_VARIABLES), couches)
        self.couches = couches

    def _norm(self, X):
        return (X - self.xmin) / np.maximum(self.xmax - self.xmin, 1e-6)

    @torch.no_grad()
    def predire_ratio(self, X):
        self.modele.eval()
        out = []
        for i in range(0, len(X), 200_000):
            out.append(self.modele(torch.from_numpy(self._norm(X[i:i + 200_000]).astype(np.float32))).numpy())
        return np.concatenate(out)

    def predire_temps(self, reseau, troncon, X):
        ratio = X[:, NOMS_VARIABLES.index("ratio_t")] + self.predire_ratio(X)
        return reseau.t_libre[troncon] * np.maximum(ratio, 1.0)

    def predire_journee(self, reseau, j):
        """Prédiction de t+5 pour chaque minute et chaque tronçon d'une journée simulée."""
        T, E = j.temps.shape
        m = np.arange(T)
        tm = np.repeat(m, E)
        e = np.tile(np.arange(E), T)
        aval = reseau.ratio_aval_max(j.temps)
        X = construire_variables(reseau, e, tm, j.jour_semaine, j.volume.ravel(), j.temps.ravel(),
                                 j.temps[np.maximum(tm - 1, 0), e], j.temps[np.maximum(tm - 5, 0), e],
                                 aval.ravel(), aval[np.maximum(tm - 4, 0), e])
        return self.predire_temps(reseau, e, X).reshape(T, E)

    def sauvegarder(self, chemin):
        torch.save({"etat": self.modele.state_dict(), "xmin": self.xmin, "xmax": self.xmax,
                    "couches": self.couches}, chemin)

    @classmethod
    def charger(cls, chemin):
        d = torch.load(chemin, weights_only=False)
        p = cls(d["xmin"], d["xmax"], d["couches"])
        p.modele.load_state_dict(d["etat"])
        return p


def metriques(y, yhat):
    err = yhat - y
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
            "R2": float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum())}


def entrainer():
    torch.manual_seed(config.GRAINE)
    np.random.seed(config.GRAINE)
    R = Reseau()
    df = pd.read_csv(config.DOSSIER_DATA / "trafic_historique.csv")
    X = construire_variables(R, df.troncon.values, df.minute.values, df.jour_semaine.values,
                             df.volume.values, df.temps_actuel.values,
                             df.temps_t_moins_1.values, df.temps_t_moins_5.values,
                             df.ratio_aval_max.values, df.ratio_aval_max_t_moins_4.values)
    tl = R.t_libre[df.troncon.values]
    y_ratio = (df.temps_t_plus_5.values - df.temps_actuel.values) / tl

    # Découpage temporel par jours : pas de mélange dans le temps
    nj = df.jour.max() + 1
    j_train = int(nj * config.ANN["part_train"])
    j_val = int(nj * (config.ANN["part_train"] + config.ANN["part_val"]))
    itr = df.jour.values < j_train
    iva = (df.jour.values >= j_train) & (df.jour.values < j_val)
    ite = df.jour.values >= j_val
    print(f"train : jours 0-{j_train - 1} ({itr.sum():,}), val : {j_train}-{j_val - 1} ({iva.sum():,}), "
          f"test : {j_val}-{nj - 1} ({ite.sum():,})")

    p = PredicteurANN(X[itr].min(0), X[itr].max(0))
    opt = torch.optim.Adam(p.modele.parameters(), lr=config.ANN["lr"])
    Xtr = torch.from_numpy(p._norm(X[itr]).astype(np.float32))
    ytr = torch.from_numpy(y_ratio[itr].astype(np.float32))
    Xva = torch.from_numpy(p._norm(X[iva]).astype(np.float32))
    yva = torch.from_numpy(y_ratio[iva].astype(np.float32))
    historique, meilleur, etat_meilleur = [], np.inf, None
    for ep in range(config.ANN["epochs"]):
        p.modele.train()
        perm = torch.randperm(len(Xtr))  # mélange des lignes du train uniquement
        total = 0.0
        for i in range(0, len(Xtr), config.ANN["batch"]):
            b = perm[i:i + config.ANN["batch"]]
            perte = nn.functional.smooth_l1_loss(p.modele(Xtr[b]), ytr[b], beta=0.05)  # Huber : robuste aux pics
            opt.zero_grad()
            perte.backward()
            opt.step()
            total += perte.item() * len(b)
        p.modele.eval()
        with torch.no_grad():
            pv = nn.functional.mse_loss(p.modele(Xva), yva).item()
        historique.append({"epoch": ep + 1, "train": total / len(Xtr), "val": pv})
        print(f"epoch {ep + 1:2d}  mse train {total / len(Xtr):.5f}  val {pv:.5f}")
        if pv < meilleur:
            meilleur, etat_meilleur = pv, {k: v.clone() for k, v in p.modele.state_dict().items()}
    p.modele.load_state_dict(etat_meilleur)

    # Évaluation sur le test, comparaison au modèle naïf (prédiction = temps actuel)
    y = df.temps_t_plus_5.values[ite]
    yhat = p.predire_temps(R, df.troncon.values[ite], X[ite])
    naif = df.temps_actuel.values[ite]
    res = {"ANN": metriques(y, yhat), "naif": metriques(y, naif)}
    # Même chose sur les situations qui évoluent (incidents ou pointes) : là où l'anticipation compte
    evol = ite & (np.abs(df.temps_t_plus_5.values - df.temps_actuel.values) > 0.05 * tl)
    sel = evol[ite]
    res["ANN_situations_evolutives"] = metriques(y[sel], yhat[sel])
    res["naif_situations_evolutives"] = metriques(y[sel], naif[sel])
    print(json.dumps(res, indent=2))

    config.DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
    p.sauvegarder(config.DOSSIER_MODELES / "ann.pt")
    with open(config.DOSSIER_RESULTATS / "ann_metriques.json", "w") as f:
        json.dump({"test": res, "historique": historique}, f, indent=2)
    figures(df[ite], y, yhat, naif, historique)
    return p


def figures(df_test, y, yhat, naif, historique):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot([h["train"] for h in historique], label="train")
    ax[0].plot([h["val"] for h in historique], label="validation")
    ax[0].set(title="Courbe d'apprentissage (MSE)", xlabel="epoch", yscale="log")
    ax[0].legend()
    idx = np.random.default_rng(0).choice(len(y), 5000, replace=False)
    ax[1].scatter(y[idx], yhat[idx], s=3, alpha=.4)
    ax[1].plot([y.min(), y.max()], [y.min(), y.max()], "k--", lw=1)
    ax[1].set(title="Test : réel vs prédit (t+5)", xlabel="réel (min)", ylabel="prédit (min)")
    # Série temporelle sur le tronçon test ayant le plus gros incident
    d = df_test.assign(pred=yhat, naif=naif, reel=y)
    cible = d.loc[d.incident == 1].groupby(["jour", "troncon"]).size().idxmax() if d.incident.any() else (d.jour.iloc[0], 0)
    s = d[(d.jour == cible[0]) & (d.troncon == cible[1])]
    m0 = s.loc[s.incident == 1, "minute"].min() if s.incident.any() else 420
    s = s[(s.minute > m0 - 60) & (s.minute < m0 + 120)]
    ax[2].plot(s.heure + 5 / 60, s.reel, label="réel (t+5)")
    ax[2].plot(s.heure + 5 / 60, s.pred, label="ANN")
    ax[2].plot(s.heure + 5 / 60, s.naif, "--", label="naïf")
    ax[2].set(title=f"Tronçon {cible[1]} pendant un incident", xlabel="heure", ylabel="minutes")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(config.DOSSIER_RESULTATS / "ann_evaluation.png", dpi=120)


if __name__ == "__main__":
    entrainer()
