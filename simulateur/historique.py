"""Génération de l'historique de trafic (sans agent) pour entraîner l'ANN.

Usage : python -m simulateur.historique
Produit data/trafic_historique.csv (une ligne par tronçon et par pas d'export).
"""
import numpy as np
import pandas as pd

import config
from simulateur.reseau import Reseau
from simulateur.demande import generer_journee

PAS_EXPORT = 3  # minutes (on simule à la minute, on exporte une minute sur trois pour limiter la taille)


def table_journee(reseau, j, indice_jour, pas=PAS_EXPORT, h=config.HORIZON_PRED):
    T, E = j.temps.shape
    minutes = np.arange(5, T - h, pas)
    tm = minutes[:, None]
    e = np.arange(E)[None, :]
    aval = reseau.ratio_aval_max(j.temps)
    vitesse = reseau.longueur[None, :] / (j.temps[tm, e] * 60) * 3.6  # km/h
    df = pd.DataFrame({
        "troncon": np.broadcast_to(e, (len(minutes), E)).ravel(),
        "jour": indice_jour,
        "jour_semaine": j.jour_semaine,
        "minute": np.broadcast_to(tm, (len(minutes), E)).ravel(),
        "heure": (np.broadcast_to(tm, (len(minutes), E)) / 60).ravel(),
        "volume": j.volume[tm, e].ravel(),
        "vitesse": vitesse.ravel(),
        "temps_actuel": j.temps[tm, e].ravel(),
        "temps_t_moins_1": j.temps[tm - 1, e].ravel(),
        "temps_t_moins_5": j.temps[tm - 5, e].ravel(),
        "ratio_aval_max": aval[tm, e].ravel(),
        "ratio_aval_max_t_moins_4": aval[tm - 4, e].ravel(),
        "incident": j.incident[tm, e].ravel().astype(int),
        "temps_t_plus_5": j.temps[tm + h, e].ravel(),
    })
    return df


def generer(nb_jours=config.DONNEES["jours_historique"], graine0=config.DONNEES["graine_jours"]):
    reseau = Reseau()
    tables = []
    for k in range(nb_jours):
        j = generer_journee(reseau, graine0 + k)
        tables.append(table_journee(reseau, j, k))
        print(f"jour {k + 1}/{nb_jours}", end="\r")
    df = pd.concat(tables, ignore_index=True)
    config.DOSSIER_DATA.mkdir(exist_ok=True)
    chemin = config.DOSSIER_DATA / "trafic_historique.csv"
    df.to_csv(chemin, index=False, float_format="%.4f")
    print(f"\n{len(df):,} lignes -> {chemin}")
    return df


if __name__ == "__main__":
    generer()
