"""Application carte : visualiser le trafic, les prédictions de l'ANN et les décisions des agents.

Usage : python -m app.serveur   puis ouvrir http://localhost:5000
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory, abort

import config
from simulateur.reseau import Reseau, DIRECTIONS
from simulateur.demande import Incident, JOURS
from simulateur.env import TrafficEnv
from prediction.ann import PredicteurANN
from agents.commun import executer_episode
from agents.dqn import AgentDQN

STATIC = Path(__file__).parent / "static"
app = Flask(__name__, static_folder=None)

R = Reseau()
ANN = PredicteurANN.charger(config.DOSSIER_MODELES / "ann.pt")
ENV = TrafficEnv(R, predicteur=ANN, jours=config.ENV["jours_test"])
INCIDENTS_MANUELS = {}   # jour -> [Incident]
GRAINE_AGENTS = 0


def charger_politiques():
    pols = {}
    # Seules les solutions qui combinent ANN + RL sont proposées sur la carte
    M = config.DOSSIER_MODELES
    for cle in ["d3qnr_ann", "dqn_ann", "d3qn_ann"]:
        f = M / f"{cle}_g{GRAINE_AGENTS}.pt"
        if f.exists():
            pols[cle] = AgentDQN.charger(f)
    return pols


POLITIQUES = charger_politiques()
COULEURS = {"dijkstra_distance": "#5f6368", "dijkstra_actuel": "#a142f4", "gps_actuel": "#e8710a",
            "gps_ann": "#f6ae2d", "qlearning": "#b31412", "dqn": "#4285f4", "dqn_ann": "#0f9d58", "d3qn_ann": "#00796b",
            "oracle": "#202124", "d3qnr": "#1967d2", "d3qnr_ann": "#188038"}


def coords_decalees(e, decalage_m=11):
    """Les deux sens d'une rue sont dessinés côte à côte (décalage à droite du sens de circulation)."""
    (la1, lo1), (la2, lo2) = R.coords[R.u[e]], R.coords[R.v[e]]
    kx = 111_320 * math.cos(math.radians(la1))
    dx, dy = (lo2 - lo1) * kx, (la2 - la1) * 111_320
    n = math.hypot(dx, dy)
    ox, oy = dy / n * decalage_m, -dx / n * decalage_m   # normale à droite
    return [[la1 + oy / 111_320, lo1 + ox / kx], [la2 + oy / 111_320, lo2 + ox / kx]]


def journee(jour):
    return ENV.journee(int(jour), tuple(INCIDENTS_MANUELS.get(int(jour), [])))


def nom_noeud(n):
    r, c = R.position(n)
    return f"{chr(65 + r)}{c + 1}"


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/static/<path:f>")
def statique(f):
    return send_from_directory(STATIC, f)


@app.get("/resultats/<path:f>")
def fichiers_resultats(f):
    if not f.endswith(".png"):
        abort(404)
    return send_from_directory(config.DOSSIER_RESULTATS, f)


@app.get("/api/reseau")
def api_reseau():
    return jsonify({
        "noeuds": [{"id": n, "nom": nom_noeud(n), "lat": R.coords[n][0], "lon": R.coords[n][1],
                    "controle": R.controle[n]["type"]} for n in range(R.nb_noeuds)],
        "troncons": [{"id": t["id"], "u": t["u"], "v": t["v"],
                      "coords": coords_decalees(t["id"], 0 if t["sens_unique"] else 11),
                      "longueur": round(t["longueur"]), "vitesse_libre": t["vitesse_libre"], "capacite": t["capacite"],
                      "axe": t["axe"], "t_libre": round(t["t_libre"], 3), "direction": DIRECTIONS[t["direction"]],
                      "sens_unique": t["sens_unique"],
                      "arrivee": ["aucun", "feu", "stop", "prioritaire"][int(R.type_arrivee[t["id"]])],
                      "feu_vert": round(float(R.feu_vert[t["id"]]), 2), "feu_debut": round(float(R.feu_debut[t["id"]]), 2),
                      "attente_moy": round(float(R.delai_fixe[t["id"]]), 3)}
                     for t in R.troncons],
        "carrefours": config.CARREFOURS,
        "methodes": [{"id": k, "nom": p.nom, "couleur": COULEURS[k], "ann": p.utilise_ann} for k, p in POLITIQUES.items()],
        "jours": [{"id": j, "nom": f"Jour {j - config.ENV['jours_test'][0] + 1} · {JOURS[j % 7]}"} for j in config.ENV["jours_test"]],
        "centre": [config.RESEAU["centre_lat"], config.RESEAU["centre_lon"]],
        "horizon": config.HORIZON_PRED,
    })


@app.get("/api/trafic")
def api_trafic():
    """Trafic sur une fenêtre de minutes : rapports temps/temps_libre actuels et prédits."""
    jour = int(request.args.get("jour", config.ENV["jours_test"][0]))
    debut = int(float(request.args.get("debut", 480)))
    fin = int(float(request.args.get("fin", debut)))
    debut, fin = max(0, debut), min(1439, max(fin, debut))
    j = journee(jour)
    sl = slice(debut, fin + 1)
    return jsonify({
        "debut": debut, "fin": fin,
        "temps": np.round(j.temps[sl], 3).tolist(),
        "predit": np.round(j.predictions[sl], 3).tolist(),
        "volume": np.round(j.volume[sl]).astype(int).tolist(),
        "capacite": np.round(j.capacite[sl]).astype(int).tolist(),
        "incident": j.incident[sl].astype(int).tolist(),
        "delai": np.round(j.delai[sl], 3).tolist(),
    })


@app.get("/api/incidents")
def api_incidents():
    j = journee(int(request.args.get("jour", config.ENV["jours_test"][0])))
    return jsonify([i.to_dict() for i in j.incidents])


@app.post("/api/incident")
def api_ajout_incident():
    d = request.get_json()
    jour = int(d["jour"])
    INCIDENTS_MANUELS.setdefault(jour, []).append(Incident(
        troncon=int(d["troncon"]), debut=int(d["debut"]), duree=int(d.get("duree", 45)),
        reduction=float(d.get("reduction", 0.8)), manuel=True))
    return jsonify({"ok": True, "nb": len(INCIDENTS_MANUELS[jour])})


@app.delete("/api/incidents")
def api_supprimer_incidents():
    INCIDENTS_MANUELS.pop(int(request.args.get("jour", -1)), None)
    return jsonify({"ok": True})


@app.post("/api/itineraire")
def api_itineraire():
    d = request.get_json()
    jour, heure = int(d["jour"]), float(d["heure"])
    o, dest = int(d["origine"]), int(d["destination"])
    if o == dest:
        return jsonify({"erreur": "origine et destination identiques"}), 400
    incidents = tuple(INCIDENTS_MANUELS.get(jour, []))
    resultats = []
    for cle in d.get("methodes", list(POLITIQUES)):
        if cle not in POLITIQUES:
            continue
        r = executer_episode(ENV, POLITIQUES[cle], o, dest, heure, jour, incidents, detail=True)
        r["id"], r["couleur"] = cle, COULEURS[cle]
        r["distance"] = float(R.longueur[r["troncons"]].sum())
        r["arrivee_minute"] = heure * 60 + r["temps"]
        for dec in r["decisions"]:
            dec["nom_carrefour"] = nom_noeud(dec["carrefour"])
            for op in dec["options"]:
                op["nom_vers"] = nom_noeud(op["vers"])
        resultats.append(r)
    return jsonify({"resultats": resultats, "depart_minute": heure * 60})


@app.get("/api/resultats")
def api_resultats():
    D = config.DOSSIER_RESULTATS
    out = {}
    if (D / "comparaison_resume.csv").exists():
        out["resume"] = json.loads(pd.read_csv(D / "comparaison_resume.csv").round(3).to_json(orient="records"))
    for nom in ["ann_metriques", "tests_statistiques"]:
        if (D / f"{nom}.json").exists():
            out[nom] = json.load(open(D / f"{nom}.json", encoding="utf-8"))
    if "ann_metriques" in out:
        out["ann_metriques"].pop("historique", None)
    out["figures"] = [f.name for f in sorted(D.glob("*.png"))]
    return jsonify(out)


if __name__ == "__main__":
    print("Méthodes chargées :", ", ".join(p.nom for p in POLITIQUES.values()))
    app.run(host="127.0.0.1", port=5000, debug=False)
