/* Application carte : trafic, prédictions ANN et décisions des agents. */
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const hhmm = (m) => { m = ((Math.floor(m) % 1440) + 1440) % 1440; return `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`; };
const fmtMin = (x) => x < 1 ? `${Math.round(x * 60)} s` : `${x.toFixed(1)} min`;
const PAR_DEFAUT = ["d3qnr_ann", "dqn_ann", "d3qn_ann"];
const estRL = (id) => id === "qlearning" || id.startsWith("dqn") || id.startsWith("d3qn");

const S = {
  reseau: null, origine: null, destination: null, selection: "origine",
  jour: null, heure: 480, minute: 480, couche: "actuel",
  fenetre: null, chargement: null, incidents: [],
  resultats: null, depart: null, choisie: null, lecture: false, decIdx: -1, pauseJusqua: 0,
};

/* ------------------------------------------------------------ carte */
const carte = L.map("carte", { zoomControl: false, zoomSnap: 0.25 });
L.control.zoom({ position: "topright" }).addTo(carte);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
}).addTo(carte);

const couches = {
  trafic: L.layerGroup().addTo(carte),
  routes: L.layerGroup().addTo(carte),
  noeuds: L.layerGroup().addTo(carte),
  incidents: L.layerGroup().addTo(carte),
  signalisation: L.layerGroup().addTo(carte),
  surbrillance: L.layerGroup().addTo(carte),
  od: L.layerGroup().addTo(carte),
  vehicules: L.layerGroup().addTo(carte),
};
const lignes = {};   // id tronçon -> polyline
const feux = {};     // id tronçon -> pastille du feu en bout de tronçon

/* Couleur du feu vu par un tronçon à l'instant m (cycle fixe, décalage propre à chaque carrefour) */
function etatFeu(t, m) {
  const c = S.reseau.carrefours.feu_cycle_s;
  const pos = (((m * 60 - t.feu_debut) % c) + c) % c;
  return pos < t.feu_vert - 3 ? "vert" : pos < t.feu_vert ? "orange" : "rouge";
}
const COULEUR_FEU = { vert: "#1e8e3e", orange: "#f9ab00", rouge: "#d93025" };
function dessinerFeux() {
  for (const id in feux) feux[id].setStyle({ fillColor: COULEUR_FEU[etatFeu(S.reseau.troncons[id], S.minute)] });
}
const capDeg = ([[a1, o1], [a2, o2]]) => Math.atan2((o2 - o1) * Math.cos(a1 * Math.PI / 180), a2 - a1) * 180 / Math.PI;

function couleurRatio(r) {
  if (r < 1.15) return "#1e8e3e";
  if (r < 1.6) return "#f9ab00";
  if (r < 3) return "#e8453c";
  return "#8b1a10";
}
function couleurAnticipation(act, pred) {
  const d = (pred - act) / act;
  if (d > 0.08) return "#e8453c";
  if (d > 0.025) return "#f28b82";
  if (d < -0.08) return "#1a73e8";
  if (d < -0.025) return "#8ab4f8";
  return "#c8ccd0";
}

/* ------------------------------------------------------------ données de trafic */
async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).erreur || r.statusText);
  return r.json();
}

async function chargerFenetre(m, force = false) {
  const f = S.fenetre;
  if (!force && f && m >= f.debut && m <= f.fin) return;
  const debut = Math.max(0, Math.floor(m) - 20), fin = Math.min(1439, Math.floor(m) + 150);
  const cle = `${S.jour}-${debut}`;
  if (S.chargement === cle) return;
  S.chargement = cle;
  S.fenetre = await api(`/api/trafic?jour=${S.jour}&debut=${debut}&fin=${fin}`);
  S.chargement = null;
}

function donnees(e, m) {
  const f = S.fenetre;
  if (!f) return null;
  const k = Math.min(Math.max(Math.floor(m) - f.debut, 0), f.fin - f.debut);
  const t = S.reseau.troncons[e];
  return { temps: f.temps[k][e], predit: f.predit[k][e], volume: f.volume[k][e], capacite: f.capacite[k][e],
           incident: f.incident[k][e], ratio: f.temps[k][e] / t.t_libre, ratioPredit: f.predit[k][e] / t.t_libre,
           delai: f.delai ? f.delai[k][e] : 0 };
}

async function afficherMinute(m, { charger = true } = {}) {
  S.minute = m;
  $("#minute").value = Math.floor(m);
  $("#horloge-txt").textContent = hhmm(m);
  if (charger) await chargerFenetre(m);
  dessinerTrafic();
  dessinerIncidents();
  dessinerFeux();
  dessinerVehicules();
}

function dessinerTrafic() {
  if (!S.fenetre) return;
  for (const t of S.reseau.troncons) {
    const d = donnees(t.id, S.minute);
    const c = S.couche === "actuel" ? couleurRatio(d.ratio)
            : S.couche === "predit" ? couleurRatio(d.ratioPredit)
            : couleurAnticipation(d.temps, d.predit);
    lignes[t.id].setStyle({ color: c });
  }
}

function dessinerIncidents() {
  couches.incidents.clearLayers();
  for (const inc of S.incidents) {
    if (S.minute < inc.debut || S.minute >= inc.debut + inc.duree) continue;
    const [[a1, o1], [a2, o2]] = S.reseau.troncons[inc.troncon].coords;
    const icone = L.divIcon({ className: "", html: `<span class="alerte ${inc.manuel ? "manuel" : ""}">!</span>`, iconSize: [22, 22], iconAnchor: [11, 11] });
    L.marker([(a1 + a2) / 2, (o1 + o2) / 2], { icon: icone, zIndexOffset: 500 })
      .bindTooltip(`Incident ${inc.manuel ? "(ajouté)" : ""} · −${Math.round(inc.reduction * 100)} % de capacité<br>${hhmm(inc.debut)} → ${hhmm(inc.debut + inc.duree)}`)
      .on("click", () => ouvrirPopupTroncon(inc.troncon))
      .addTo(couches.incidents);
  }
}

/* ------------------------------------------------------------ réseau */
function dessinerReseau() {
  const R = S.reseau;
  for (const t of R.troncons) {
    L.polyline(t.coords, { color: "#ffffff", weight: t.axe ? 10 : 8, opacity: 1, interactive: false }).addTo(couches.trafic);
  }
  for (const t of R.troncons) {
    lignes[t.id] = L.polyline(t.coords, { color: "#1e8e3e", weight: t.axe ? 6 : 4.5, opacity: 0.95, lineCap: "round" })
      .on("click", () => ouvrirPopupTroncon(t.id))
      .addTo(couches.trafic);
  }
  // Signalisation : flèches des sens uniques, feux et stops en bout de tronçon
  for (const t of R.troncons) {
    const [[a1, o1], [a2, o2]] = t.coords;
    if (t.sens_unique) {
      L.marker([(a1 + a2) / 2, (o1 + o2) / 2], { interactive: false, icon: L.divIcon({ className: "", iconSize: [14, 14], iconAnchor: [7, 7],
        html: `<div class="fleche-sens" style="transform:rotate(${capDeg(t.coords)}deg)">▲</div>` }) }).addTo(couches.signalisation);
    }
    const k = 0.86, pos = [a1 + (a2 - a1) * k, o1 + (o2 - o1) * k];
    if (t.arrivee === "feu") {
      const cyc = R.carrefours.feu_cycle_s;
      feux[t.id] = L.circleMarker(pos, { radius: 5, weight: 2, color: "#202124", fillColor: "#1e8e3e", fillOpacity: 1 })
        .bindTooltip(`Feu · vert ${Math.round(t.feu_vert)} s sur un cycle de ${cyc} s · attente moyenne ${Math.round(t.attente_moy * 60)} s`)
        .addTo(couches.signalisation);
    } else if (t.arrivee === "stop") {
      L.marker(pos, { icon: L.divIcon({ className: "", iconSize: [13, 13], iconAnchor: [6.5, 6.5], html: '<div class="panneau-stop"></div>' }) })
        .bindTooltip("Stop : arrêt obligatoire puis attente d'un créneau (plus long si la rue prioritaire est chargée)")
        .addTo(couches.signalisation);
    }
  }
  const majSignalisation = () => carte.getZoom() >= 13.5 ? carte.addLayer(couches.signalisation) : carte.removeLayer(couches.signalisation);
  carte.on("zoomend", majSignalisation);
  for (const n of R.noeuds) {
    const nomCtrl = { feu: "feux", stop: "stop", aucun: "virage" }[n.controle];
    L.circleMarker([n.lat, n.lon], { radius: 6, color: "#5f6368", weight: 2, fillColor: "#fff", fillOpacity: 1 })
      .bindTooltip(`Carrefour ${n.nom} · ${nomCtrl}`, { direction: "top" })
      .on("click", () => choisirNoeud(n.id))
      .addTo(couches.noeuds);
  }
  setTimeout(majSignalisation, 0);
  const b = L.latLngBounds(R.noeuds.map((n) => [n.lat, n.lon]));
  const etroit = window.innerWidth < 800;
  carte.fitBounds(b, etroit ? { paddingTopLeft: [10, 60], paddingBottomRight: [10, window.innerHeight * 0.5 + 70] }
                            : { paddingTopLeft: [430, 60], paddingBottomRight: [40, 100] });
}

function ouvrirPopupTroncon(e) {
  const t = S.reseau.troncons[e], d = donnees(e, S.minute);
  const nu = S.reseau.noeuds[t.u].nom, nv = S.reseau.noeuds[t.v].nom;
  const evol = (d.predit - d.temps) / d.temps * 100;
  const html = `<div class="popup">
    <h4>${nu} → ${nv} ${t.axe ? "· axe principal" : ""}${t.sens_unique ? " · sens unique" : ""}</h4>
    <div class="kv">
      <span>Longueur</span><b>${t.longueur} m</b>
      <span>Vitesse libre</span><b>${t.vitesse_libre} km/h</b>
      <span>Capacité</span><b>${d.capacite} / ${t.capacite} véh/h</b>
      <span>Volume</span><b>${d.volume} véh/h</b>
      <span>Temps libre</span><b>${fmtMin(t.t_libre)}</b>
      <span>Au carrefour ${nv}</span><b>${{ feu: `feu (${etatFeu(t, S.minute)})`, stop: "stop", prioritaire: "prioritaire", aucun: "virage" }[t.arrivee]}${d.delai > 0.001 ? ` · attente moy. ${Math.round(d.delai * 60)} s` : ""}</b>
      <span>Temps à ${hhmm(S.minute)}</span><b>${fmtMin(d.temps)} (×${d.ratio.toFixed(2)})</b>
      <span>Prédit par l'ANN à t+5</span><b class="${evol > 3 ? "hausse" : evol < -3 ? "baisse" : ""}">${fmtMin(d.predit)} (${evol >= 0 ? "+" : ""}${evol.toFixed(0)} %)</b>
    </div>
    <div class="actions">
      <select id="inc-duree"><option value="20">20 min</option><option value="45" selected>45 min</option><option value="90">90 min</option></select>
      <select id="inc-red"><option value="0.6">−60 %</option><option value="0.8" selected>−80 %</option><option value="0.95">fermé</option></select>
      <button id="inc-ok">Créer un incident à ${hhmm(S.minute)}</button>
    </div>
    ${S.incidents.some((i) => i.manuel) ? '<div class="actions"><a href="#" id="inc-effacer">Effacer mes incidents</a></div>' : ""}
  </div>`;
  const [[a1, o1], [a2, o2]] = t.coords;
  L.popup().setLatLng([(a1 + a2) / 2, (o1 + o2) / 2]).setContent(html).openOn(carte);
  $("#inc-ok").onclick = () => ajouterIncident(e, +$("#inc-duree").value, +$("#inc-red").value);
  const eff = $("#inc-effacer");
  if (eff) eff.onclick = (ev) => { ev.preventDefault(); effacerIncidents(); };
}

async function ajouterIncident(e, duree, reduction) {
  carte.closePopup();
  await api("/api/incident", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jour: S.jour, troncon: e, debut: Math.floor(S.minute), duree, reduction }) });
  await rechargerJour();
  toast(`Incident ajouté à ${hhmm(S.minute)} pour ${duree} min` + (S.resultats ? " · itinéraires recalculés" : ""));
  if (S.resultats) await calculer();
}

async function effacerIncidents() {
  carte.closePopup();
  await api(`/api/incidents?jour=${S.jour}`, { method: "DELETE" });
  await rechargerJour();
  toast("Incidents ajoutés supprimés");
  if (S.resultats) await calculer();
}

async function rechargerJour() {
  S.incidents = await api(`/api/incidents?jour=${S.jour}`);
  await chargerFenetre(S.minute, true);
  await afficherMinute(S.minute, { charger: false });
}

/* ------------------------------------------------------------ origine / destination */
function choisirNoeud(n) {
  if (S.selection === "destination") {
    if (n === S.origine) return;
    S.destination = n;
    S.selection = S.origine === null ? "origine" : null;
  } else {
    S.origine = n;
    if (n === S.destination) S.destination = null;
    S.selection = S.destination === null ? "destination" : null;
  }
  majOD();
  if (S.origine !== null && S.destination !== null && S.resultats) calculer();
}

function majOD() {
  const R = S.reseau;
  couches.od.clearLayers();
  const fo = $("#champ-origine"), fd = $("#champ-destination");
  fo.textContent = S.origine === null ? "Cliquez un carrefour : départ" : `Départ : carrefour ${R.noeuds[S.origine].nom}`;
  fd.textContent = S.destination === null ? "Arrivée" : `Arrivée : carrefour ${R.noeuds[S.destination].nom}`;
  fo.classList.toggle("rempli", S.origine !== null);
  fd.classList.toggle("rempli", S.destination !== null);
  fo.classList.toggle("actif", S.selection === "origine");
  fd.classList.toggle("actif", S.selection === "destination");
  if (S.origine !== null) {
    const n = R.noeuds[S.origine];
    L.marker([n.lat, n.lon], { icon: L.divIcon({ className: "", html: '<div class="marqueur-a"></div>', iconSize: [18, 18], iconAnchor: [9, 9] }), zIndexOffset: 900 }).addTo(couches.od);
  }
  if (S.destination !== null) {
    const n = R.noeuds[S.destination];
    L.marker([n.lat, n.lon], { icon: L.divIcon({ className: "", html: '<div class="marqueur-b"></div>', iconSize: [26, 26], iconAnchor: [13, 30] }), zIndexOffset: 900 }).addTo(couches.od);
  }
  $("#calculer").disabled = S.origine === null || S.destination === null;
}

/* ------------------------------------------------------------ itinéraires */
function methodesCochees() { return $$("#methodes input:checked").map((i) => i.value); }

async function calculer() {
  arreterLecture();
  const btn = $("#calculer");
  btn.disabled = true; btn.textContent = "Calcul…";
  try {
    const r = await api("/api/itineraire", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ origine: S.origine, destination: S.destination, heure: S.heure / 60, jour: S.jour, methodes: methodesCochees() }) });
    S.resultats = r.resultats;
    S.depart = r.depart_minute;
    preparerTrajectoires();
    viderVehicules();
    const arrives = S.resultats.filter((x) => x.arrive);
    const best = arrives.length ? arrives.reduce((a, b) => (a.temps <= b.temps ? a : b)) : S.resultats[0];
    S.choisie = (S.resultats.find((x) => x.id === S.choisie) || S.resultats.find((x) => x.id === "d3qnr_ann") || best).id;
    afficherCartesResultats();
    dessinerRoutes();
    remplirSelectDecisions();
    afficherDecisions();
    cadrerTrajet();
    await afficherMinute(S.depart);
  } catch (e) {
    toast("Erreur : " + e.message);
  } finally {
    btn.disabled = false; btn.textContent = "Calculer l'itinéraire";
  }
}

function afficherCartesResultats() {
  const ref = S.resultats.find((x) => x.id === "d3qnr_ann") || S.resultats[0];
  const arrives = S.resultats.filter((x) => x.arrive);
  const min = Math.min(...arrives.map((x) => x.temps));
  const tries = [...S.resultats].sort((a, b) => (b.arrive - a.arrive) || a.temps - b.temps);
  $("#resultats-itineraire").innerHTML = tries.map((r) => {
    const d = r.temps - ref.temps;
    const delta = r.id === ref.id ? "référence" : `${d <= 0 ? "−" : "+"}${Math.abs(d).toFixed(1)} min vs ${ref.methode}`;
    const cls = r.id === ref.id ? "" : d < -0.05 ? "mieux" : d > 0.05 ? "pire" : "";
    return `<div class="carte-res ${r.id === S.choisie ? "choisie" : ""}" data-id="${r.id}" style="border-left-color:${r.couleur}">
      <div class="haut"><span class="temps">${r.temps.toFixed(1)} min</span><span class="delta ${cls}">${delta}</span>
        ${!r.arrive ? '<span class="badge-ko">non arrivé</span>' : Math.abs(r.temps - min) < 1e-6 ? '<span class="badge-best">le plus rapide</span>' : ""}</div>
      <div class="nom">${r.methode}</div>
      <div class="meta">${(r.distance / 1000).toFixed(2)} km · ${r.etapes} tronçons · arrivée ${hhmm(r.arrivee_minute)}</div>
      <div class="meta">Sécurité : ${r.risque} point${r.risque > 1 ? "s" : ""} de risque · ${r.gauches} à gauche · ${r.droites} à droite</div>
    </div>`;
  }).join("");
  $$(".carte-res").forEach((el) => el.onclick = () => { S.choisie = el.dataset.id; S.decIdx = -3; afficherCartesResultats(); dessinerRoutes(); remplirSelectDecisions(); afficherDecisions(); dessinerVehicules(); });
}

function coordsRoute(r) {
  const pts = [];
  r.troncons.forEach((e, i) => { const c = S.reseau.troncons[e].coords; if (i === 0) pts.push(c[0]); pts.push(c[1]); });
  return pts;
}

function dessinerRoutes() {
  couches.routes.clearLayers();
  const ordre = [...S.resultats].sort((a) => (a.id === S.choisie ? 1 : -1));
  for (const r of ordre) {
    const sel = r.id === S.choisie, pts = coordsRoute(r);
    L.polyline(pts, { color: sel ? "#0b57d0" : "#fff", weight: sel ? 13 : 10, opacity: sel ? 0.9 : 0.7, interactive: false }).addTo(couches.routes);
    L.polyline(pts, { color: r.couleur, weight: sel ? 8 : 5, opacity: sel ? 1 : 0.6, dashArray: sel ? null : "1 9", lineCap: "round" })
      .bindTooltip(`${r.methode} · ${r.temps.toFixed(1)} min`, { sticky: true })
      .on("click", () => { S.choisie = r.id; S.decIdx = -3; afficherCartesResultats(); dessinerRoutes(); remplirSelectDecisions(); afficherDecisions(); dessinerVehicules(); })
      .addTo(couches.routes);
  }
}

/* ------------------------------------------------------------ véhicules animés */
// Index du tronçon courant (dans r.troncons) pour chaque point de la trajectoire
function preparerTrajectoires() {
  for (const r of S.resultats) {
    let k = 0;
    r._idx = r.trajectoire.map((pt, i) => { if (i > 0 && pt[1] !== r.trajectoire[i - 1][1]) k++; return Math.min(k, r.troncons.length - 1); });
  }
}

function etatVehicule(r, m) {
  const T = r.trajectoire, R = S.reseau;
  const fin = () => { const e = r.troncons[r.troncons.length - 1], n = R.noeuds[r.chemin[r.chemin.length - 1]]; return { pos: [n.lat, n.lon], e, k: r.troncons.length - 1, p: 1 }; };
  if (!T.length || m <= T[0][0]) { const n = R.noeuds[r.chemin[0]]; return { pos: [n.lat, n.lon], e: r.troncons[0], k: 0, p: 0 }; }
  let lo = 0, hi = T.length - 1;
  if (m >= T[hi][0]) return fin();
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (T[mid][0] <= m) lo = mid; else hi = mid; }
  const [m1, e1, p1] = T[lo], [m2, e2, p2] = T[hi];
  const pa = e1 === e2 ? p1 : 0;
  const p = pa + (p2 - pa) * ((m - m1) / Math.max(m2 - m1, 1e-6));
  const [[a1, o1], [a2, o2]] = R.troncons[e2].coords;
  const arret = e1 === e2 && p1 >= 0.9999 && p2 >= 0.9999;   // attente au feu ou au stop
  const virage = e1 === e2 && p1 <= 1e-4 && p2 <= 1e-4 && m2 > m1;   // ralentit pour tourner
  return { pos: [a1 + (a2 - a1) * p, o1 + (o2 - o1) * p], e: e2, k: r._idx ? r._idx[hi] : 0, p, arret, virage };
}

function cap(e) {  // cap en degrés (0 = nord, sens horaire)
  const [[a1, o1], [a2, o2]] = S.reseau.troncons[e].coords;
  return Math.atan2((o2 - o1) * Math.cos(a1 * Math.PI / 180), a2 - a1) * 180 / Math.PI;
}

const vehicules = {};      // id méthode -> { mk, etiquette }
let traceParcourue = null;

function iconeVoiture(couleur, sel) {
  const t = sel ? 34 : 24;
  return L.divIcon({ className: "", iconSize: [t, t], iconAnchor: [t / 2, t / 2],
    html: `<div class="voiture ${sel ? "sel" : ""}"><svg viewBox="0 0 24 24" width="${t}" height="${t}">
      <path d="M12 2.5 L19.5 20.5 L12 16.5 L4.5 20.5 Z" fill="${couleur}" stroke="#fff" stroke-width="2.2" stroke-linejoin="round"/></svg></div>` });
}

function viderVehicules() {
  couches.vehicules.clearLayers();
  for (const k in vehicules) delete vehicules[k];
  traceParcourue = null;
  S.decIdx = -1;
  $("#suivi").hidden = true;
}

function dessinerVehicules() {
  if (!S.resultats || S.minute < S.depart - 0.01) { viderVehicules(); return; }
  if (!traceParcourue) traceParcourue = L.polyline([], { color: "#0b57d0", weight: 9, opacity: 0.95, lineCap: "round", interactive: false }).addTo(couches.vehicules);
  for (const r of S.resultats) {
    const sel = r.id === S.choisie;
    const arrive = S.minute >= S.depart + r.temps;
    const st = etatVehicule(r, S.minute);
    let v = vehicules[r.id];
    if (!v || v.sel !== sel) {
      if (v) couches.vehicules.removeLayer(v.mk);
      v = vehicules[r.id] = { mk: L.marker(st.pos, { icon: iconeVoiture(r.couleur, sel), zIndexOffset: sel ? 2000 : 1000, interactive: false }).addTo(couches.vehicules), sel, etiquette: null };
    }
    v.mk.setLatLng(st.pos);
    const el = v.mk.getElement() && v.mk.getElement().querySelector(".voiture");
    if (el) el.style.transform = `rotate(${cap(st.e)}deg)`;
    const txt = arrive ? `${r.methode.split(" (")[0]} ✓ ${r.temps.toFixed(1)} min` : sel ? r.methode.split(" (")[0] : null;
    if (txt !== v.etiquette) {
      v.mk.unbindTooltip();
      if (txt) v.mk.bindTooltip(txt, { permanent: true, direction: "right", offset: [14, 0], className: "vehicule-etiquette" });
      v.etiquette = txt;
    }
    if (sel) {
      const pts = coordsRoute(r).slice(0, st.k + 1);
      pts.push(st.pos);
      traceParcourue.setLatLngs(pts);
      majSuivi(r, st, arrive);
    }
  }
}

/* Carte d'information de la voiture suivie + décision au carrefour courant */
function majSuivi(r, st, arrive) {
  const R = S.reseau, boite = $("#suivi");
  boite.hidden = false;
  const t = R.troncons[st.e], d = donnees(st.e, S.minute);
  const vitesse = d ? (t.longueur / 1000) / (d.temps / 60) : t.vitesse_libre;
  const ecoule = Math.min(S.minute - S.depart, r.temps);
  $("#suivi-nom").innerHTML = `<span class="puce" style="background:${r.couleur}"></span>${r.methode}`;
  const decEnCours = r.decisions.filter((dec) => dec.minute <= S.minute + 1e-6).pop();
  const arret = arrive ? "" : st.arret
    ? (t.arrivee === "feu" ? `<span class="arret rouge">● Arrêté au feu rouge</span>` : `<span class="arret">■ Stop : attend un créneau</span>`)
    : st.virage && decEnCours ? `<span class="arret">${decEnCours.manoeuvre === "à gauche" ? "↰" : "↱"} Ralentit pour tourner ${decEnCours.manoeuvre}</span>` : "";
  $("#suivi-etat").innerHTML = arrive
    ? `<b>Arrivé</b> au carrefour ${R.noeuds[r.chemin[r.chemin.length - 1]].nom} en <b>${r.temps.toFixed(1)} min</b>`
    : `${R.noeuds[t.u].nom} → ${R.noeuds[t.v].nom} · ${arret || `<b>${Math.round(vitesse)} km/h</b>`} · ${ecoule.toFixed(1)} min écoulées`;
  // Dernière décision prise à l'instant courant
  let i = -1;
  r.decisions.forEach((dec, j) => { if (dec.minute <= S.minute + 1e-6) i = j; });
  if (arrive) i = -2;
  if (i === S.decIdx) return;
  const nouvelle = i > S.decIdx && S.decIdx !== -2;
  S.decIdx = i;
  couches.surbrillance.clearLayers();
  $$(".etape").forEach((el) => el.classList.toggle("en-cours", +el.dataset.i === i && $("#methode-decisions").value === r.id));
  if (i < 0) { $("#suivi-decision").innerHTML = ""; return; }
  const dec = r.decisions[i];
  dessinerOptions(dec);
  const ops = [...dec.options].sort((a, b) => (b.action === dec.choix) - (a.action === dec.choix));
  $("#suivi-decision").innerHTML = `<div class="sd-titre">Carrefour ${dec.nom_carrefour} · décision ${i + 1}/${r.decisions.length}</div>
    ${ops.map((o) => `<div class="sd-op ${o.action === dec.choix ? "choisi" : ""}">${o.action === dec.choix ? "✓" : "·"} ${o.direction} → ${o.nom_vers} <small>${o.manoeuvre ?? ""}${o.risque ? ` · risque ${o.risque}` : ""}</small>
      <span>actuel ${fmtMin(o.temps_actuel)} · prédit ${fmtMin(o.temps_predit)}${o.score === null ? "" : ` · Q ${o.score.toFixed(2)}`}</span></div>`).join("")}
    <div class="sd-expl">${explication(r, dec)}</div>`;
  const etape = $(`.etape[data-i="${i}"]`);
  if (etape && $("#methode-decisions").value === r.id) etape.scrollIntoView({ block: "nearest", behavior: "smooth" });
  if (nouvelle && S.lecture && $("#pause-decisions").checked && dec.options.length > 1) S.pauseJusqua = performance.now() + 1800;
}

function dessinerOptions(d) {
  const n = S.reseau.noeuds[d.carrefour];
  L.circleMarker([n.lat, n.lon], { radius: 18, color: "#1a73e8", weight: 4, fill: false, className: "halo", interactive: false }).addTo(couches.surbrillance);
  for (const o of d.options) {
    const t = S.reseau.troncons[o.troncon], ch = o.action === d.choix;
    L.polyline(t.coords, { color: ch ? "#1a73e8" : "#202124", weight: ch ? 9 : 6, opacity: ch ? 0.95 : 0.5, interactive: false }).addTo(couches.surbrillance);
    const [[a1, o1], [a2, o2]] = t.coords;
    L.marker([a1 + (a2 - a1) * 0.6, o1 + (o2 - o1) * 0.6], { opacity: 0, interactive: false })
      .bindTooltip(`${ch ? "✓ " : ""}${o.score === null ? fmtMin(o.temps_predit) : "Q " + o.score.toFixed(2)}`, { permanent: true, direction: "center", className: "vehicule-etiquette" })
      .addTo(couches.surbrillance);
  }
}

/* Cadrage large : départ, arrivée et tous les itinéraires visibles, sous les panneaux */
function margesCarte() {
  return window.innerWidth < 800
    ? { paddingTopLeft: [10, 150], paddingBottomRight: [10, window.innerHeight * 0.5 + 70] }
    : { paddingTopLeft: [440, 190], paddingBottomRight: [70, 110] };
}
function cadrerTrajet() {
  if (!S.resultats) return;
  const pts = S.resultats.flatMap((r) => coordsRoute(r));
  carte.fitBounds(L.latLngBounds(pts), { ...margesCarte(), maxZoom: 16 });
}
// Ne recentre que si la voiture sort de la zone visible utile (pas de tremblement de la carte)
function garderEnVue(pos) {
  const m = margesCarte(), t = carte.getSize(), p = carte.latLngToContainerPoint(pos);
  const x0 = m.paddingTopLeft[0], y0 = m.paddingTopLeft[1], x1 = t.x - m.paddingBottomRight[0], y1 = t.y - m.paddingBottomRight[1];
  if (p.x < x0 || p.x > x1 || p.y < y0 || p.y > y1)
    carte.panBy([p.x - (x0 + x1) / 2, p.y - (y0 + y1) / 2], { animate: true, duration: 0.6 });
}

let rafId = null, dernier = null;
function lancerLecture() {
  if (!S.resultats) { toast("Calculez d'abord un itinéraire"); return; }
  const fin = S.depart + Math.max(...S.resultats.map((r) => r.temps)) + 1;
  if (S.minute >= fin - 0.5 || S.minute < S.depart) { S.minute = S.depart; S.decIdx = -1; }
  S.lecture = true; S.pauseJusqua = 0; $("#lecture").textContent = "❚❚"; dernier = null;
  if ($("#suivre").checked) cadrerTrajet();
  const pas = (ts) => {
    if (!S.lecture) return;
    if (dernier !== null && ts >= S.pauseJusqua) {
      const dt = Math.min((ts - dernier) / 1000, 0.1);
      const m = Math.min(S.minute + dt * 2.5 * +$("#vitesse").value, fin);
      const ancienne = Math.floor(S.minute);
      S.minute = m;
      $("#minute").value = Math.floor(m);
      $("#horloge-txt").textContent = hhmm(m);
      if (Math.floor(m) !== ancienne) { chargerFenetre(m).then(() => { dessinerTrafic(); dessinerIncidents(); }); }
      dessinerFeux();
      dessinerVehicules();
      if ($("#suivre").checked) {
        const r = S.resultats.find((x) => x.id === S.choisie);
        if (r) garderEnVue(etatVehicule(r, m).pos);
      }
      if (m >= fin) { arreterLecture(); return; }
    }
    dernier = ts;
    rafId = requestAnimationFrame(pas);
  };
  rafId = requestAnimationFrame(pas);
}
function arreterLecture() { S.lecture = false; $("#lecture").textContent = "▶"; if (rafId) cancelAnimationFrame(rafId); }

/* ------------------------------------------------------------ décisions */
function remplirSelectDecisions() {
  $("#methode-decisions").innerHTML = S.resultats.map((r) => `<option value="${r.id}" ${r.id === S.choisie ? "selected" : ""}>${r.methode}</option>`).join("");
}

function explication(r, dec) {
  const ops = dec.options, ch = ops.find((o) => o.action === dec.choix);
  if (ops.length < 2) return "";
  const minAct = ops.reduce((a, b) => (a.temps_actuel <= b.temps_actuel ? a : b));
  const minPred = ops.reduce((a, b) => (a.temps_predit <= b.temps_predit ? a : b));
  const RL = estRL(r.id);
  let s = RL ? "Action de plus forte valeur Q (gain attendu jusqu'à l'arrivée)." : "Premier tronçon du plus court chemin restant.";
  if (ch.action !== minAct.action && ch.action === minPred.action && r.id.includes("ann"))
    s += ` <b>Anticipation :</b> vers ${minAct.nom_vers} est plus court maintenant, mais l'ANN prévoit qu'il passe à ${fmtMin(minAct.temps_predit)} dans 5 min.`;
  const evol = (ch.temps_predit - ch.temps_actuel) / ch.temps_actuel;
  if (evol > 0.1) s += ` Le tronçon choisi va se charger (+${Math.round(evol * 100)} % prévu) : le reste du trajet compense.`;
  return s;
}

function afficherDecisions() {
  const id = $("#methode-decisions").value || S.choisie;
  const r = S.resultats && S.resultats.find((x) => x.id === id);
  if (!r) return;
  const RL = estRL(r.id);
  const avecAnn = r.id.includes("ann");
  $("#liste-decisions").innerHTML = r.decisions.map((d, i) => {
    const lignesOps = d.options.map((o) => {
      const ev = (o.temps_predit - o.temps_actuel) / o.temps_actuel * 100;
      return `<tr class="${o.action === d.choix ? "choisi" : ""}"><td>${o.action === d.choix ? "✓ " : ""}${o.direction} → ${o.nom_vers}</td>
        <td>${fmtMin(o.temps_actuel)}</td>
        <td class="${ev > 3 ? "hausse" : ev < -3 ? "baisse" : ""}">${fmtMin(o.temps_predit)}</td>
        <td>${o.score === null ? "–" : o.score.toFixed(2)}</td></tr>`;
    }).join("");
    return `<div class="etape" data-i="${i}">
      <div class="titre"><span class="num">${i + 1}</span>Carrefour <b>${d.nom_carrefour}</b> → ${d.direction}<span class="heure">${hhmm(d.minute)} · ${fmtMin(d.duree)}</span></div>
      <table><tr><th>Route</th><th>Actuel</th><th>Prédit t+5</th><th>${RL ? "Q" : "−coût"}</th></tr>${lignesOps}</table>
      <div class="explication">${explication(r, d)}${!avecAnn && !RL && r.id !== "dijkstra_distance" ? "" : ""}</div>
    </div>`;
  }).join("") + `<p class="aide">${r.arrive ? `Arrivé en ${r.temps.toFixed(1)} min.` : "Non arrivé dans la limite d'étapes."}
     ${avecAnn ? "Cet agent voit les temps prédits par l'ANN." : "Cet agent ne voit que le trafic actuel."}</p>`;
  $$(".etape").forEach((el) => {
    el.onmouseenter = () => surlignerDecision(r, r.decisions[+el.dataset.i]);
    el.onmouseleave = () => { if (!S.lecture) { S.decIdx = -3; dessinerVehicules(); } };
  });
}

async function surlignerDecision(r, d) {
  if (S.lecture) return;
  S.decIdx = -3;  // force le réaffichage de la décision courante ensuite
  couches.surbrillance.clearLayers();
  dessinerOptions(d);
  await afficherMinute(d.minute);
}

/* ------------------------------------------------------------ résultats globaux */
async function chargerResultats() {
  const r = await api("/api/resultats");
  let h = "";
  if (r.resume) {
    h += `<h3>Comparaison sur ${"400"} trajets de test</h3><table class="tab"><tr><th>Méthode</th><th>Temps moy.</th><th>σ</th><th>Pointe</th><th>Risque</th><th>Arrivée</th></tr>`;
    h += r.resume.map((x) => `<tr class="${x.methode === "D3QN résiduel avec ANN" ? "nous" : ""}"><td>${x.methode}</td><td>${x.temps_moyen.toFixed(2)}</td><td>${x.ecart_type.toFixed(2)}</td><td>${x.temps_pointe.toFixed(2)}</td><td>${x.risque_moyen == null ? "–" : x.risque_moyen.toFixed(2)}</td><td>${(x.taux_arrivee * 100).toFixed(1)} %</td></tr>`).join("");
    h += "</table>";
  } else {
    h += '<p class="vide">Lancez <code>python -m experiences.comparer</code> pour obtenir le tableau comparatif.</p>';
  }
  if (r.tests_statistiques) {
    h += "<h3>Tests statistiques (appariés, par trajet)</h3>";
    for (const [k, v] of Object.entries(r.tests_statistiques)) {
      if (k === "par_graine") continue;
      h += `<div class="stat"><b>${k}</b><br>gain moyen ${v.gain_moyen_min.toFixed(3)} min (${(v.gain_relatif * 100).toFixed(2)} %) ·
        Wilcoxon p = ${v.p_wilcoxon === null ? "–" : v.p_wilcoxon.toExponential(2)} · trajets améliorés ${(v.part_scenarios_ameliores * 100).toFixed(0)} %, dégradés ${(v.part_scenarios_degrades * 100).toFixed(0)} %</div>`;
    }
  }
  if (r.ann_metriques) {
    const t = r.ann_metriques.test;
    h += `<h3>ANN de prédiction (test)</h3><table class="tab"><tr><th></th><th>MAE</th><th>RMSE</th><th>R²</th></tr>
      <tr class="nous"><td>ANN</td><td>${t.ANN.MAE.toFixed(4)}</td><td>${t.ANN.RMSE.toFixed(4)}</td><td>${t.ANN.R2.toFixed(3)}</td></tr>
      <tr><td>Naïf (t+5 = t)</td><td>${t.naif.MAE.toFixed(4)}</td><td>${t.naif.RMSE.toFixed(4)}</td><td>${t.naif.R2.toFixed(3)}</td></tr>
      <tr class="nous"><td>ANN · situations évolutives</td><td>${t.ANN_situations_evolutives.MAE.toFixed(4)}</td><td>${t.ANN_situations_evolutives.RMSE.toFixed(4)}</td><td>${t.ANN_situations_evolutives.R2.toFixed(3)}</td></tr>
      <tr><td>Naïf · situations évolutives</td><td>${t.naif_situations_evolutives.MAE.toFixed(4)}</td><td>${t.naif_situations_evolutives.RMSE.toFixed(4)}</td><td>${t.naif_situations_evolutives.R2.toFixed(3)}</td></tr></table>`;
  }
  if (r.figures && r.figures.length) {
    h += '<h3>Figures</h3><div class="figs">' + r.figures.map((f) => `<a href="/resultats/${f}" target="_blank"><img src="/resultats/${f}" alt="${f}"></a>`).join("") + "</div>";
  }
  $("#bloc-resultats").innerHTML = h;
}

/* ------------------------------------------------------------ interface */
function toast(msg) {
  const t = $("#toast"); t.innerHTML = msg; t.hidden = false;
  clearTimeout(toast.id); toast.id = setTimeout(() => (t.hidden = true), 3500);
}

function brancherInterface() {
  $$(".onglet").forEach((b) => b.onclick = () => {
    $$(".onglet").forEach((x) => x.classList.toggle("actif", x === b));
    $$(".contenu").forEach((c) => c.classList.toggle("actif", c.id === `onglet-${b.dataset.onglet}`));
    if (b.dataset.onglet === "resultats") chargerResultats();
  });
  $$(".couche").forEach((b) => b.onclick = () => {
    S.couche = b.dataset.couche;
    $$(".couche").forEach((x) => x.classList.toggle("actif", x === b));
    $("#legende-trafic").hidden = S.couche === "anticipation";
    $("#legende-anticipation").hidden = S.couche !== "anticipation";
    $("#horloge-info").textContent = { actuel: "Trafic affiché", predit: "Prévision ANN pour +5 min", anticipation: "Évolution prévue à +5 min" }[S.couche];
    dessinerTrafic();
  });
  $("#champ-origine").onclick = () => { S.selection = "origine"; majOD(); };
  $("#champ-destination").onclick = () => { S.selection = "destination"; majOD(); };
  $("#inverser").onclick = () => { [S.origine, S.destination] = [S.destination, S.origine]; majOD(); if (S.resultats && S.origine !== null && S.destination !== null) calculer(); };
  const majHeure = (v) => { S.heure = +v; $("#heure").value = v; $("#heure-txt").textContent = hhmm(v); arreterLecture(); afficherMinute(S.heure); };
  $("#heure").oninput = (e) => majHeure(e.target.value);
  $$(".raccourcis button").forEach((b) => b.onclick = () => majHeure(b.dataset.h));
  $("#jour").onchange = async (e) => { S.jour = +e.target.value; S.fenetre = null; await rechargerJour(); if (S.resultats) calculer(); };
  $("#calculer").onclick = calculer;
  $("#minute").oninput = (e) => { arreterLecture(); S.decIdx = -3; afficherMinute(+e.target.value); };
  $("#lecture").onclick = () => (S.lecture ? arreterLecture() : lancerLecture());
  $("#methode-decisions").onchange = (e) => { S.choisie = e.target.value; S.decIdx = -3; afficherCartesResultats(); dessinerRoutes(); afficherDecisions(); dessinerVehicules(); };
}

async function init() {
  S.reseau = await api("/api/reseau");
  S.jour = S.reseau.jours[0].id;
  $("#jour").innerHTML = S.reseau.jours.map((j) => `<option value="${j.id}">${j.nom}</option>`).join("");
  $("#methodes").innerHTML = S.reseau.methodes.map((m) => `<label class="methode">
    <input type="checkbox" value="${m.id}" ${PAR_DEFAUT.includes(m.id) ? "checked" : ""}>
    <span class="puce" style="background:${m.couleur}"></span>${m.nom}${m.ann ? '<span class="tag">ANN</span>' : ""}</label>`).join("");
  dessinerReseau();
  brancherInterface();
  majOD();
  S.incidents = await api(`/api/incidents?jour=${S.jour}`);
  await afficherMinute(S.heure);
}
init();
