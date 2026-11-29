# Guidage d'itinéraire par RL + ANN

Adaptation de Huang (2024), *Alexandria Engineering Journal* 106 : l'agent n'est plus le feu mais le conducteur.
Un ANN prédit le temps de chaque tronçon à t+5 min, un agent DQN choisit le prochain tronçon à chaque carrefour.

## Lancer le projet (dans l'ordre)

Depuis le dossier `projet/`, avec le Python d'Anaconda :

```powershell
python -m experiences.verifier_simulateur   # étape 2 : BPR, pointes, Dijkstra
python -m simulateur.historique             # données : data/trafic_historique.csv (~1 M lignes)
python -m prediction.ann                    # ANN : entraînement + MAE/RMSE/R² vs naïf
python -m experiences.diagnostic_scenarios  # marge disponible : Dijkstra actuel / ANN / oracle (sans RL, 1 min)
python -m experiences.entrainer             # agents ANN + RL : DQN, D3QN, D3QN résiduel × 3 graines (~40 min)
python -m experiences.comparer              # comparaison finale + test de Wilcoxon
python lancer_carte.py                      # application carte -> http://localhost:5000
```

Tous les hyperparamètres et graines sont dans `config.py`.

## Organisation

| Dossier | Contenu |
|---|---|
| `simulateur/` | `reseau.py` (grille 7×7, BPR, Dijkstra), `demande.py` (pointes, bruit AR(1), incidents, propagation vers l'amont), `env.py` (`TrafficEnv` type Gym), `historique.py` (export CSV) |
| `prediction/` | `ann.py` : MLP PyTorch, découpage temporel par jours, comparaison au modèle naïf |
| `agents/` | `qlearning.py`, `dqn.py` (DQN et D3QN = Double + Dueling), `baselines.py` (Dijkstra), `commun.py` |
| `experiences/` | vérification, entraînement, comparaison |
| `app/` | serveur Flask + carte Leaflet |
| `resultats/` | figures, tableaux, modèles entraînés |

## Choix de modélisation

- **Dynamique du véhicule** : il avance minute par minute sur le tronçon, à la vitesse imposée par la congestion du moment. Le temps réellement subi dépend donc du trafic *futur*, et c'est là que la prédiction sert.
- **État (normalisé min-max)** : position, destination, heure (sin/cos), puis pour chacune des 4 routes sortantes : validité, destination atteinte, déjà visité, temps actuel, temps restant en vitesse libre, temps restant estimé sur le trafic actuel. **Avec ANN**, on ajoute le temps prédit à t+5 et le temps restant estimé sur les prédictions. La seule différence entre « DQN sans ANN » et « DQN avec ANN » est cette information.
- **Récompense** : −minutes passées, +20 à l'arrivée, −5 si un carrefour est revisité (multipliée par 0,1 pour l'apprentissage).
- **Incidents** : la capacité baisse sur 8 min (le bouchon se forme) ; 120 par jour, dont 60 % en pointe.
- **Propagation vers l'amont** : la perte de capacité d'un tronçon bloqué remonte aux tronçons qui s'y déversent
  (80 %, avec 4 min de retard, sur 2 niveaux). Le bouchon est visible en aval avant d'atteindre l'amont :
  l'ANN reçoit la congestion des tronçons aval et peut donc l'anticiper.
- **Scénarios** : origine et destination à au moins 5 carrefours d'écart, 70 % des départs en pointe.

### Code de la route (réseau et carrefours)

- **Sens de circulation** : les axes principaux (ligne et colonne du milieu) et le boulevard périphérique sont à
  double sens, ainsi que les rues 1 et 5. Seules les rues 2 et 4, de part et d'autre de l'axe principal, sont à
  **sens unique**, en sens opposés (liste `rues_sens_unique` dans `config.py`). Le réseau passe de 168 à
  144 tronçons, dont 24 à sens unique. On vérifie qu'on peut toujours aller de n'importe quel carrefour à n'importe quel autre.
- **Demi-tour interdit** aux carrefours : l'action qui ramène au carrefour précédent est masquée.
- **Feux** (13 carrefours, tous sur un axe principal) : cycle de 90 s, l'axe principal reçoit 55 % du vert,
  décalage aléatoire entre carrefours. Un véhicule qui arrive au rouge attend le vert, plus 3 s de redémarrage.
- **Stops** (32 carrefours) : le périphérique est prioritaire, sinon la priorité alterne en damier. La rue non
  prioritaire marque l'arrêt (6 s), puis attend un créneau : 30 s × (volume/capacité de la rue prioritaire)², au plus 60 s.
- **Ce que voient les agents et l'ANN** : le temps d'un tronçon inclut l'**attente moyenne** au carrefour d'arrivée
  (12,6 s en moyenne à un feu, 6 à 60 s à un stop selon le trafic). L'attente **réelle** au feu dépend de la phase
  exacte du cycle au moment d'arriver, inconnue des agents : c'est une part d'aléa réaliste.
- Paramètres dans `config.py` (`RESEAU` et `CARREFOURS`).

## Pourquoi ces réglages (démarche)

Une première version (grille 5×5, trafic lisse) donnait des trajets de 3 min sans gain mesurable de l'ANN.
Le diagnostic `experiences/diagnostic_scenarios.py` a montré pourquoi : même un **oracle** qui connaît
le trafic futur ne gagnait que 0,3 %. Le choix d'itinéraire n'y changeait presque rien. On a donc rendu la dynamique
plus réaliste (bouchons rapides et remontée de file), jusqu'à obtenir une marge réelle :

| Dijkstra recalculé à chaque carrefour sur… | Gain vs trafic actuel |
|---|---|
| prédictions ANN (t+5) | +2,4 % |
| vrais temps à t+5 | +4,0 % |
| tout le futur (oracle, plafond théorique) | +6,0 % |

## Agent principal : D3QN résiduel

Le DQN « simple » doit tout réapprendre (y compris trouver un plus court chemin) et reste derrière un GPS
qui recalcule à chaque carrefour. On utilise donc un **Q-learning résiduel** :

`Q(s, a) = échelle × a_priori(s, a) + f_θ(s, a)`

- `a_priori(s, a) = −(temps du tronçon a + temps restant ensuite)`, calculé par Dijkstra sur les **prédictions ANN**
  (version avec ANN) ou sur le **trafic actuel** (version sans ANN) ;
- `f_θ` est un D3QN (Double + Dueling) dont la dernière couche est initialisée à zéro : l'agent démarre
  exactement comme Dijkstra et n'apprend que des corrections ;
- une pénalité sur la partie de `f_θ` qui dépend de l'action l'empêche de s'écarter de Dijkstra sans gain répété ;
- γ = 1 (épisodes finis, on minimise le temps total).

La comparaison clé du projet (4 contre 5) est donc *D3QN résiduel sans ANN* contre *D3QN résiduel avec ANN* :
même architecture, même entraînement, seule l'information de l'ANN diffère.

Autre correction : les variables d'état étaient écrêtées à 1 (temps de tronçon borné à 6 × t_libre alors que le BPR
monte à 12 ×), ce qui rendait l'agent aveugle dans 11 % des situations de pointe. Les bornes min-max couvrent
maintenant toute la plage.

## Résultats (400 trajets de test, jours jamais vus, 3 graines)

Réseau avec feux, stops et 24 tronçons à sens unique (rues 2 et 4). Seules les solutions qui combinent
**ANN + RL** sont retenues ; les Dijkstra et l'oracle servent uniquement de références.

| Méthode | Rôle | Temps moyen (min) | En pointe (min) |
|---|---|---|---|
| Dijkstra distance | référence | 24,92 | 27,71 |
| Dijkstra trafic actuel (chemin figé) | référence | 19,81 | 21,77 |
| DQN avec ANN | **ANN + RL** | 19,14 | 20,98 |
| D3QN avec ANN | **ANN + RL** | 19,11 | 20,96 |
| Dijkstra recalculé (trafic actuel) | référence | 18,45 | 20,23 |
| **D3QN résiduel avec ANN** | **ANN + RL** | **18,47** | **20,25** |
| Dijkstra recalculé (prédictions ANN) | référence | 18,34 | 20,11 |
| Oracle (futur connu) | plafond théorique | 17,49 | 19,12 |

Les trois agents arrivent à destination dans 100 % des cas. Écart entre graines : 18,39 à 18,53 min pour le
D3QN résiduel avec ANN.

ANN (test) : MAE 0,107 contre 0,136 pour le modèle naïf, R² 0,936 contre 0,905. Dans les situations qui évoluent,
R² 0,769 contre 0,646.

Tests appariés (Wilcoxon, sur la moyenne des 3 graines par trajet) :

- **D3QN résiduel avec ANN** contre Dijkstra distance : −25,9 %. Contre Dijkstra trafic actuel à chemin figé :
  −6,8 % (p = 2·10⁻⁹).
- **D3QN résiduel avec ANN** contre DQN avec ANN et D3QN avec ANN : −3,5 % et −3,4 % (p < 10⁻¹⁸). C'est la meilleure
  des trois solutions ANN + RL.
- **D3QN résiduel avec ANN** contre GPS qui recalcule sur le trafic actuel : écart nul (+0,08 %, p = 0,05).
- **D3QN résiduel avec ANN** contre GPS qui recalcule sur les prédictions ANN : +0,7 % (p = 6·10⁻⁴). Le RL n'ajoute
  rien au Dijkstra sur lequel il s'appuie.
- GPS sur prédictions ANN contre GPS sur trafic actuel : −0,6 %, non significatif (p = 0,18).

Versions précédentes archivées : `resultats/v3_sans_carrefours/` (sans feux ni stops) et
`resultats/v4_tous_sens_uniques/` (toutes les rues intérieures à sens unique).

## Application carte

- Trafic coloré façon GPS (fluide / ralenti / dense / bloqué), sur le réseau placé sur un vrai fond OpenStreetMap.
- Trois couches : **trafic actuel**, **trafic prédit à t+5**, **anticipation** (où l'ANN voit un bouchon se former ou se résorber).
- Choix du départ et de l'arrivée par clic, puis comparaison des trois solutions **ANN + RL** (DQN, D3QN, D3QN résiduel) : temps, distance, écart au D3QN résiduel.
- **Lecture animée** : les voitures (flèches GPS orientées) roulent en même temps et le trafic évolue minute par minute. La caméra suit la voiture sélectionnée, son trajet parcouru se dessine, et à chaque carrefour la décision de l'agent s'affiche (options, temps actuel / prédit, valeur Q, explication), avec une pause de 2 s désactivable.
- **Onglet Décisions** : à chaque carrefour, les options de l'agent (temps actuel, prédit, Q-valeur), avec la situation vue par l'agent à cet instant affichée sur la carte.
- **Signalisation** (visible en zoomant) : flèches des sens uniques, panneaux stop, et feux dont la couleur
  change en direct pendant la lecture. On voit la voiture s'arrêter au feu rouge ou au stop.
- **Incidents à la demande** : cliquez un tronçon puis « Créer un incident » ; les itinéraires sont recalculés.
- **Onglet Résultats** : tableau comparatif, tests statistiques, métriques de l'ANN et figures.
