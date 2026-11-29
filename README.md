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
- **Récompense** : −minutes passées (virages compris), −1,5 par point de risque, +20 à l'arrivée, −5 si un carrefour
  est revisité (multipliée par 0,1 pour l'apprentissage).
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

### Virages et sécurité

Pour tourner, le véhicule ralentit, et chaque manoeuvre a un niveau de risque (`config.py`, `VIRAGES` et `SECURITE`) :

| Manoeuvre | Ralentissement | Points de risque |
|---|---|---|
| Tout droit | 0 s | 0 |
| À droite | 4 s | 1 |
| À gauche à un feu | 7 s | 1 (mouvement protégé par le cycle) |
| À gauche sans feu | 7 s | 3 (on coupe le flux d'en face) |
| Virage dans un coin de la grille | 4 ou 7 s | 0 (pas de trafic à couper) |
| En plus : repartir d'un stop | — | +1 (on coupe la route prioritaire) |
| En plus : tronçon avec un incident en cours | — | +2 |

Chaque point de risque coûte l'équivalent de **1,5 min** dans la récompense : l'agent arbitre entre gagner du
temps et éviter les manoeuvres dangereuses. Les Dijkstra et l'oracle comptent le ralentissement des virages,
mais pas le risque (ils minimisent seulement le temps).

L'état de l'agent contient, pour chaque route, le ralentissement du virage et les points de risque.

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

Réseau avec feux, stops, 24 tronçons à sens unique, ralentissement aux virages et points de risque.
Seules les solutions **ANN + RL** sont retenues ; les Dijkstra et l'oracle servent de références.

| Méthode | Type | Temps moyen (min) | En pointe (min) | Risque / trajet | Virages à gauche |
|---|---|---|---|---|---|
| Dijkstra distance | référence | 25,08 | 27,87 | 5,93 | 1,18 |
| Dijkstra trafic actuel | référence | 20,00 | 21,97 | 4,46 | 1,19 |
| DQN avec ANN | **ANN + RL** | 19,78 | 21,67 | **3,50** | **0,91** |
| D3QN avec ANN | **ANN + RL** | 19,70 | 21,57 | 3,54 | 0,94 |
| **D3QN résiduel avec ANN** | **ANN + RL** | **19,19** | **21,03** | 3,86 | 1,00 |
| GPS sur trafic actuel | référence | 18,64 | 20,45 | 4,33 | 1,20 |
| GPS sur prédictions ANN | référence | 18,52 | 20,30 | 4,25 | 1,20 |
| Oracle | plafond (temps seul) | 17,70 | 19,33 | 4,12 | 1,15 |

Poids du risque : 1,5 min par point. Tous arrivent à destination dans 100 % des cas. Écart entre graines pour le
D3QN résiduel avec ANN : 19,12 à 19,24 min. Les références (GPS, oracle) minimisent le temps, virages compris,
mais ignorent le risque.

ANN (test) : MAE 0,107 contre 0,136 pour le modèle naïf, R² 0,936 contre 0,905.

Tests appariés (Wilcoxon) :

| Comparaison (D3QN résiduel avec ANN contre…) | Temps | p (temps) | Risque | p (risque) |
|---|---|---|---|---|
| GPS sur trafic actuel | +3,0 % | 8·10⁻¹⁶ | 4,33 → 3,86 (−11 %) | 3·10⁻⁴ |
| GPS sur prédictions ANN | +3,7 % | 2·10⁻²⁰ | 4,25 → 3,86 (−9 %) | 1·10⁻³ |
| Dijkstra trafic actuel (chemin figé) | −4,0 % | 0,72 | 4,46 → 3,86 (−13 %) | 1·10⁻⁵ |
| DQN avec ANN | −3,0 % | 1·10⁻⁴ | 3,50 → 3,86 (+10 %) | 5·10⁻⁶ |
| D3QN avec ANN | −2,6 % | 1·10⁻⁴ | 3,54 → 3,86 (+9 %) | 2·10⁻⁵ |

Effet du poids du risque (D3QN résiduel avec ANN) :

| Poids par point de risque | Temps moyen | Risque / trajet | Virages à gauche |
|---|---|---|---|
| 0,5 min | 18,72 min | 4,14 | 1,12 |
| 1,5 min | 19,19 min (+2,5 %) | 3,86 (−7 %) | 1,00 |

Conclusions :

1. **Compromis temps / sécurité** : avec un poids de 1,5 min par point, les trois agents ANN + RL prennent nettement
   moins de risques que les GPS, de façon très significative : −11 % pour le D3QN résiduel, −19 % pour le DQN.
   En échange, ils roulent 3 à 6 % plus longtemps.
2. Le **D3QN résiduel avec ANN** est le meilleur équilibre : le plus rapide des trois agents (−3 % face au DQN), avec
   11 % de risque en moins que le GPS sur trafic actuel. Le **DQN avec ANN** est le plus prudent (3,50 points,
   0,91 virage à gauche par trajet), mais le plus lent.
3. Sur le coût total que les agents optimisent (temps + 1,5 min × risque), les trois agents et les GPS sont très
   proches : 24,98 pour le D3QN résiduel, 24,89 pour le GPS sur prédictions ANN, 25,14 pour le GPS sur trafic actuel.
   Les agents choisissent des trajets plus sûrs, mais ne font pas mieux sur ce coût combiné qu'un GPS qui ignore le risque.
4. L'ANN prédit mieux que le modèle naïf (R² 0,936 contre 0,905). Le GPS recalculé sur ses prédictions est 0,7 %
   plus rapide que sur le trafic actuel (p = 0,04).
5. Le poids se règle dans `config.py` (`SECURITE["poids_min"]`) : plus il est élevé, plus les agents sont prudents
   et plus les trajets sont longs.

Versions précédentes archivées dans `resultats/` : `v3_sans_carrefours`, `v4_tous_sens_uniques`, `v5_sans_virages`, `v6_poids_risque_0.5`.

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
