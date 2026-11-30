# Rapport technique : guidage d'itinéraire par ANN + apprentissage par renforcement

Adaptation de Huang (2024), *Alexandria Engineering Journal* 106. Dans l'article, l'agent pilote un feu.
Ici, l'agent est le conducteur : à chaque carrefour, il choisit le prochain tronçon. Un réseau de neurones (ANN)
prédit le temps de parcours de chaque tronçon 5 minutes à l'avance, et cette prédiction entre dans l'état de l'agent.

Tous les paramètres cités viennent de `config.py`.

---

## 1. Vue d'ensemble

| Brique | Rôle | Fichier |
|---|---|---|
| Simulateur de trafic | Réseau 7×7, demande, incidents, feux et stops | `simulateur/` |
| ANN (MLP) | Prédit le temps de chaque tronçon à t+5 min | `prediction/ann.py` |
| Agents ANN + RL | DQN, D3QN, D3QN résiduel, tous avec ANN | `agents/dqn.py` |
| Références | Dijkstra (4 variantes) et oracle | `agents/baselines.py` |
| Évaluation | 400 trajets de test, 3 graines, tests de Wilcoxon et de Student | `experiences/comparer.py` |
| Application | Carte Leaflet + serveur Flask | `app/` |

Déroulement d'un trajet : le véhicule arrive à un carrefour. L'ANN fournit les temps prédits à t+5 pour les tronçons.
L'agent choisit une route sortante autorisée. Le véhicule la parcourt minute par minute, à la vitesse imposée par le
trafic du moment, puis attend au feu ou au stop. On recommence jusqu'à la destination.

### 1.1 Architecture du code

```
projet/
├── config.py                   tous les réglages (réseau, feux, risque, ANN, agents, graines)
├── lancer_carte.py             démarre l'application carte
├── simulateur/
│   ├── reseau.py               grille 7×7, 144 tronçons, BPR, feux, stops, virages, Dijkstra
│   ├── demande.py              trafic minute par minute, pointes, incidents, remontée de file
│   ├── env.py                  TrafficEnv (type Gym) : reset, step, état, récompense, masque
│   └── historique.py           export de 21 jours en CSV pour l'ANN
├── prediction/ann.py           MLP : temps de chaque tronçon à t+5 min
├── agents/
│   ├── dqn.py                  DQN, D3QN, D3QN résiduel (avec ANN)
│   ├── baselines.py            références : Dijkstra (4 variantes) et oracle
│   └── commun.py               exécution d'un trajet, interface commune
├── experiences/                vérification, diagnostic, entraînement, comparaison
├── app/                        serveur Flask + carte Leaflet
├── data/                       historique CSV (régénérable, non versionné)
└── resultats/                  modèles, tableaux, figures, archives des versions
```

### 1.2 Enchaînement

```
config.py ─► simulateur ─► historique CSV ─► entraînement ANN ─► ann.pt
                 │                                                 │
                 └──────────► TrafficEnv ◄─── prédictions t+5 ─────┘
                                  │
                                  ▼
                    entraînement des agents RL ─► modèles .pt
                                  │
                                  ▼
                comparaison (jours 500 à 519) ─► tableaux, tests, figures
                                  │
                                  ▼
                    serveur Flask ─► carte Leaflet
```

À chaque carrefour :

```
trafic actuel ─► ANN ─► temps prédits t+5 ─┬─► état s (48 variables)
                                           └─► Dijkstra ─► a priori (D3QN résiduel)
état s ─► réseau Q ─► 4 Q-valeurs ─► masque (sens, demi-tour) ─► meilleure direction
```

---

## 2. Simulateur

### 2.1 Réseau

- Grille de **7 × 7 = 49 carrefours**, 1 000 m entre carrefours (longueur réelle × U(1 ; 1,35)).
- **Axes principaux** (ligne et colonne du milieu) : 70 km/h, capacité 1 800 véh/h. **Rues** : 50 km/h, 900 véh/h.
- **Sens de circulation** : les rues 2 et 4 sont à sens unique, en sens opposés. Les autres rues, les axes et le
  périphérique sont à double sens. Le réseau compte **144 tronçons, dont 24 à sens unique**. Le code vérifie que
  le graphe est fortement connexe (on peut aller de partout à partout).
- **Demi-tour interdit** : l'action qui ramène au carrefour précédent est masquée.
- Sur la carte, le réseau est placé sur Bardo – El Menzah (Tunis), dans une zone entièrement sur terre.

### 2.2 Temps de parcours : fonction BPR

`t = t_libre × (1 + 0,15 × (volume / capacité)⁴)`, plafonné à 12 × t_libre.

### 2.3 Demande

- Taux de base : 0,30 × capacité.
- Pointes du matin (8 h) et du soir (17 h 30), d'amplitude +0,85. Biais directionnel : vers le centre le matin, vers
  l'extérieur le soir.
- Bruit AR(1) (φ = 0,97, σ = 0,015). Le week-end est réduit à 60 %.
- **Incidents** : 120 par jour, dont 60 % en pointe. Ils durent 30 à 90 min et font perdre 55 à 80 % de la capacité.
  La capacité baisse progressivement sur 8 min.
- **Remontée de file** : 80 % de la perte de capacité est transmise aux tronçons amont, avec 4 min de retard,
  sur 2 niveaux.

### 2.4 Carrefours

| Type | Où | Règle |
|---|---|---|
| Feu (13) | Carrefours des axes principaux | Cycle de 90 s, 55 % du vert pour l'axe, décalage aléatoire, 3 s de redémarrage après un rouge |
| Stop (32) | Autres carrefours | Arrêt de 6 s, puis attente d'un créneau : 30 s × (v/c de la rue prioritaire)², au plus 60 s |
| Aucun (4) | Coins | Simple virage |

L'ANN et les agents voient l'**attente moyenne** au carrefour d'arrivée. L'attente **réelle** au feu dépend de la
  phase exacte du cycle, qu'ils ne connaissent pas : c'est une part d'aléa non prévisible.

### 2.5 Virages et sécurité

Pour tourner, le véhicule ralentit. Chaque manoeuvre a aussi un niveau de risque (`config.py`, `VIRAGES` et
`SECURITE`) :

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

### 2.6 Environnement RL (`TrafficEnv`, interface type Gym)

- **Actions** : 4 directions (Nord, Est, Sud, Ouest). Un masque retire les routes inexistantes, interdites ou le demi-tour.
- **État** (48 variables, normalisées entre 0 et 1) :
  - 8 variables générales : position, destination, écart à la destination, heure (sin et cos) ;
  - 10 variables pour chacune des 4 routes sortantes : validité, destination atteinte, carrefour déjà visité, temps
    actuel du tronçon, temps restant en vitesse libre, temps restant estimé sur le trafic actuel, **temps prédit
    par l'ANN à t+5**, **temps restant estimé sur les prédictions ANN**, **ralentissement du virage**,
    **points de risque de la manoeuvre**.
- **Récompense** : −1 par minute passée (virages et attentes compris), −1,5 par point de risque, +20 à l'arrivée,
  −5 si un carrefour est revisité. Le tout est multiplié par 0,1 pour l'apprentissage.
- Un épisode compte au plus 40 étapes. Les scénarios ont origine et destination à au moins 5 carrefours d'écart,
  avec 70 % des départs en pointe.
- **Jours** : 40 journées pour l'entraînement (graines 0 à 39) et 20 journées de test jamais vues (500 à 519).

---

## 3. ANN : prédiction du temps à t+5 min

### 3.1 Architecture (MLP, PyTorch)

| Couche | Taille | Activation |
|---|---|---|
| Entrée | 11 variables | — |
| Cachée 1 | 128 neurones | ReLU |
| Cachée 2 | 64 neurones | ReLU |
| Sortie | 1 neurone | linéaire |

- **2 couches cachées**, **9 857 paramètres**.
- **Sortie** : variation du rapport temps/temps libre entre t et t+5. Le temps prédit en est déduit.
- **11 entrées** (normalisées min-max) :
  - heure (sin et cos) et week-end ;
  - volume/capacité et rapport temps/temps libre actuel ;
  - variation du temps sur 1 min et sur 5 min ;
  - axe principal ou non, sens par rapport au centre ;
  - congestion maximale des tronçons aval et sa variation sur 4 min.

### 3.2 Entraînement

- **Données** : historique simulé de 21 jours, soit environ 1,44 million de lignes (une par tronçon et par minute),
  dans `data/trafic_historique.csv`.
- **Découpage temporel par jours** : 70 % entraînement, 15 % validation, 15 % test, sans mélange entre jours.
- **Optimisation** : Adam, taux d'apprentissage 10⁻³, 25 époques, lots de 1 024 exemples. Perte de Huber
  (smooth L1, β = 0,05), robuste aux pics de congestion.

### 3.3 Résultats (jours de test)

| Modèle | MAE | RMSE | R² |
|---|---|---|---|
| Naïf (temps à t+5 = temps actuel) | 0,136 | 0,822 | 0,905 |
| **ANN** | **0,107** | **0,673** | **0,936** |
| Naïf, situations qui évoluent | 0,899 | 2,153 | 0,646 |
| **ANN, situations qui évoluent** | **0,668** | **1,740** | **0,769** |

L'ANN réduit l'erreur absolue moyenne de 21 % par rapport au modèle naïf, et de 26 % quand le trafic évolue
(un bouchon qui se forme ou se résorbe).

---

## 4. Agents ANN + RL

Les trois agents reçoivent le même état de 48 variables, prédictions ANN, virages et risque compris.

### 4.1 DQN avec ANN

Deep Q-Network (Mnih et al., 2015), avec réseau cible et mémoire de rejeu, comme dans l'article de Huang.

| Couche | Taille | Activation |
|---|---|---|
| Entrée | 48 | — |
| Cachée 1 | 128 | ReLU |
| Cachée 2 | 128 | ReLU |
| Sortie | 4 (une Q-valeur par direction) | linéaire |

- **2 couches cachées**, **23 300 paramètres**.
- **Mise à jour** : `Q(s,a) ← r + γ · max_a' Q_cible(s',a')`, perte MSE, en ne considérant que les actions autorisées en s'.

### 4.2 D3QN avec ANN (Double + Dueling DQN)

- **Double DQN** : le réseau en ligne choisit `a* = argmax Q(s',a')`, le réseau cible l'évalue. Cela limite la
  surestimation des Q-valeurs.
- **Dueling** : `Q(s,a) = V(s) + A(s,a) − moyenne_a A(s,a)`.

| Partie | Couches |
|---|---|
| Tronc commun | 48 → 128 → 128 (ReLU) |
| Tête valeur V(s) | 128 → 64 (ReLU) → 1 |
| Tête avantage A(s,a) | 128 → 64 (ReLU) → 4 |

- **3 couches cachées sur chaque chemin** (2 dans le tronc commun, puis 1 dans la tête valeur ou avantage),
  **39 621 paramètres**.

### 4.3 D3QN résiduel avec ANN (agent principal)

Un DQN classique doit tout réapprendre, y compris trouver un plus court chemin. L'agent résiduel part au contraire
d'un Dijkstra et n'apprend que des corrections :

`Q(s,a) = 0,1 × a_priori(s,a) + f_θ(s,a)`

- `a_priori(s,a) = −(temps prédit du tronçon a + temps restant ensuite + ralentissement du virage + 1,5 × risque)`.
  Le temps restant est calculé par **Dijkstra sur les prédictions ANN** ;
- `f_θ` a la même architecture que le D3QN (39 621 paramètres). La dernière couche de la tête avantage est
  initialisée à zéro : au départ, l'agent se comporte exactement comme Dijkstra ;
- une **pénalité** (coefficient 0,5) porte sur la partie de f_θ qui dépend de l'action. L'agent ne s'écarte donc de
  Dijkstra que si c'est payant de façon répétée ;
- **γ = 1** : les épisodes sont finis et l'objectif est le temps total, cohérent avec l'a priori.

### 4.4 Hyperparamètres

| Paramètre | DQN et D3QN | D3QN résiduel |
|---|---|---|
| Épisodes d'entraînement | 4 000 | 3 000 |
| γ (actualisation) | 0,95 | 1,0 |
| Taux d'apprentissage (Adam) | 5·10⁻⁴ | 10⁻⁴ |
| Taille de lot | 64 | 64 |
| Mémoire de rejeu | 50 000 transitions | 50 000 |
| Début de l'apprentissage | après 1 000 transitions | idem |
| Copie du réseau cible | tous les 500 pas | idem |
| ε-greedy (début → fin, décroissance par épisode) | 1,0 → 0,05, × 0,999 | 0,2 → 0,02, × 0,999 |
| Écrêtage du gradient | norme 10 | norme 10 |
| Graines | 0, 1, 2 | 0, 1, 2 |

---

## 5. Références de comparaison (non retenues comme solutions)

| Référence | Principe |
|---|---|
| Dijkstra distance | Plus court chemin en mètres, figé au départ |
| Dijkstra trafic actuel | Plus court chemin sur les temps du départ, figé |
| GPS sur trafic actuel | Dijkstra recalculé à chaque carrefour sur les temps actuels |
| GPS sur prédictions ANN | Dijkstra recalculé à chaque carrefour sur les prédictions t+5 |
| Oracle | Dijkstra dépendant du temps qui connaît tout le trafic futur (plafond théorique) |

---

## 6. Résultats (400 trajets de test, 20 jours jamais vus, moyenne de 3 graines)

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

**Tests appariés** (Wilcoxon) :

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

### Conclusions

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

### Limites

- Réseau en grille simulé, et non un réseau réel.
- L'attente au feu dépend de la phase exacte du cycle, imprévisible pour l'agent.
- Les pointes sont très chargées (temps de trajet environ 4 fois le temps libre).

---

## 7. Reproduire les résultats

Depuis le dossier `projet/`, avec Python 3.12 et les paquets de `requirements.txt` :

```powershell
python -m experiences.verifier_simulateur
python -m simulateur.historique
python -m prediction.ann
python -m experiences.diagnostic_scenarios
python -m experiences.entrainer
python -m experiences.comparer
python lancer_carte.py
```

Durée totale : environ 50 minutes sur CPU. La dernière commande ouvre la carte sur http://localhost:5000.
Le fichier `data/trafic_historique.csv` (113 Mo) n'est pas versionné : la commande `simulateur.historique` le régénère.
