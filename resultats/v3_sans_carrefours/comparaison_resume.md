| methode                             |   temps_moyen |   ecart_type |   temps_pointe |   temps_penalise |   taux_arrivee |   etapes |
|:------------------------------------|--------------:|-------------:|---------------:|-----------------:|---------------:|---------:|
| Dijkstra distance                   |        22.397 |       15.307 |         25.065 |           22.397 |          1     |    6.565 |
| Dijkstra trafic actuel              |        17.136 |       12.007 |         18.979 |           17.136 |          1     |    7.025 |
| Q-learning tabulaire                |        47.06  |       33.139 |         47.414 |           70.08  |          0.638 |   23.82  |
| DQN sans ANN                        |        16.184 |        9.521 |         17.737 |           16.184 |          1     |    7.017 |
| DQN avec ANN                        |        15.753 |        8.936 |         17.234 |           15.753 |          1     |    6.993 |
| D3QN avec ANN                       |        15.932 |        9.226 |         17.439 |           15.932 |          1     |    7.015 |
| D3QN résiduel sans ANN              |        15.587 |        9.1   |         17.098 |           15.587 |          1     |    7.018 |
| D3QN résiduel avec ANN              |        15.335 |        8.528 |         16.781 |           15.335 |          1     |    7.027 |
| Dijkstra recalcul (trafic actuel)   |        15.623 |        9.218 |         17.156 |           15.623 |          1     |    7.035 |
| Dijkstra recalcul (prédictions ANN) |        15.242 |        8.49  |         16.688 |           15.242 |          1     |    7.08  |
| Oracle (futur connu)                |        14.684 |        7.638 |         16.027 |           14.684 |          1     |    7.02  |