| methode                             |   temps_moyen |   ecart_type |   temps_pointe |   temps_penalise |   taux_arrivee |   etapes |
|:------------------------------------|--------------:|-------------:|---------------:|-----------------:|---------------:|---------:|
| Dijkstra distance                   |        24.917 |       15.308 |         27.712 |           24.917 |              1 |    6.645 |
| Dijkstra trafic actuel              |        19.806 |       12.047 |         21.765 |           19.806 |              1 |    7.325 |
| DQN avec ANN                        |        19.137 |       10.857 |         20.982 |           19.137 |              1 |    7.198 |
| D3QN avec ANN                       |        19.113 |       10.77  |         20.961 |           19.113 |              1 |    7.198 |
| Dijkstra recalcul (trafic actuel)   |        18.453 |        9.967 |         20.227 |           18.453 |              1 |    7.39  |
| D3QN résiduel avec ANN              |        18.468 |        9.996 |         20.246 |           18.468 |              1 |    7.268 |
| Dijkstra recalcul (prédictions ANN) |        18.34  |        9.882 |         20.105 |           18.34  |              1 |    7.365 |
| Oracle (futur connu)                |        17.491 |        8.626 |         19.119 |           17.491 |              1 |    7.31  |