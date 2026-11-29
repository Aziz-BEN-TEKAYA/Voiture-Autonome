| methode                             |   temps_moyen |   ecart_type |   temps_pointe |   temps_penalise |   taux_arrivee |   etapes |
|:------------------------------------|--------------:|-------------:|---------------:|-----------------:|---------------:|---------:|
| Dijkstra distance                   |        24.856 |       14.946 |         27.616 |           24.856 |          1     |    6.895 |
| Dijkstra trafic actuel              |        20.962 |       13.42  |         23.198 |           20.962 |          1     |    7.535 |
| Q-learning tabulaire                |        47.804 |       31.799 |         50.585 |           54.565 |          0.905 |   16.357 |
| DQN sans ANN                        |        20.113 |       11.556 |         22.114 |           20.113 |          1     |    7.33  |
| DQN avec ANN                        |        20.14  |       11.803 |         22.159 |           20.14  |          1     |    7.368 |
| D3QN avec ANN                       |        20.142 |       11.502 |         22.137 |           20.142 |          1     |    7.403 |
| D3QN résiduel sans ANN              |        19.778 |       11.536 |         21.777 |           19.778 |          1     |    7.443 |
| D3QN résiduel avec ANN              |        19.68  |       11.32  |         21.651 |           19.68  |          1     |    7.445 |
| Dijkstra recalcul (trafic actuel)   |        19.804 |       11.562 |         21.811 |           19.804 |          1     |    7.545 |
| Dijkstra recalcul (prédictions ANN) |        19.672 |       11.399 |         21.655 |           19.672 |          1     |    7.55  |
| Oracle (futur connu)                |        18.819 |       10.125 |         20.65  |           18.819 |          1     |    7.455 |