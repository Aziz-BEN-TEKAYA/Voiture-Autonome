| methode                             |   temps_moyen |   ecart_type |   temps_pointe |   temps_penalise |   taux_arrivee |   etapes |
|:------------------------------------|--------------:|-------------:|---------------:|-----------------:|---------------:|---------:|
| Dijkstra distance                   |         3.248 |        1.672 |          3.637 |            3.248 |          1     |    3.465 |
| Dijkstra trafic actuel              |         3.09  |        1.431 |          3.439 |            3.09  |          1     |    3.465 |
| Q-learning tabulaire                |         3.721 |        3.176 |          4.279 |            6.131 |          0.958 |    4.912 |
| DQN sans ANN                        |         3.225 |        1.547 |          3.581 |            3.225 |          1     |    3.465 |
| DQN avec ANN                        |         3.228 |        1.589 |          3.619 |            3.228 |          1     |    3.465 |
| D3QN avec ANN                       |         3.226 |        1.552 |          3.621 |            3.226 |          1     |    3.465 |
| Dijkstra recalcul (trafic actuel)   |         3.09  |        1.43  |          3.439 |            3.09  |          1     |    3.465 |
| Dijkstra recalcul (prédictions ANN) |         3.09  |        1.43  |          3.439 |            3.09  |          1     |    3.465 |