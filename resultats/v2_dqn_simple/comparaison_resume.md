| methode                             |   temps_moyen |   ecart_type |   temps_pointe |   temps_penalise |   taux_arrivee |   etapes |
|:------------------------------------|--------------:|-------------:|---------------:|-----------------:|---------------:|---------:|
| Dijkstra distance                   |        22.397 |       15.307 |         25.065 |           22.397 |          1     |    6.565 |
| Dijkstra trafic actuel              |        17.136 |       12.007 |         18.979 |           17.136 |          1     |    7.025 |
| Q-learning tabulaire                |        47.06  |       33.139 |         47.414 |           70.08  |          0.638 |   23.82  |
| DQN sans ANN                        |        16.206 |        9.75  |         17.781 |           16.206 |          1     |    7.003 |
| DQN avec ANN                        |        16.082 |        9.404 |         17.623 |           16.082 |          1     |    7.062 |
| D3QN avec ANN                       |        16.149 |        9.523 |         17.69  |           16.149 |          1     |    7.008 |
| Dijkstra recalcul (trafic actuel)   |        15.623 |        9.218 |         17.156 |           15.623 |          1     |    7.035 |
| Dijkstra recalcul (prédictions ANN) |        15.242 |        8.49  |         16.688 |           15.242 |          1     |    7.08  |
| Oracle (futur connu)                |        14.684 |        7.638 |         16.027 |           14.684 |          1     |    7.02  |