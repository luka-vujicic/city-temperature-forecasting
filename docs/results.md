Validation years [2007, 2008, 2009], test years [2010, 2011, 2012]; 100 cities; 12-month-ahead forecasts from each January.
Top-3 on validation (combined by simple average): Climatology (10-yr monthly mean), ETS (damped trend, additive season), SARIMA (0,1,1)(0,1,1)12.

## All models (mean over cities and years)

| model                               | type        |   val MASE |   test MASE |   test MAE (°C) |   test RMSE (°C) |   val rank |   test rank |
|:------------------------------------|:------------|-----------:|------------:|----------------:|-----------------:|-----------:|------------:|
| Climatology (10-yr monthly mean)    | local       |      0.721 |       0.798 |           0.849 |            1.077 |          2 |           1 |
| Combination: top-3 on validation    | combination |      0.721 |       0.802 |           0.858 |            1.084 |          1 |           2 |
| ETS (damped trend, additive season) | local       |      0.732 |       0.827 |           0.880 |            1.107 |          3 |           3 |
| SARIMA (0,1,1)(0,1,1)12             | local       |      0.749 |       0.843 |           0.898 |            1.121 |          4 |           4 |
| Global LightGBM                     | global      |      0.825 |       0.904 |           0.960 |            1.200 |          5 |           5 |
| Global MLP                          | global      |      0.827 |       0.905 |           0.961 |            1.206 |          6 |           6 |
| Global Ridge                        | global      |      0.882 |       0.966 |           1.029 |            1.276 |          7 |           7 |
| Seasonal naive                      | local       |      1.030 |       1.101 |           1.161 |            1.450 |          8 |           8 |

## Best model per city on the test years

|                                     |   cities |
|:------------------------------------|---------:|
| Climatology (10-yr monthly mean)    |       37 |
| ETS (damped trend, additive season) |       27 |
| Combination: top-3 on validation    |       16 |
| SARIMA (0,1,1)(0,1,1)12             |       15 |
| Global MLP                          |        4 |
| Global LightGBM                     |        1 |

## Test MASE by latitude band (best local = Climatology (10-yr monthly mean), best global = Global LightGBM)

| latitude band             |   Climatology (10-yr monthly mean) |   Global LightGBM |   Seasonal naive |   cities |
|:--------------------------|-----------------------------------:|------------------:|-----------------:|---------:|
| tropics (<23.5°)          |                              0.791 |             0.896 |            1.116 |   43 |
| subtropics (23.5-40°)     |                              0.809 |             0.923 |            1.096 |   41 |
| mid/high latitudes (>40°) |                              0.789 |             0.877 |            1.074 |   16 |
