# kfdepth (mast3r depth)

3 seeds × 5 sequences; mean over seeds (± std for ATE).

## overall (mean over sequences)

| variant | ate_all | lost_pct | kf | kf_per_100f | points | n_cand | n_qt | n_qs | n_inl | old100 | old300 | ms_query | ms_match | ms_pnp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| paper (KF only) | 0.175 | 3.1 | 145 | 12.3 | 60571 | 13003 | 6144 | 10405 | 215.0 | 20% | 9% | 10.4 | 147.3 | 23.1 |
| every frame | 0.190 | 3.5 | 1019 | 96.5 | 252888 | – | – | – | – | – | – | – | – | – |

## ATE all (m) per sequence, mean ± std over seeds

| variant | fr1_desk | fr1_room | fr1_plant | fr1_teddy | fr1_xyz |
|---|---|---|---|---|---|
| paper (KF only) | 0.083 ± 0.011 | 0.340 ± 0.032 | 0.248 ± 0.012 | 0.181 ± 0.027 | 0.023 ± 0.002 |
| every frame | 0.081 ± 0.005 | 0.384 ± 0.030 | 0.225 ± 0.024 | 0.240 ± 0.021 | 0.018 ± 0.001 |

## keyframes per sequence (mean over seeds)

| variant | fr1_desk | fr1_room | fr1_plant | fr1_teddy | fr1_xyz |
|---|---|---|---|---|---|
| paper (KF only) | 63 | 168 | 179 | 295 | 21 |
| every frame | 613 | 1222 | 1125 | 1337 | 798 |
