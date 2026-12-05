# kfdepth (gt depth)

3 seeds × 5 sequences; mean over seeds (± std for ATE).

## overall (mean over sequences)

| variant | ate_all | lost_pct | kf | kf_per_100f | points | n_cand | n_qt | n_qs | n_inl | old100 | old300 | ms_query | ms_match | ms_pnp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| paper (KF only) | 0.102 | 2.8 | 133 | 11.3 | 55807 | 12606 | 5672 | 10452 | 205.0 | 24% | 13% | 9.6 | 148.7 | 23.2 |
| every frame | 0.108 | 2.0 | 1036 | 98.0 | 242376 | – | – | – | – | – | – | – | – | – |

## ATE all (m) per sequence, mean ± std over seeds

| variant | fr1_desk | fr1_room | fr1_plant | fr1_teddy | fr1_xyz |
|---|---|---|---|---|---|
| paper (KF only) | 0.045 ± 0.008 | 0.168 ± 0.056 | 0.081 ± 0.007 | 0.201 ± 0.046 | 0.017 ± 0.002 |
| every frame | 0.038 ± 0.006 | 0.273 ± 0.026 | 0.053 ± 0.004 | 0.163 ± 0.021 | 0.014 ± 0.000 |

## keyframes per sequence (mean over seeds)

| variant | fr1_desk | fr1_room | fr1_plant | fr1_teddy | fr1_xyz |
|---|---|---|---|---|---|
| paper (KF only) | 60 | 175 | 144 | 273 | 14 |
| every frame | 596 | 1271 | 1135 | 1380 | 798 |
