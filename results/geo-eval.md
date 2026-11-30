# Geolocation test results (2026-11-30 20:48 UTC)

Split `test`, 2200 clips (2000 image, 200 sequence), run once with parameters frozen on val: top_k=5, temperature=1.0, frame_weighting=mass, cluster_km=750.0, confidence_mass=0.95, min_radius_km=25.0.
Predictions `geoclip-top50.npz`, manifest sha256 cfc98b7fbe9f, 8d938692d60d.

| setting | n | <1 km % | <25 km % | <200 km % | <750 km % | <2500 km % | median km | mean km | in radius % | median radius km |
|---|---|---|---|---|---|---|---|---|---|---|
| image: GeoCLIP top-1 (no aggregation) | 2000 | 0.0 | 3.1 | 21.0 | 52.2 | 77.4 | 683 | 2319 | 3.1 | 25 |
| image: aggregation frozen on val | 2000 | 0.0 | 1.9 | 20.9 | 54.7 | 78.2 | 620 | 2282 | 60.1 | 798 |
| sequence: GeoCLIP top-1 (no aggregation) | 200 | 0.0 | 1.5 | 12.5 | 55.0 | 81.5 | 605 | 1815 | 70.5 | 1676 |
| sequence: aggregation frozen on val | 200 | 0.0 | 1.0 | 16.0 | 60.5 | 84.5 | 468 | 1814 | 89.0 | 2344 |

Errors are great-circle distances from the raw estimate to the truth. 'in radius' is how often the truth falls inside the reported confidence radius.
