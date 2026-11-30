# Geolocation aggregation tuned on `val` (2026-11-30 20:48 UTC)

Validation clips: 1200 (1000 image, 200 sequence). Selected by median error.

| top_k | temperature | frame_weighting | cluster_km | n | <25 km % | <200 km % | median km | in radius % |
|---|---|---|---|---|---|---|---|---|
| 5 | 1.0 | mass | 750.0 | 1200 | 2.2 | 21.5 | 582 | 33.9 |
| 10 | 1.0 | mass | 750.0 | 1200 | 2.2 | 21.8 | 584 | 40.3 |
| 10 | 1.0 | uniform | 750.0 | 1200 | 2.0 | 21.8 | 585 | 41.4 |
| 5 | 2.0 | mass | 750.0 | 1200 | 2.1 | 21.7 | 588 | 38.0 |
| 5 | 2.0 | uniform | 750.0 | 1200 | 1.9 | 21.7 | 588 | 39.0 |
| 5 | 1.0 | uniform | 750.0 | 1200 | 2.1 | 21.6 | 592 | 35.0 |
| 10 | 2.0 | mass | 750.0 | 1200 | 2.0 | 22.1 | 594 | 43.3 |
| 5 | 4.0 | mass | 750.0 | 1200 | 2.2 | 21.8 | 595 | 40.1 |
| 5 | 4.0 | uniform | 750.0 | 1200 | 2.0 | 21.7 | 595 | 41.0 |
| 20 | 1.0 | mass | 750.0 | 1200 | 1.9 | 23.2 | 596 | 45.8 |
| 3 | 2.0 | uniform | 750.0 | 1200 | 2.5 | 20.9 | 598 | 34.0 |
| 10 | 2.0 | uniform | 750.0 | 1200 | 2.2 | 21.9 | 600 | 44.3 |
| 3 | 4.0 | uniform | 750.0 | 1200 | 2.6 | 21.0 | 600 | 37.1 |
| 20 | 1.0 | uniform | 750.0 | 1200 | 1.9 | 23.2 | 601 | 46.3 |
| 3 | 4.0 | mass | 750.0 | 1200 | 2.4 | 20.9 | 605 | 35.2 |

Radius calibration (target: truth inside the radius on 68% of val clips):

| confidence_mass | in radius % | median radius km |
|---|---|---|
| 0.5 | 19.1 | 145 |
| 0.6 | 26.8 | 200 |
| 0.68 | 33.9 | 258 |
| 0.75 | 39.9 | 358 |
| 0.8 | 45.2 | 430 |
| 0.9 | 59.9 | 900 |
| 0.95 | 63.0 | 956 |

Frozen: top_k=5, temperature=1.0, frame_weighting=mass, cluster_km=750.0, confidence_mass=0.95, min_radius_km=25.0
