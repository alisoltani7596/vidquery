# Where was this filmed?

`vidquery locate` estimates where a video was recorded. The output is a coarse area, never a
point.

1. **Sample frames** at 1 fps (`geo.sample_fps`, capped at `geo.max_frames`).
2. **Skip person frames.** Frames whose person boxes cover more than half of the image
   (`geo.max_person_fraction`) are dropped. They say little about the place, and dropping them
   keeps the estimate about the scene, not the people in it.
3. **Predict per frame.** [GeoCLIP](https://github.com/VicenteVivan/geo-clip) (NeurIPS 2023) scores
   each remaining frame against a gallery of 100K GPS locations and keeps the top-k.
4. **Aggregate.** All frames' top-k points are pooled, weighted by a softmax over their logits,
   and clustered on the sphere.
   * The heaviest cluster is the estimate.
   * Its **confidence radius** is the distance that holds 68% of *all* the probability mass, so
     frames that disagree produce a large circle instead of a falsely precise point.
   * The next three clusters are the **alternatives**, each with its share of the mass.
5. **Round to the radius.** Coordinates get only as many decimals as the radius supports (0.1° for
   tens of km, 1° for hundreds). The radius is then widened by the rounding shift, so the
   reported circle still contains the unrounded one. The radius is never below 25 km
   (`geo.min_radius_km`).
6. **Optional VLM second opinion.** Qwen, through the same vLLM endpoint as the verifier, looks at
   the three most confident frames and names a country, a city (only when a sign or landmark
   supports it) and the visual clues it used. It is reported **next to** the GeoCLIP estimate and
   never mixed into its number.

```bash
vidquery locate video.mp4 --map where.html          # JSON on stdout, HTML map on disk
vidquery locate video.mp4 --vlm --frames            # + VLM opinion and per-frame top-1
curl -X POST localhost:8080/locate -H 'content-type: application/json' \
     -d '{"video_path": "/data/videos/clip.mp4", "vlm": true}'
curl -X POST localhost:8080/locate/map -d '{"video_path": "/data/videos/clip.mp4"}' \
     -H 'content-type: application/json' > where.html
```

`/locate` and `/locate/map` obey `server.allowed_roots` like `/ingest`. GeoCLIP loads on the first
request. The map is a self-contained page: the estimate is a circle with its radius and the
alternatives are dashed circles. There is no pin marker, and zoom is capped at city scale.
It uses Leaflet 1.9.4 with OpenStreetMap tiles. The output looks like this (abridged; mock
backend on the synthetic video, `configs/mock.yaml`):

```json
{
  "video": "data/synthetic/synthetic.mp4",
  "backend": "mock",
  "sample_fps": 1.0,
  "frames_sampled": 12,
  "frames_used": 12,
  "frames_skipped_people": 0,
  "estimate": {"lat": 40.7, "lon": -74.0, "radius_km": 27.0, "share": 0.959},
  "alternatives": [
    {"lat": 48.9, "lon": 2.4, "radius_km": 31.0, "share": 0.022},
    {"lat": 35.7, "lon": 139.7, "radius_km": 31.0, "share": 0.018}
  ],
  "coverage_mass": 0.68,
  "vlm": null,
  "notice": "Coarse estimate: the circle of radius_km around the point ho..."
}
```

GeoCLIP is an optional extra: `pip install -e ".[geo]"` (the Fir venv installs it, see
`slurm/setup_env.sh`). Tests use a deterministic mock backend and never download it.

## Benchmark

* **Data.** The [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) test set: street
  view with GPS labels, CC BY-SA 4.0. `scripts/osv5m_subset.py` draws a fixed subset (seed 0) and
  splits it **by Mapillary sequence**, so frames from one drive never land in both splits.
* **Clips.** 1,000 val and 2,000 test single images, one per sequence. There are also up to 200
  "sequence" clips per split: 3 to 8 images from one drive, all within 5 km, standing in for the
  frames of a video.
* **Protocol.** The aggregation settings (`top_k`, temperature, frame weighting, cluster bandwidth,
  radius mass) are grid-searched on **val only**, then frozen in `results/geo-params.yaml`.
  The test split is reported **once**: `scripts/geo_eval.py test` refuses to overwrite its
  result.
* **Run.** `sbatch slurm/geo_eval.sbatch` runs the whole protocol on Fir.
* **Metrics.** Errors are great-circle distances from the unrounded estimate. "in radius" is how
  often the truth falls inside the reported radius, which shows whether the radius is calibrated.

Test split, scored once on 2026-11-30 (`results/geo-eval.md`). The settings frozen on val
(`results/geo-params.yaml`) are `top_k` 5, temperature 1.0, frame weighting by mass,
`cluster_km` 750, confidence mass 0.95 and a minimum radius of 25 km.

| setting | n | <1 km % | <25 km % | <200 km % | <750 km % | <2500 km % | median km | in radius % |
|---|---|---|---|---|---|---|---|---|
| image: GeoCLIP top-1 (no aggregation) | 2000 | 0.0 | 3.1 | 21.0 | 52.2 | 77.4 | 683 | 3.1 |
| image: aggregation frozen on val | 2000 | 0.0 | 1.9 | 20.9 | 54.7 | 78.2 | 620 | 60.1 |
| sequence: GeoCLIP top-1 (no aggregation) | 200 | 0.0 | 1.5 | 12.5 | 55.0 | 81.5 | 605 | 70.5 |
| sequence: aggregation frozen on val | 200 | 0.0 | 1.0 | 16.0 | 60.5 | 84.5 | 468 | 89.0 |

* **Coarse estimates.** The estimate is a region, not a street: nothing lands within 1 km.
* **Sequences.** Pooling several frames of one drive lowers the median error from 605 to
  468 km.
* **Calibration.** Aggregation makes the radius much better calibrated than raw top-1: the truth
  falls inside it for 60% of single images (3% for top-1 with its 25 km minimum radius) and 89%
  of sequences (70.5% for top-1). That is still short of the nominal 95% for single images, so
  treat their circles as optimistic.
* **Cost.** The circles are wide: a median radius of 798 km for images and 2,344 km for
  sequences. Within-25 km accuracy also drops from 3.1% to 1.9%.

OSV-5M is street-level imagery from Mapillary. GeoCLIP was trained on Flickr photos (MP-16), so
this is an out-of-domain test. Im2GPS3k was not used because its Flickr images do not come with
one clear license.

## MOT17

`data/mot17_locations.json` records, for each of the 14 sequences, what the sources say about
where it was filmed:
* **What was checked:** the MOT16 paper's sequence table, the MOTChallenge page, and the source
  dataset of MOT17-05/06 (Ess et al., CVPR 2008).
* **What was found:** no source states a recording place for any sequence, so all 14 are
  `unknown` with null coordinates. Nothing is guessed. Secondary sources describe the
  MOT17-05/06 source data as Zurich footage, but no source says so for these two sequences;
  that note is recorded without coordinates.
* **What that means for the results:** they are qualitative only, with no ground truth to score.

| sequence | documented place | GeoCLIP estimate | share | alternatives | VLM (country / city) | frames used | error km |
|---|---|---|---|---|---|---|---|
| MOT17-01 | unknown | 45.4, 12.3 ± 30 km | 1.00 | – | Italy / Venice | 15/15 | – |
| MOT17-02 | unknown | 45.0, 13.0 ± 520 km | 1.00 | – | Italy / Venice | 20/20 | – |
| MOT17-03 | unknown | 36.0, 139.0 ± 430 km | 0.95 | 37.6, 127.0 ± 30 km | Japan / Tokyo | 50/50 | – |
| MOT17-04 | unknown | 36.0, 139.0 ± 300 km | 1.00 | – | Japan / – | 35/35 | – |
| MOT17-05 | unknown | 50.0, 10.0 ± 1600 km | 0.87 | 59.9, 10.7 ± 29 km; 40.4, -3.7 ± 28 km | France / Paris | 12/60 | – |
| MOT17-06 | unknown | 48.0, 9.0 ± 540 km | 0.95 | 59.3, 15.2 ± 29 km | Germany / Berlin | 80/86 | – |
| MOT17-07 | unknown | -40.0, 140.0 ± 3200 km | 0.64 | -29.0, 153.0 ± 620 km; -36.7, 174.5 ± 31 km; -43.5, 172.6 ± 30 km | Australia / Melbourne | 17/17 | – |
| MOT17-08 | unknown | -40.0, 140.0 ± 3500 km | 0.86 | -43.5, 172.6 ± 30 km; -32.0, 115.9 ± 32 km; -36.6, 174.4 ± 30 km | United Kingdom / London | 20/21 | – |
| MOT17-09 | unknown | -30.0, 150.0 ± 2700 km | 0.74 | -36.6, 174.4 ± 30 km; -36.0, 140.0 ± 530 km | Australia / – | 16/18 | – |
| MOT17-10 | unknown | -30.0, 150.0 ± 8900 km | 0.38 | -34.9, 138.6 ± 31 km; -16.9, 145.8 ± 29 km; 40.0, 119.0 ± 330 km | South Korea / Seoul | 22/22 | – |
| MOT17-11 | unknown | 30.0, 60.0 ± 13000 km | 0.70 | 41.0, 28.8 ± 29 km; 37.5, 126.5 ± 36 km; 20.0, -100.0 ± 400 km | India / – | 24/30 | – |
| MOT17-12 | unknown | 30.0, 60.0 ± 5600 km | 0.86 | 13.8, 100.5 ± 38 km; 14.6, 121.0 ± 32 km; 28.6, 77.1 ± 30 km | United Arab Emirates / Dubai | 26/30 | – |
| MOT17-13 | unknown | 53.5, -2.3 ± 29 km | 1.00 | – | United Kingdom / Manchester | 30/30 | – |
| MOT17-14 | unknown | 53.4, -2.2 ± 53 km | 1.00 | – | United Kingdom / London | 30/30 | – |

Recording places are not documented for these sequences (see `data/mot17_locations.json`), so this table is qualitative: there is no ground truth to score against. Estimates are coarse areas, not pins.

The GeoCLIP estimate and the VLM second opinion are shown side by side and never combined.
When GeoCLIP's radius is under 100 km (MOT17-01, -13 and -14), the VLM names the same country.
MOT17-07 to MOT17-12 get radii of 2,700 to 13,000 km, meaning the model has no confident answer
for those scenes. None of this can be scored without documented locations.

## Demo videos with known locations

Four short street-scene videos from Wikimedia Commons, each with coordinates on its file
page, are listed with title, license, author and location in `data/geo_demo_videos.json`.
`scripts/download_geo_demo.sh` fetches them into `$SCRATCH` (never into git), and
`sbatch slurm/geo_demo.sbatch` runs `vidquery locate` with the val-frozen settings and the VLM
second opinion (`results/geo-demo.md`).

| video | filmed at | estimate | radius km | error km | in radius | VLM country / city |
|---|---|---|---|---|---|---|
| [Shibuya Crossing](https://commons.wikimedia.org/wiki/File:Shibuya_Crossing.ogv) (Emran Kassim, CC BY 2.0) | Tokyo, Japan | 35.7, 139.7 | 30 | 4 | yes | Japan / Tokyo |
| [Scramble Crossing at Robinson Road](https://commons.wikimedia.org/wiki/File:Scramble_Crossing_at_Robinson_Road_in_Singapore_-_September_2022.webm) (Jun Jie Yam, CC BY 4.0) | Singapore | 1.0, 104.0 | 360 | 35 | yes | Singapore / Singapore |
| [Soundscapes of Stockholm (4) - street](https://commons.wikimedia.org/wiki/File:Soundscapes_of_Stockholm_(4)_-_street.webm) (Erik Pålsson, CC BY 3.0) | Stockholm, Sweden | 57.0, 12.0 | 1200 | 440 | yes | Sweden / Stockholm |
| [Praha, Fügnerovo náměstí, podchod pod Sokolskou](https://commons.wikimedia.org/wiki/File:Praha,_Fugnerovo_n%C3%A1m%C4%9Bst%C3%AD,_podchod_pod_Sokolskou.ogv) (Juan de Vojníkov, CC BY-SA 3.0) | Prague, Czech Republic | 46.0, 16.0 | 540 | 468 | yes | Croatia / Zagreb |

The error is the great-circle distance from the estimate as returned (rounded to its radius) to
the coordinates on the Commons page. Famous, well-photographed places (Shibuya) come out within
a few km. A generic underpass (Prague) gets a wide circle that still contains the truth, while
the VLM names the wrong country.

| Shibuya Crossing: 4 km off, 30 km radius | Prague underpass: 468 km off, 540 km radius |
|---|---|
| ![vidquery locate map for the Shibuya Crossing video](geo-map-tokyo.png) | ![vidquery locate map for the Prague underpass video](geo-map-prague.png) |

The screenshots (`slurm/geo_screenshots.sbatch`, headless Chromium from the Playwright
container) show only the map page: OpenStreetMap tiles (© OpenStreetMap contributors, ODbL) and
the estimate panel, no video frames.

## Licenses and data

| Component | License | How it is used |
|---|---|---|
| GeoCLIP code, heads and 100K GPS gallery (`pip install geoclip`) | MIT | inference only |
| CLIP ViT-L/14 backbone (`openai/clip-vit-large-patch14`) | weights released with the MIT-licensed `openai/CLIP` repo; its model card puts deployed use and surveillance out of scope | frozen image encoder inside GeoCLIP |
| OpenStreetView-5M test set | CC BY-SA 4.0 | read from the downloaded zips for metrics; no images in the repo |
| Leaflet 1.9.4 | BSD-2-Clause | loaded from unpkg with SRI hashes |
| OpenStreetMap tiles | ODbL data, © OpenStreetMap contributors (attribution shown on the map) | light use under the OSM tile policy; set `geo.map_tiles_url` for anything heavier |
| Demo videos (Wikimedia Commons, see `data/geo_demo_videos.json`) | CC BY 2.0, CC BY 3.0, CC BY 4.0, CC BY-SA 3.0; authors credited above | downloaded to `$SCRATCH` for the demo table; not in the repo |

No movie footage or frames are part of this repository. Test runs on copyrighted material stay in
`$SCRATCH` and out of git.

## Responsible use

This feature is intended for public scenes and landmarks. It outputs a confidence area, not a
precise pin, and it is not intended for locating individuals. The radius never goes below 25 km
and coordinates are rounded to match. Frames dominated by people are skipped, and the VLM is
told not to use people's appearance as a clue. Don't use it to find where a private person
lives, works or was filmed.
