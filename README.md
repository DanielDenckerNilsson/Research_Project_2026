# Research_Porject_2026
# Travel time to acute hospitals vs. area wealth and education

Proof-of-concept pipeline for an individual project at the IT University of Copenhagen
(December 2026). It tests whether modelled travel time to the nearest acute hospital varies with
area wealth (flat price per m², BM011) and education (school Soc_ref) in Copenhagen +
Frederiksberg and Aarhus.

## Install

Python 3.12.10 (used for the reported results).

```
pip install -r requirements.txt
```

## Input data (not included)

- Housing prices: Realkreditrådet, table BM011 (downloaded 2026-11-19)
- School data: Ministry of Education, Soc_ref (downloaded 2026-11-19), uddannelsesstatistik.dk
- OpenStreetMap through the Overpass API (needs internet on the first run; responses are cached
  in `cache_v3/`)

## Run

```
python generate_summary_v3.py --bm011 K_benhavnske_boligpriser.xlsx Aarhus_boligpriser.xlsx --socref Sociooekonomisk_reference.xlsx
python generate_summary_v3.py --bm011 K_benhavnske_boligpriser.xlsx Aarhus_boligpriser.xlsx --socref Sociooekonomisk_reference.xlsx --mode drive
python make_bands.py
python make_intervals.py --postcodes-drive results_postcodes_drive.csv --schools-drive results_schools_drive.csv --postcodes-walk results_postcodes.csv --schools-walk results_schools.csv
```

Driving outputs get a `_drive` suffix. Settings (price window, speeds, seeds and so on) are
constants at the top of `generate_summary_v3.py`.

## Contents

- `generate_summary_v3.py`: the pipeline; `make_bands.py`, `make_intervals.py`: figures
- `results/`, `figures/`: output from the runs reported in the report

Random choices use fixed seeds and OSM responses are cached, so the same inputs and cache give
the same output; a fresh run uses current OSM data. OSM snapshot date: 2026-12-03.
