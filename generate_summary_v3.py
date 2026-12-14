import argparse
from datetime import datetime
import difflib
import hashlib
import json
import os
import re
import time

import numpy as np
import pandas as pd
import requests


WINDOW_QUARTERS = 8      # average price over the latest N quarters
MIN_QUARTERS = 4         
SAMPLES_PER_AREA = 30    # random OSM addresses per postal-code area
MAX_DIST_M = 25_000      # pandana search radius; farther = "unreachable"
MIN_GOOD_SCHOOLS = 5     # fewer 'good' schools than this = fragile good-school results
NAME_MATCH_CUTOFF = 0.70 # school name similarity (0-1) for OSM matching
NETWORK_PAD_DEG = 0.04   # extra degrees around the study area for the network
                         # and hospital search (so hospitals just outside count)
SEED = 42
N_BOOT = 5000
WALK_KMH = 5.0           # assumed walking speed (km/h) for walking travel time
DRIVE_KMH = {            # free-flow driving speed (km/h) by OSM highway class,
    "motorway": 100, "motorway_link": 60, "trunk": 70, "trunk_link": 50,   
    "primary": 50, "primary_link": 40, "secondary": 50, "secondary_link": 40,  
    "tertiary": 50, "tertiary_link": 40, "unclassified": 50,              # numeric maxspeed
    "residential": 40, "living_street": 15, "service": 20, "road": 40}
DRIVE_DEFAULT_KMH = 40
MAX_TIME_S = {"walk": 18_000, "drive": 3_600}   # search cap on travel time (5 h / 1 h)
MODE_WORD = {"walk": "Walking", "drive": "Driving"}
CACHE_DIR = "cache_v3"

# Study areas. bbox = (south, west, north, east) in WGS84.
# "kom" = municipality codes whose schools in Soc_ref belong to the area.
CITIES = {
    "Copenhagen+Frederiksberg": {
        "bbox": (55.605, 12.440, 55.735, 12.680),
        "kom": ["101", "147"],
        "centre": (55.6761, 12.5683), "centre_name": "Rådhuspladsen",
        "bm011_hint": "Kbh",  # used to pick the right BM011 file if several
    },
    "Aarhus": {
        "bbox": (56.100, 10.100, 56.230, 10.280),
        "kom": ["751"],
        "centre": (56.1572, 10.2107), "centre_name": "Store Torv",
        "bm011_hint": "Århus",
    },
}

# Hospital filter. Keep OSM amenity=hospital objects whose name (lowercase)
# matches INCLUDE and does not match EXCLUDE. 
# Dropped items are printed so one can check them by eye.
HOSP_INCLUDE = r"hospital|sygehus|rigshospitalet"
HOSP_EXCLUDE = (r"psykiatri|psykiatrisk|hospice|klinik|privat|rehabilit|"
                r"plejehjem|ambulatori|tand|dental|dyre|veterin|distrikt|"
                r"genoptræning|behandlingscent|lægehus|sundhedshus|skadeklinik")

# Facility sets (three separate measures):
#  acute   = hospitals (HOSP_INCLUDE/EXCLUDE above)  -> main measure
#  outpt   = acute + PUBLIC non-psychiatric outpatient sites (clinic/outpatient
#            tags run by a Region/hospital); private operators excluded
#  psych   = PUBLIC psychiatric centres/hospitals on their own
PSYCH_RX = r"psykiatri|psykiatrisk"
PRIVATE_RX = r"privat|aleris|capio|anicura|\ba/s\b|\baps\b|dyre|veterin|tand|dental"
PUBLIC_OP_RX = r"region|hospital|sygehus"
SETS = {"acute": "Acute/emergency hospitals",
        "outpt": "Hospitals incl. public outpatient (excl. psychiatry)",
        "psych": "Public psychiatric centres"}

OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
HEADERS = {"User-Agent": "ITU-thesis-accessibility-poc/3.0 (student project)",
           "Accept": "application/json"}

def overpass(query, timeout=240, tries=2):
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = hashlib.md5(query.encode()).hexdigest()
    path = os.path.join(CACHE_DIR, f"op_{key}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    last = None
    for _ in range(tries):
        for url in OVERPASS_MIRRORS:
            try:
                r = requests.post(url, data={"data": query}, headers=HEADERS,
                                  timeout=timeout)
                r.raise_for_status()
                data = r.json()
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                return data
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"    overpass {url} failed: {e}")
                time.sleep(10)
    raise RuntimeError(f"All Overpass mirrors failed: {last}")


def _centre(el):
    if el["type"] == "node":
        return el["lat"], el["lon"]
    c = el.get("center")
    return (c["lat"], c["lon"]) if c else (None, None)


def parse_bm011(path):
    """Long table: category, area, quarter, price (DKK/m2). '..' and 0 -> NaN."""
    raw = pd.read_excel(path, header=None)
    quarters = raw.iloc[2, 3:].astype(str).tolist()
    body = raw.iloc[3:].copy()
    body[1] = body[1].ffill()
    body = body[body[2].notna()]
    recs = []
    for _, row in body.iterrows():
        vals = pd.to_numeric(row.iloc[3:3 + len(quarters)], errors="coerce")
        vals = vals.where(vals > 0)
        for q, v in zip(quarters, vals):
            #one price per postal-code area
            recs.append((str(row[1]).strip(), str(row[2]).strip(), q, v))
    return pd.DataFrame(recs, columns=["category", "area", "quarter", "price"])


def area_prices(long_df, category, window, min_q):
    """Mean of the latest `window` quarters; needs >= min_q quarters with data."""
    d = long_df[long_df.category == category]
    qs = sorted(d.quarter.unique())[-window:]
    d = d[d.quarter.isin(qs)]
    g = d.groupby("area").price.agg(price="mean", n_q="count").reset_index()
    g["window"] = f"{qs[0]}..{qs[-1]}"
    g["ok"] = g.n_q >= min_q
    return g


def area_range(label):
    """'1000-1499 Kbh.K.' -> (1000,1499); '2100 København Ø' -> (2100,2100)."""
    m = re.match(r"\s*(\d{4})(?:\s*-\s*(\d{4}))?", label)
    if not m:
        return None
    lo = int(m.group(1))
    return lo, int(m.group(2) or lo)


def fetch_hospitals(bbox):
    s, w, n, e = bbox
    q = (f'[out:json][timeout:180];('
         f'nwr["amenity"~"^(hospital|clinic)$"]({s},{w},{n},{e});'
         f'nwr["healthcare"~"^(hospital|outpatient|psychotherapist|centre)$"]({s},{w},{n},{e});'
         ");out center tags;")
    out = []
    for el in overpass(q)["elements"]:
        lat, lon = _centre(el)
        if lat is None:
            continue
        t = el.get("tags", {})
        out.append({"name": t.get("name", "(unnamed)"), "lat": lat, "lon": lon,
                    "emergency": t.get("emergency", ""), "tags": t})
    return out


def filter_hospitals(hosps, emergency_only=False):
    keep, drop = [], []
    for h in hosps:
        nm = h["name"].lower()
        if emergency_only:
            ok = h["emergency"] == "yes"
        else:
            ok = (re.search(HOSP_INCLUDE, nm) is not None
                  and re.search(HOSP_EXCLUDE, nm) is None)
        (keep if ok else drop).append(h)
    # merge duplicates (same name within ~300 m, e.g. node + building way)
    merged = []
    for h in keep:
        if not any(h["name"] == m["name"]
                   and abs(h["lat"] - m["lat"]) < 0.003
                   and abs(h["lon"] - m["lon"]) < 0.005 for m in merged):
            merged.append(h)
    return merged, drop


def _dedupe(items):
    merged = []
    for h in items:
        if not any(h["name"] == m["name"] and abs(h["lat"] - m["lat"]) < 0.003
                   and abs(h["lon"] - m["lon"]) < 0.005 for m in merged):
            merged.append(h)
    return merged


def classify_facilities(raw, emergency_only=False):
    """Split OSM objects into the three sets. Returns ({set: [items]}, dropped)."""
    acute, _ = filter_hospitals([h for h in raw
                                 if h["tags"].get("amenity") == "hospital"
                                 or h["tags"].get("healthcare") == "hospital"],
                                emergency_only)
    outpt, psych, used = list(acute), [], {id(h) for h in acute}
    for h in raw:
        t, nm = h["tags"], h["name"].lower()
        op = (t.get("operator", "") + " " + t.get("operator:type", "")).lower()
        private = (re.search(PRIVATE_RX, nm + " " + op) is not None
                   or t.get("operator:type") == "private")
        public = (re.search(PUBLIC_OP_RX, nm + " " + op) is not None
                  or t.get("operator:type") == "public")
        if private or h["name"] == "(unnamed)":
            continue
        if re.search(PSYCH_RX, nm) and "social" not in nm:
            psych.append(h)
            used.add(id(h))
        elif (id(h) not in used and "psyk" not in nm
              and (re.search(r"ambulatori", nm)
                   or (public and (t.get("healthcare") == "outpatient"
                                   or t.get("amenity") == "clinic")))):
            outpt.append(h)
            used.add(id(h))
    sets = {"acute": _dedupe(acute), "outpt": _dedupe(outpt),
            "psych": _dedupe(psych)}
    dropped = [h for h in raw if id(h) not in used]
    return sets, dropped


def fetch_postcode_points(bbox, ranges):
    """OSM address objects whose addr:postcode lies in any of `ranges`."""
    codes = sorted({c for lo, hi in ranges for c in range(lo, hi + 1)})
    rx = "^(" + "|".join(str(c) for c in codes) + ")$"
    s, w, n, e = bbox
    q = (f'[out:json][timeout:240];(nwr["addr:postcode"~"{rx}"]["addr:housenumber"]'
         f"({s},{w},{n},{e}););out center tags;")
    pts = []
    for el in overpass(q, timeout=300)["elements"]:
        lat, lon = _centre(el)
        tg = el.get("tags", {})
        pc = tg.get("addr:postcode", "")
        if lat is not None and pc.isdigit():
            pts.append({"postcode": int(pc), "lat": lat, "lon": lon,
                        "street": tg.get("addr:street", ""),
                        "housenumber": tg.get("addr:housenumber", "")})
    return pd.DataFrame(pts)


def fetch_schools(bbox):
    s, w, n, e = bbox
    q = (f'[out:json][timeout:180];(nwr["amenity"="school"]({s},{w},{n},{e}););'
         "out center tags;")
    out = []
    for el in overpass(q)["elements"]:
        lat, lon = _centre(el)
        nm = el.get("tags", {}).get("name")
        if lat is not None and nm:
            out.append({"name": nm, "lat": lat, "lon": lon})
    return out


def edge_seconds(edges, mode):
    """Travel time (s) per edge: walking = distance / WALK_KMH; driving = distance /
    speed, where speed = numeric OSM maxspeed if present, else a default by road class.
    No traffic, junction delays or one-way rules (the network is undirected)."""
    if mode == "walk":
        return edges["distance"] / (WALK_KMH / 3.6)
    hw = (edges["highway"].astype(str).str.split(";").str[0]
          if "highway" in edges else pd.Series("", index=edges.index))
    kmh = hw.map(DRIVE_KMH).fillna(DRIVE_DEFAULT_KMH).astype(float)
    if "maxspeed" in edges:
        ms = pd.to_numeric(edges["maxspeed"].astype(str).str.extract(r"(\d+)")[0],
                           errors="coerce")
        kmh = ms.where(ms.between(5, 130), kmh)
    return edges["distance"] / (kmh / 3.6)


def load_network(bbox, pad, mode="walk"):
    """Street network from OSM (osmnet/pandana) with two edge weights: 'distance'
    (m) and 'time' (s). mode = 'walk' or 'drive'. Needs Overpass access."""
    import osmnet.load as osmnet_load
    from pandana import Network

    def patched(data, pause_duration=None, timeout=180, error_pause_duration=None):
        # same mirrors/retries/cache as the other queries; non-JSON replies
        # (busy/error pages) count as failures and trigger a retry
        return overpass(data["data"], timeout=max(timeout, 300), tries=4)

    osmnet_load.overpass_request = patched
    sth, w, n, e = bbox
    nodes, edges = osmnet_load.network_from_bbox(
        lat_min=sth - pad, lat_max=n + pad, lng_min=w - pad, lng_max=e + pad,
        network_type=mode)
    wts = pd.DataFrame({"distance": edges["distance"].to_numpy(dtype=float),
                        "time": edge_seconds(edges, mode).to_numpy(dtype=float)})
    return Network(nodes["x"], nodes["y"], edges["from"].reset_index(drop=True),
                   edges["to"].reset_index(drop=True), wts)


def nearest_costs(net, facilities, lats, lons, mode="walk"):
    """Network distance (m) and travel time (s) from each point to its nearest
    facility (nearest by distance and by time respectively). NaN if beyond the
    search cap or not connected."""
    xs = pd.Series([h["lon"] for h in facilities])
    ys = pd.Series([h["lat"] for h in facilities])
    nodes = net.get_node_ids(pd.Series(lons), pd.Series(lats)).to_numpy()
    out = {}
    for imp, cap in (("distance", MAX_DIST_M), ("time", MAX_TIME_S[mode])):
        if imp not in net.impedance_names:
            out[imp] = None
            continue
        net.set_pois(category="fac", maxdist=cap, maxitems=1, x_col=xs, y_col=ys)
        near = net.nearest_pois(distance=cap, category="fac", num_pois=1, imp_name=imp)
        v = near.loc[nodes].iloc[:, 0].to_numpy(dtype=float).copy()
        v[v >= cap] = np.nan
        out[imp] = v
    d = out["distance"]
    t = out["time"] if out["time"] is not None else d / (WALK_KMH / 3.6)
    return d, t


def norm_name(s):
    s = s.lower()
    s = re.sub(r"[^a-zæøåé0-9 ]", " ", s)
    # drop "skole"/"skolen" as a word AND as a suffix ("solbjergskolen" -> "solbjerg")
    s = re.sub(r"(skolen|skole|school|afdeling|afd)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match_schools(soc, osm_schools):
    """One-to-one fuzzy matching: every OSM object can match at most one
    Soc_ref school (best scores assigned first). Returns (matched_df, unmatched)."""
    onames = [(norm_name(o["name"]), o) for o in osm_schools]
    pairs = []
    for i, r in enumerate(soc.itertuples()):
        t = norm_name(r.skole)
        for j, (nm, _) in enumerate(onames):
            if not t or not nm:
                continue
            sc = difflib.SequenceMatcher(None, t, nm).ratio()
            if t == nm:
                sc = 1.0
            elif t in nm or nm in t:
                sc = max(sc, 0.9)
            pairs.append((sc, i, j))
    pairs.sort(reverse=True)
    used_i, used_j, best = set(), set(), {}
    for sc, i, j in pairs:
        if sc < NAME_MATCH_CUTOFF:
            break
        if i in used_i or j in used_j:
            continue
        used_i.add(i); used_j.add(j); best[i] = (sc, j)
    rows, miss = [], []
    soc = soc.reset_index(drop=True)
    for i, r in soc.iterrows():
        if i in best:
            sc, j = best[i]
            o = onames[j][1]
            rows.append({**r.to_dict(), "osm_name": o["name"], "lat": o["lat"],
                         "lon": o["lon"], "match": round(sc, 2)})
        else:
            top = max((p[0] for p in pairs if p[1] == i), default=0.0)
            miss.append(f"{r.skole} (best score {top:.2f})")
    return pd.DataFrame(rows), miss


def load_socref(path):
    s = pd.read_excel(path, sheet_name="3-årig - Samlet gennemsnit", header=11)
    s.columns = ["nr", "skole", "fag", "disc", "kat", "kar3", "soc3",
                 "forskel3", "sig"]
    s["nr"] = s.nr.astype(str).str.strip()
    s["kom"] = s.nr.str[:3]
    s["soc3"] = pd.to_numeric(s.soc3, errors="coerce")
    return s.dropna(subset=["soc3"])


def spearman_boot(x, y, n_boot=N_BOOT, seed=SEED):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 4:
        return dict(n=n, rho=np.nan, p=np.nan, lo=np.nan, hi=np.nan)
    rho, p = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(set(x[i])) < 2 or len(set(y[i])) < 2:
            continue
        bs.append(spearmanr(x[i], y[i])[0])
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    return dict(n=n, rho=rho, p=p, lo=lo, hi=hi)


def partial_spearman_boot(x, y, z, n_boot=N_BOOT, seed=SEED):
    """Spearman correlation of x and y after removing the rank-linear effect of z
    (partial rank correlation) with a bootstrap 95% CI."""
    from scipy.stats import rankdata
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    ok = ~(np.isnan(x) | np.isnan(y) | np.isnan(z))
    x, y, z = x[ok], y[ok], z[ok]
    n = len(x)

    def pr(a, b, c):
        ra, rb, rc = rankdata(a), rankdata(b), rankdata(c)
        def res(u, v):
            v0 = v - v.mean()
            u0 = u - u.mean()
            return u0 if not v0.any() else u0 - (u0 @ v0) / (v0 @ v0) * v0
        ea, eb = res(ra, rc), res(rb, rc)
        if ea.std() == 0 or eb.std() == 0:
            return np.nan
        return float(np.corrcoef(ea, eb)[0, 1])

    if n < 5:
        return dict(n=n, rho=np.nan, lo=np.nan, hi=np.nan)
    rho = pr(x, y, z)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        r = pr(x[i], y[i], z[i])
        if np.isfinite(r):
            bs.append(r)
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    return dict(n=n, rho=rho, lo=lo, hi=hi)


def haversine_km(lat, lon, lat0, lon0):
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    la0, lo0 = np.radians(lat0), np.radians(lon0)
    a = np.sin((lat - la0) / 2) ** 2 + np.cos(lat) * np.cos(la0) * np.sin((lon - lo0) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def cell(st):
    if not np.isfinite(st.get("rho", np.nan)):
        return "-"
    star = "*" if (st["lo"] > 0 or st["hi"] < 0) else ""
    return f"{st['rho']:+.2f} [{st['lo']:+.2f},{st['hi']:+.2f}]{star}"


def fmt_stat(label, st):
    if st["n"] < 4:
        return f"  {label:34s} n={st['n']:3d}  too few points"
    return (f"  {label:34s} n={st['n']:3d}  rho={st['rho']:+.2f}  "
            f"95% CI [{st['lo']:+.2f}, {st['hi']:+.2f}]  p={st['p']:.3f}")


def run(args, fetch=None):
    mode = getattr(args, "mode", "walk")
    metric = getattr(args, "metric", "time")
    sfx = "" if mode == "walk" else f"_{mode}"    
    MW = MODE_WORD[mode]
    fetch = fetch or dict(hospitals=fetch_hospitals,
                          postcodes=fetch_postcode_points,
                          schools=fetch_schools,
                          network=lambda bbox, pad: load_network(bbox, pad, mode))
    rng = np.random.default_rng(SEED)
    warnings = []
    L = []  
    D = []  
    L += ["=" * 74,
          f"ACCESSIBILITY POC v3 - {mode} {'travel time' if metric == 'time' else 'distance'} to nearest hospital vs. proxies",
          "=" * 74,
          "Claims are about AREAS (postal-code areas, school catchments), not people.",
          ""]

    # ---- BM011 --------------------------------------------------------
    cat = {"flat": "Owner-occupied flat", "house": "Detached/terraced house"}[args.type]
    long_all = pd.concat([parse_bm011(p) for p in args.bm011], ignore_index=True)
    prices = area_prices(long_all, cat, WINDOW_QUARTERS, MIN_QUARTERS)
    D += [f"Housing price: BM011, category '{cat}', mean of latest "
          f"{WINDOW_QUARTERS} quarters ({prices.window.iloc[0]}), "
          f"min {MIN_QUARTERS} quarters with data.", ""]
    dropped = prices[~prices.ok]
    if len(dropped):
        warnings.append("Postal areas dropped (too few quarters with sales): "
                        + ", ".join(f"{a} ({n}q)" for a, n in zip(dropped.area, dropped.n_q)))
    prices = prices[prices.ok].copy()
    prices["rng"] = prices.area.map(area_range)

    soc_all = load_socref(args.socref)
    pc_rows, sc_rows, addr_rows = [], [], []
    site_counts, school_totals = {}, {}
    fac_by_city = {}
    good_counts = {}

    for city, cfg in CITIES.items():
        D += ["-" * 74, city, "-" * 74]
        start_addr = len(addr_rows)
        bbox = cfg["bbox"]
        pad = NETWORK_PAD_DEG
        big = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)

        print(f"[{city}] hospitals...")
        raw_h = fetch["hospitals"](big)
        fsets, dropped_h = classify_facilities(raw_h, args.emergency_only)
        for key, label in SETS.items():
            D.append(f"{label} - kept ({len(fsets[key])}):")
            D += [f"  + {h['name']}  ({h['lat']:.4f}, {h['lon']:.4f})"
                  for h in fsets[key]]
        if args.extra_facilities:
            ex = pd.read_csv(args.extra_facilities)
            for _, x in ex.iterrows():
                nm_x = str(x["name"]).strip()
                if pd.isna(x.get("lat")) or pd.isna(x.get("lon")):
                    # no coordinates: look the name up among the OSM objects
                    hit = [h for h in raw_h if nm_x.lower() in h["name"].lower()]
                    if not hit:
                        continue          # belongs to the other city / not in OSM
                    lat, lon = hit[0]["lat"], hit[0]["lon"]
                else:
                    lat, lon = float(x.lat), float(x.lon)
                if not (big[0] <= lat <= big[2] and big[1] <= lon <= big[3]):
                    continue
                item = {"name": nm_x + " [manual]", "lat": lat, "lon": lon,
                        "emergency": "", "tags": {}}
                kind = str(x["set"]).strip()
                if kind == "acute":
                    fsets["acute"].append(item)
                    fsets["outpt"].append(item)
                elif kind in fsets:
                    fsets[kind].append(item)
            D.append(f"(manual facilities from {args.extra_facilities} added)")
        for key, label in SETS.items():
            warn = ("   <-- WARNING: fewer than 3 sites, treat this measure as "
                    "unreliable (check OSM coverage)") if len(fsets[key]) < 3 else ""
            D.append(f"FINAL {label}: {len(fsets[key])} sites{warn}")
        site_counts[city] = {k: len(v) for k, v in fsets.items()}
        fac_by_city[city] = fsets
        for key, label in SETS.items():
            if len(fsets[key]) < 3:
                warnings.append(f"{city}: {label} has only {len(fsets[key])} site(s) in OSM "
                                "- this measure is unreliable there.")
        D.append(f"Objects in none of the sets ({len(dropped_h)}) - check this list:")
        D += [f"  - {h['name']}" for h in dropped_h[:60]]
        if not fsets["acute"]:
            D += ["No acute hospitals found - widen bbox / relax filter.", ""]
            continue

        print(f"[{city}] street network (slow the first time)...")
        net = fetch["network"](bbox, pad)

        ranges = [r for r in prices.rng if r]
        print(f"[{city}] postal-code address points...")
        pts = fetch["postcodes"](bbox, ranges)
        D.append("")
        D.append(f"A) Postal-code areas (address points found: {len(pts)})")
        for _, pr in prices.iterrows():
            lo, hi = pr.rng
            p = pts[(pts.postcode >= lo) & (pts.postcode <= hi)] if len(pts) else pts
            if len(p) == 0:
                continue  # area belongs to the other city (or no OSM addresses)
            n_all = len(p)
            if n_all > SAMPLES_PER_AREA:
                p = p.iloc[rng.choice(n_all, SAMPLES_PER_AREA, replace=False)]
            row = dict(city=city, area=pr.area, price_m2=pr.price,
                       quarters=int(pr.n_q), addr_found=n_all, addr_used=len(p))
            addr = p[[c for c in ["postcode", "street", "housenumber", "lat", "lon"]
                      if c in p]].copy()
            addr["city"], addr["area"], addr["price_m2"] = city, pr.area, pr.price
            for key, tag in [("acute", ""), ("outpt", "_out"), ("psych", "_psy")]:
                if not fsets[key]:
                    row[f"dist_median{tag}_m"] = np.nan
                    row[f"time_median{tag}_min"] = np.nan
                    addr[f"dist{tag}_m"] = np.nan
                    addr[f"time{tag}_min"] = np.nan
                    continue
                d, t = nearest_costs(net, fsets[key], p.lat.values, p.lon.values, mode)
                t = t / 60.0
                addr[f"dist{tag}_m"] = d
                addr[f"time{tag}_min"] = t
                ok = ~np.isnan(d)
                if key == "acute" and ok.any():
                    row["dist_p25_m"], row["dist_p75_m"] = np.nanpercentile(d, [25, 75])
                    row["time_p25_min"], row["time_p75_min"] = np.nanpercentile(t, [25, 75])
                row[f"dist_median{tag}_m"] = np.nanmedian(d) if ok.any() else np.nan
                row[f"time_median{tag}_min"] = np.nanmedian(t) if ok.any() else np.nan
                row[f"unreachable{tag}"] = int((~ok).sum())
            pc_rows.append(row)
            addr_rows.append(addr)

        print(f"[{city}] schools...")
        soc = soc_all[soc_all.kom.isin(cfg["kom"])]
        school_totals[city] = len(soc)
        osm_sch = fetch["schools"](bbox)
        matched, miss = match_schools(soc, osm_sch)
        D.append("")
        D.append(f"B) Schools: {len(soc)} in Soc_ref, {len(matched)} matched to an "
                 f"OSM school inside the study area, {len(miss)} not matched")
        if miss:
            D.append("  Not matched (outside the bbox or name differs in OSM - "
                     "check manually, add coordinates by hand if wanted):")
            D += [f"   * {m}" for m in miss]
        if len(matched):
            for key, col, tcol in [("acute", "dist_m", "time_min"),
                                   ("outpt", "dist_out_m", "time_out_min"),
                                   ("psych", "dist_psy_m", "time_psy_min")]:
                if fsets[key]:
                    d, t = nearest_costs(net, fsets[key], matched.lat.values,
                                         matched.lon.values, mode)
                    matched[col], matched[tcol] = d, t / 60.0
                else:
                    matched[col] = matched[tcol] = np.nan
            matched["city"] = city
            sc_rows.append(matched)

        if len(addr_rows) > start_addr:
            ca = pd.concat(addr_rows[start_addr:], ignore_index=True)
            ca["centre_km"] = haversine_km(ca.lat.values, ca.lon.values, *cfg["centre"])
            for key in ("any", "grades", "value"):
                ca[f"dist_sch_{key}_m"] = np.nan
                ca[f"time_sch_{key}_min"] = np.nan
            if len(matched):
                m = matched.copy()
                m["kar3"] = pd.to_numeric(m.kar3, errors="coerce")
                m["forskel3"] = pd.to_numeric(m.forskel3, errors="coerce")
                q75 = m.kar3.quantile(0.75)
                sets = {"any": m,
                        "grades": m[m.kar3 >= q75],
                        "value": m[(m.sig.astype(str).str.strip() == "Ja") & (m.forskel3 > 0)]}
                D.append("")
                D.append(f"C) Good-school sets (matched schools only; grades = kar3 >= {q75:.1f}, "
                         "the city's top quarter; value = significantly better than expected)")
                for key, sm in sets.items():
                    good_counts.setdefault(city, {})[key] = len(sm)
                    D.append(f"   {key}: {len(sm)} schools"
                             + (": " + ", ".join(sm.skole.astype(str).tolist()) if key != "any" else ""))
                    if len(sm) < 3:
                        warnings.append(f"{city}: only {len(sm)} matched school(s) in the "
                                        f"'{key}' set - good-school access not computed.")
                        continue
                    if key != "any" and len(sm) < MIN_GOOD_SCHOOLS:
                        warnings.append(f"{city}: only {len(sm)} matched schools in the good-school "
                                        f"set '{key}' - its good-school results depend on a few "
                                        "locations and are fragile.")
                    d_, t_ = nearest_costs(net, sm.to_dict("records"), ca.lat.values,
                                           ca.lon.values, mode)
                    ca[f"dist_sch_{key}_m"], ca[f"time_sch_{key}_min"] = d_, t_ / 60.0
            addr_rows[start_addr:] = [ca]
        D.append("")

    pc = pd.DataFrame(pc_rows)
    sc = pd.concat(sc_rows, ignore_index=True) if sc_rows else pd.DataFrame()
    pc.to_csv(f"results_postcodes{sfx}.csv", index=False, encoding="utf-8-sig")
    if addr_rows:  # every sampled address with its distances, for spot-checking on a map
        pd.concat(addr_rows, ignore_index=True).to_csv(
            f"addresses_used{sfx}.csv", index=False, encoding="utf-8-sig")
    sc.to_csv(f"results_schools{sfx}.csv", index=False, encoding="utf-8-sig")

    short = {"Copenhagen+Frederiksberg": "Cph+Frb"}
    if metric == "time":
        measures = [("acute", "acute hospitals", "time_median_min", "time_min"),
                    ("outpt", "incl. public outpatient", "time_median_out_min", "time_out_min"),
                    ("psych", "psychiatric centres", "time_median_psy_min", "time_psy_min")]
    else:
        measures = [("acute", "acute hospitals", "dist_median_m", "dist_m"),
                    ("outpt", "incl. public outpatient", "dist_median_out_m", "dist_out_m"),
                    ("psych", "psychiatric centres", "dist_median_psy_m", "dist_psy_m")]
    proxies = [("Postal codes: price/m2", pc, "price_m2", 2),
               ("Schools: Soc_ref", sc, "soc3", 3)]
    results, detail = [], []
    for ptitle, df, xcol, ci in proxies:
        for mkey, mlabel, pcol, scol in measures:
            ycol = pcol if df is pc else scol
            row_res = {}
            cities = list(df.city.unique()) if len(df) else []
            for city in cities:
                sub = df[df.city == city]
                st = spearman_boot(sub[xcol], sub[ycol]) if ycol in sub else dict(n=0, rho=np.nan, p=np.nan, lo=np.nan, hi=np.nan)
                why = []
                if site_counts.get(city, {}).get(mkey, 0) < 3:
                    why.append(f"{site_counts.get(city, {}).get(mkey, 0)} site(s)")
                if st["n"] < 10:
                    why.append(f"n={st['n']}")
                same = False
                if mkey != "acute" and ycol in sub:
                    acute_col = pcol if df is pc else scol
                    base = {"outpt": None, "psych": None}
                    a = sub[measures[0][2] if df is pc else measures[0][3]]
                    same = bool(np.allclose(a.to_numpy(float), sub[ycol].to_numpy(float),
                                            equal_nan=True))
                row_res[city] = dict(st=st, why=why, same=same)
                detail.append(fmt_stat(f"{ptitle} -> {mlabel} | {short.get(city, city)}", st))
            if len(cities) > 1:
                tmp = df.copy()
                tmp["pr"] = tmp.groupby("city")[xcol].rank(pct=True)
                st = spearman_boot(tmp["pr"], tmp[ycol])
                row_res["Both"] = dict(st=st, why=[f"a city is unreliable"] if any(
                    row_res[c]["why"] for c in cities) else [],
                    same=all(row_res[c]["same"] for c in cities))
                detail.append(fmt_stat(f"{ptitle} -> {mlabel} | Both (percentile)", st))
            results.append(dict(proxy=ptitle, mkey=mkey, mlabel=mlabel, scopes=row_res))
            # identical-to-acute notes
            for c in cities:
                if row_res[c]["same"]:
                    note = (f"{short.get(c, c)}: '{mlabel}' gives exactly the same distances "
                            f"as acute hospitals for {ptitle.split(':')[0].lower()} "
                            "(no separate sites found) - do not count it as an extra result.")
                    if note not in warnings:
                        warnings.append(note)

    n_tests = sum(1 for r in results for v in r["scopes"].values() if np.isfinite(v["st"]["rho"]))
    sig = [(r, k, v) for r in results for k, v in r["scopes"].items()
           if np.isfinite(v["st"]["rho"]) and (v["st"]["lo"] > 0 or v["st"]["hi"] < 0)]
    S = ["=" * 74, "SUMMARY", "=" * 74,
         f"Run: {datetime.now():%Y-%m-%d %H:%M}.  Flat/house: '{cat}', price = mean of "
         f"latest {WINDOW_QUARTERS} quarters ({prices.window.iloc[0]}).",
         f"Mode: {mode}; measure: " + (
             f"travel time in minutes ({'walking at ' + str(WALK_KMH) + ' km/h' if mode == 'walk' else 'free-flow driving speeds from OSM maxspeed/road class, no traffic'})"
             if metric == "time" else f"network distance; cap {MAX_DIST_M/1000:.0f} km")
         + f"; postal codes = median of {SAMPLES_PER_AREA} random OSM addresses.", ""]
    S.append("Data coverage:")
    for city in CITIES:
        sc_c = sc[sc.city == city] if len(sc) else sc
        n_pc = int((pc.city == city).sum()) if len(pc) else 0
        sites = site_counts.get(city, {})
        S.append(f"  {short.get(city, city)}: {n_pc} postal-code areas, "
                 f"{len(sc_c)}/{school_totals.get(city, 0)} schools matched; sites per set: "
                 f"acute {sites.get('acute', 0)}, outpatient {sites.get('outpt', 0)}, "
                 f"psychiatric {sites.get('psych', 0)}")
    S.append("")
    S.append("Warnings:")
    S += [f"  ! {w}" for w in warnings] or ["  (none)"]
    S.append("")
    S += ["CORRELATIONS  (Spearman rho [95% bootstrap CI]; rho < 0 = poorer areas farther",
          "from care = the hypothesis; rho > 0 = richer/better-educated areas farther)",
          "  Flags:  ! unreliable (see warnings)   * CI excludes 0   = same as acute", ""]
    scope_names = ["Cph+Frb", "Aarhus", "Both"]
    col_w = 25
    S.append(f"  {'':44s}" + "".join(f"{n:{col_w}s}" for n in scope_names))
    for r in results:
        label = f"{r['proxy'].split(':')[0]} -> {r['mlabel']}"
        cells = []
        for key in ["Copenhagen+Frederiksberg", "Aarhus", "Both"]:
            v = r["scopes"].get(key)
            if not v or not np.isfinite(v["st"]["rho"]):
                cells.append("-")
                continue
            st = v["st"]
            flags = ("*" if (st["lo"] > 0 or st["hi"] < 0) else "") + \
                    ("!" if v["why"] else "") + ("=" if v["same"] else "")
            cells.append(f"{st['rho']:+.2f} [{st['lo']:+.2f},{st['hi']:+.2f}] {flags}")
        S.append(f"  {label:44s}" + "".join(f"{c:{col_w}s}" for c in cells))
    S.append("")
    S.append("Reading:")
    reliable_sig = [(r, k, v) for r, k, v in sig if not v["why"] and not v["same"]]
    if not reliable_sig:
        S.append("  No reliable result has a CI that excludes 0: no clear pattern between "
                 "area wealth/education and distance to care in this pilot.")
    for r, k, v in reliable_sig:
        direction = ("poorer areas farther from care" if v["st"]["rho"] < 0
                     else "richer/better-educated areas farther from care")
        S.append(f"  {r['proxy']} -> {r['mlabel']} ({short.get(k, k)}): "
                 f"rho={v['st']['rho']:+.2f}, {direction}.")
    for r, k, v in sig:
        if v["why"] or v["same"]:
            S.append(f"  Not interpreted: {r['proxy']} -> {r['mlabel']} ({short.get(k, k)}) "
                     f"has a CI excluding 0 but is flagged "
                     f"({'; '.join(v['why']) or 'same as acute'}).")
    S.append(f"  Multiple tests: {n_tests} correlations were computed; about "
             f"{n_tests * 0.05:.1f} would exclude 0 by chance at the 5% level, and "
             f"{len(sig)} did. Treat isolated hits with caution.")
    S.append("")

    X = []
    if addr_rows:
        aa = pd.concat(addr_rows, ignore_index=True)
        pre, suf, unit = (("time", "_min", "min") if metric == "time" else ("dist", "_m", "m"))
        sch = lambda k: f"{pre}_sch_{k}{suf}"
        base = f"{pre}{suf}"                      # acute-hospital column in the address file
        for k in ("grades", "value"):
            aa[f"extra_{k}"] = aa[sch(k)] - aa[sch("any")]
        agg = {"price_m2": "first", "centre_km": "median", base: "median"}
        for k in ("any", "grades", "value"):
            agg[sch(k)] = "median"
        for k in ("grades", "value"):
            agg[f"extra_{k}"] = "median"
        ar = aa.groupby(["city", "area"], as_index=False).agg(agg)
        ar.to_csv(f"results_areas_extra{sfx}.csv", index=False, encoding="utf-8-sig")
        cities_x = [c for c in CITIES if c in set(ar.city)]
        lw, cw = 56, 26

        def trow(label, xcol, ycol):
            cells = []
            for c in cities_x:
                sub = ar[ar.city == c]
                ok = sub[[xcol, ycol]].dropna()
                cells.append(cell(spearman_boot(ok[xcol], ok[ycol])) if len(ok) >= 4 else "-")
            return f"  {label:{lw}s}" + "".join(f"{x:{cw}s}" for x in cells)

        head = f"  {'':{lw}s}" + "".join(f"{short.get(c, c):{cw}s}" for c in cities_x)
        X += ["=" * 74, "EXTRA ANALYSES (exploratory: they come on top of the correlations above,",
              "so any single hit among them deserves the same caution)", "=" * 74, "",
              f"1) ACCESS TO GOOD SCHOOLS ({MW.lower()}, {unit}; Spearman rho vs price/m2, [95% CI], * = CI excludes 0)",
              "   Origins = the sampled addresses; targets = matched schools only (urban schools",
              "   missing in OSM are not counted). rho < 0 = wealthier areas are closer.",
              "   good (grades) = top quarter of average grades (kar3) within the city;",
              "   good (value)  = significantly better than expected given pupils' background.",
              "   'extra' = time to the nearest good school minus time to the nearest school of",
              "   any kind, which removes the effect of simply having more schools nearby.", ""]
        for c in cities_x:
            g = good_counts.get(c, {})
            fragile = [k for k in ("grades", "value") if g.get(k, 0) < MIN_GOOD_SCHOOLS]
            X.append(f"   {short.get(c, c)}: schools used - any {g.get('any', 0)}, "
                     f"good (grades) {g.get('grades', 0)}, good (value) {g.get('value', 0)}"
                     + (f"   ! fragile: fewer than {MIN_GOOD_SCHOOLS} in " + ", ".join(fragile)
                        if fragile else ""))
        X += ["", head,
              trow("Price vs nearest school (any)", "price_m2", sch("any")),
              trow("Price vs nearest good school (grades)", "price_m2", sch("grades")),
              trow("Price vs nearest good school (value)", "price_m2", sch("value")),
              trow("Price vs extra time to good school (grades)", "price_m2", "extra_grades"),
              trow("Price vs extra time to good school (value)", "price_m2", "extra_value"), ""]

        X += [f"2) CENTRE VERSUS PERIPHERY ({MW.lower()} access to the nearest acute hospital)",
              "   Distance to centre = straight-line km from each sampled address to "
              + ", ".join(f"{short.get(c, c)}: {CITIES[c]['centre_name']}" for c in cities_x)
              + "; median per area.",
              "   If the partial rho is much closer to 0 than the raw rho, the wealth-access link",
              "   is mostly explained by how far an area lies from the centre.", ""]
        X += [head, trow("Price vs distance to centre", "price_m2", "centre_km"),
              trow("Access time vs distance to centre", base, "centre_km"),
              trow("Price vs access time (raw)", "price_m2", base)]
        cells = []
        for c in cities_x:
            sub = ar[ar.city == c]
            cells.append(cell(partial_spearman_boot(sub.price_m2, sub[base], sub.centre_km)))
        X.append(f"  {'Price vs access time, controlling for centre distance':{lw}s}"
                 + "".join(f"{x:{cw}s}" for x in cells))
        X += ["", "   Median distance to centre (km): " + ", ".join(
            f"{short.get(c, c)} {ar[ar.city == c].centre_km.median():.1f}" for c in cities_x),
              "   Few areas per city (see n in the postal-code table): wide intervals are expected.", ""]

    T = ["=" * 74, "POSTAL-CODE AREAS", "=" * 74,
         f"{MW} {'travel time, minutes' if metric == 'time' else 'distance, km'} to nearest hospital "
         "(acute: median and p25-p75;",
         "outpt = incl. public outpatient; psych = psychiatric). Sorted by price.", ""]
    if len(pc):
        show = pc.sort_values(["city", "price_m2"], ascending=[True, False]).copy()
        if metric == "time":
            u, sc_ = "min", 1.0
            cols = ("time_median_min", "time_p25_min", "time_p75_min",
                    "time_median_out_min", "time_median_psy_min")
        else:
            u, sc_ = "km", 1000.0
            cols = ("dist_median_m", "dist_p25_m", "dist_p75_m",
                    "dist_median_out_m", "dist_median_psy_m")
        cm, c25, c75, co, cp = cols
        tab = pd.DataFrame({
            "city": show.city.map(lambda c: short.get(c, c)),
            "area": show.area,
            "DKK/m2": show.price_m2.round(0).astype(int),
            f"acute {u}": (show[cm] / sc_).round(1),
            "p25-p75": show.apply(lambda r: f"{r[c25]/sc_:.1f}-{r[c75]/sc_:.1f}"
                                  if np.isfinite(r.get(c25, np.nan)) else "-", axis=1),
            f"outpt {u}": (show[co] / sc_).round(1),
            f"psych {u}": (show[cp] / sc_).round(1),
        })
        T.append(tab.to_string(index=False))
    T += ["", f"Schools: see results_schools.csv ({len(sc)} rows) and diagnostics_v3.txt.",
          f"Every sampled address: addresses_used{sfx}.csv (postcode, street, coordinates, distances, times).",
          ""]
    caveats = ["CAVEATS",
               "- Realised-sales prices cover owners only (renters missing); BM011 gives no "
               "transaction counts.",
               "- Few postal-code areas (small n); some BM011 areas are grouped.",
               "- School location = OSM point; pupils may live elsewhere or attend other schools.",
               f"- {MW} is one mode; not the same as access (other modes, ambulance).",
               "- Travel times are modelled (fixed speeds, no traffic, waiting, parking or "
               "one-way rules); they are not measured journey times.",
               "- Area-level claims only (ecological fallacy); correlations are not causal.",
               ""]
    report = "\n".join(L + [""] + S + X + T + caveats)

    diag = ["DIAGNOSTICS (check these; not needed for reading the results)", ""]
    diag += D + ["", "=" * 74, "DETAILED CORRELATIONS (with p-values)", "=" * 74] + detail
    if len(sc):
        diag += ["", "=" * 74, "SCHOOLS (Soc_ref 3-year vs access measures)", "=" * 74,
                 sc.sort_values(["city", "soc3"], ascending=[True, False])[
                     ["city", "skole", "soc3", "dist_m", "dist_out_m", "dist_psy_m",
                      "time_min", "time_out_min", "time_psy_min", "match", "osm_name"]].round(1).to_string(index=False)]
    with open(f"diagnostics_v3{sfx}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(diag))
    with open(f"summary_v3{sfx}.txt", "w", encoding="utf-8") as f:
        f.write(report)
    ycol_pc, ycol_sc = measures[0][2], measures[0][3]
    ulab = (f"{MW} travel time to nearest hospital (min)" if metric == "time"
            else f"{MW} distance to nearest hospital (km)")
    div = 1.0 if metric == "time" else 1000.0
    make_plots(pc, sc, ycol_pc, ycol_sc, ulab, div, sfx)
    if addr_rows:
        make_maps(pd.concat(addr_rows, ignore_index=True), fac_by_city,
                  "time_min" if metric == "time" else "dist_m", ulab, div, sfx)
    return report, pc, sc


def make_plots(pc, sc, ycol_pc, ycol_sc, ylabel, div, sfx=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for df, xcol, ycol, xl, fn, lab in [
            (pc, "price_m2", ycol_pc, "Flat price (DKK/m2)",
             f"scatter_postcodes{sfx}.png", "area"),
            (sc, "soc3", ycol_sc, "Soc_ref (3-yr)", f"scatter_schools{sfx}.png", "skole")]:
        if not len(df) or ycol not in df:
            continue
        cities = list(df.city.unique())
        fig, axes = plt.subplots(1, len(cities), figsize=(5.5 * len(cities), 4.5),
                                 squeeze=False)
        for ax, c in zip(axes[0], cities):
            s = df[df.city == c]
            ax.scatter(s[xcol], s[ycol] / div, s=28)
            if len(s) <= 15:
                for _, r in s.iterrows():
                    ax.annotate(str(r[lab])[:14], (r[xcol], r[ycol] / div),
                                fontsize=6, xytext=(3, 3), textcoords="offset points")
            ax.set_title(c)
            ax.set_xlabel(xl)
            ax.set_ylabel(ylabel)
        fig.tight_layout()
        fig.savefig(fn, dpi=150)
        plt.close(fig)


def make_maps(addr, fac_by_city, tcol, ylabel, div, sfx=""):
    """One figure per run: top row = wealth proxy (area price) at each sampled
    address, bottom row = access measure at the same addresses; hospitals marked.
    No basemap (offline): the address points themselves outline the city."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cities = [c for c in addr.city.unique() if c in fac_by_city]
    if not cities or tcol not in addr:
        return
    fig, axes = plt.subplots(2, len(cities), figsize=(6.2 * len(cities), 10.5),
                             squeeze=False)
    for j, c in enumerate(cities):
        a = addr[addr.city == c].dropna(subset=[tcol])
        fs = fac_by_city[c]
        lat0 = a.lat.mean()
        for i, (col, cmap, title, scale) in enumerate([
                ("price_m2", "Blues", "Wealth proxy: flat price per m2 (DKK, by postal area)", 1.0),
                (tcol, "Oranges", ylabel, div)]):
            ax = axes[i][j]
            from matplotlib.colors import ListedColormap
            cm_ = ListedColormap(plt.get_cmap(cmap)(np.linspace(0.25, 1.0, 256)))  # keep light end visible
            sca = ax.scatter(a.lon, a.lat, c=a[col] / scale, cmap=cm_, s=14,
                             linewidths=0)
            cb = fig.colorbar(sca, ax=ax, shrink=0.8, pad=0.02)
            cb.set_label(title, fontsize=8)
            acute_ids = {(h["lat"], h["lon"]) for h in fs["acute"]}
            ax.scatter([h["lon"] for h in fs["acute"]], [h["lat"] for h in fs["acute"]],
                       marker="*", s=230, c="#111111", edgecolors="white",
                       linewidths=1.2, zorder=5, label="Acute hospital")
            out_only = [h for h in fs["outpt"] if (h["lat"], h["lon"]) not in acute_ids]
            if out_only:
                ax.scatter([h["lon"] for h in out_only], [h["lat"] for h in out_only],
                           marker="D", s=60, c="#111111", edgecolors="white",
                           linewidths=1.2, zorder=5, label="Public outpatient only")
            if fs["psych"]:
                ax.scatter([h["lon"] for h in fs["psych"]], [h["lat"] for h in fs["psych"]],
                           marker="^", s=80, c="#6a3d9a", edgecolors="white",
                           linewidths=1.2, zorder=5, label="Psychiatric")
            ax.set_aspect(1 / np.cos(np.radians(lat0)))
            ax.set_title(c if i == 0 else "", fontsize=11)
            ax.set_xlabel("longitude", fontsize=8)
            ax.set_ylabel("latitude", fontsize=8)
            ax.tick_params(labelsize=7)
            if i == 0 and j == 0:
                ax.legend(loc="lower left", fontsize=7, frameon=True)
    fig.tight_layout()
    fig.savefig(f"map_access{sfx}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bm011", nargs="+", required=True)
    ap.add_argument("--socref", required=True)
    ap.add_argument("--type", choices=["flat", "house"], default="flat")
    ap.add_argument("--extra-facilities", default=None,
                    help="CSV with columns name,lat,lon,set (acute|outpt|psych) "
                         "for sites missing in OSM")
    ap.add_argument("--mode", choices=["walk", "drive"], default="walk",
                    help="travel mode for the street network (default walk)")
    ap.add_argument("--metric", choices=["time", "distance"], default="time",
                    help="measure used in tables, correlations and plots (default time; "
                         "both are always saved in the CSV files)")
    ap.add_argument("--emergency-only", action="store_true",
                    help="keep only hospitals tagged emergency=yes")1
    a = ap.parse_args()
    rep, _, _ = run(a)
    print(rep)
    _s = "" if a.mode == "walk" else f"_{a.mode}"
    print(f"Saved: summary_v3{_s}.txt, diagnostics_v3{_s}.txt, results_postcodes{_s}.csv, "
          f"results_schools{_s}.csv, addresses_used{_s}.csv, scatter_*{_s}.png, "
          f"map_access{_s}.png")