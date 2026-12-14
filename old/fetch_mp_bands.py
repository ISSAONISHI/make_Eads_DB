# -*- coding: utf-8 -*-
# DB の CSV にあるバルク（bulk_mp_id）のバンドギャップなどを Materials Project から取得する道具（plot_band_compare.py 用）
# 現在の計算の流れでは使わないので保管している。module/, config/, eads/ のどれも import しないので、このままで動く（MP_API_KEY が必要）
"""
tools/fetch_mp_bands.py -- band data of the bulk entries from the Materials
Project (added 2026-12-09, for the comparison with the adsorption energies in
tools/plot_band_compare.py).

  set MP_API_KEY=<your key>
  python tools\\fetch_mp_bands.py
  python tools\\fetch_mp_bands.py --db C:\\path\\to\\adsorption_energy_db.csv --out db\\mp_band_data.csv

The entries are the ones the pipeline used: substrate and bulk_mp_id are read
from the DB CSV (--db). For each material id the summary document is asked
for band_gap, cbm, vbm, efermi, is_gap_direct, is_metal.

  band_gap is the calculated gap of the MP electronic-structure calculation
  (a GGA-type functional; such gaps are in general smaller than measured
  ones). cbm, vbm and efermi are eigenvalues of that calculation; they are
  NOT on a common scale between materials (no vacuum or hydrogen-electrode
  alignment), so only band_gap can be compared between substrates.

Needs mp-api (as 00a; e.g. mace_env on ALLMIGHT). If mp-api is not installed
the same fields are requested over HTTPS from api.materialsproject.org with
the standard library. The API key comes from --api-key or MP_API_KEY and is
never written to a file.

Output: --out (default db/mp_band_data.csv), one row per substrate:
  substrate, material_id, formula, band_gap_eV, is_gap_direct, is_metal,
  cbm_eV, vbm_eV, efermi_eV, database_version
"""

import argparse
import csv
import json
import os
import sys
import urllib.request

FIELDS = ["material_id", "formula_pretty", "band_gap", "cbm", "vbm",
          "efermi", "is_gap_direct", "is_metal"]
API = "https://api.materialsproject.org/materials/summary/"


def ids_from_db(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        if r.get("bulk_mp_id"):
            out.setdefault(r["substrate"], r["bulk_mp_id"])
    return out


def with_mp_api(key, ids):
    from mp_api.client import MPRester
    with MPRester(key) as mpr:
        docs = mpr.materials.summary.search(material_ids=ids, fields=FIELDS)
        version = getattr(mpr, "get_database_version", lambda: "")()
    out = {}
    for d in docs:
        get = (lambda k, d=d: d.get(k)) if isinstance(d, dict) else \
            (lambda k, d=d: getattr(d, k, None))
        out[str(get("material_id"))] = {k: get(k) for k in FIELDS}
    return out, version


def with_https(key, ids):
    url = (API + "?material_ids=" + ",".join(ids) + "&_fields="
           + ",".join(FIELDS) + "&_limit=100")
    req = urllib.request.Request(url, headers={"X-API-KEY": key,
                                               "accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = json.load(r)
    out = {str(d["material_id"]): {k: d.get(k) for k in FIELDS}
           for d in body.get("data", [])}
    return out, str(body.get("meta", {}).get("db_version", ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=os.path.join("db",
                                                "adsorption_energy_db.csv"))
    p.add_argument("--out", default=os.path.join("db", "mp_band_data.csv"))
    p.add_argument("--api-key", default=None,
                   help="Materials Project API key (default: MP_API_KEY)")
    args = p.parse_args()
    key = args.api_key or os.environ.get("MP_API_KEY")
    if not key:
        sys.exit("no API key: set MP_API_KEY or pass --api-key")
    subs = ids_from_db(args.db)
    if not subs:
        sys.exit(f"no bulk_mp_id column / values in {args.db}")
    ids = sorted(set(subs.values()))
    try:
        data, version = with_mp_api(key, ids)
        how = "mp-api"
    except ImportError:
        data, version = with_https(key, ids)
        how = "https"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cols = ["substrate", "material_id", "formula", "band_gap_eV",
            "is_gap_direct", "is_metal", "cbm_eV", "vbm_eV", "efermi_eV",
            "database_version"]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for s, mid in subs.items():
            d = data.get(mid)
            if d is None:
                print(f"  {s}: {mid} was not returned")
                w.writerow([s, mid] + [""] * (len(cols) - 2))
                continue
            w.writerow([s, mid, d["formula_pretty"], d["band_gap"],
                        d["is_gap_direct"], d["is_metal"], d["cbm"],
                        d["vbm"], d["efermi"], version])
            print(f"  {s:8s} {mid:12s} band gap {d['band_gap']} eV "
                  f"(direct: {d['is_gap_direct']})")
    print(f"saved {args.out} ({how}, database version {version or '?'})")


if __name__ == "__main__":
    main()
