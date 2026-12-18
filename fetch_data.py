"""Download CDC ILINet national data from the Delphi Epidata API (access instructions for the data used in Section 4.7).

The analysis uses the saved snapshot data/fluview_nat_201040_202620.csv, not this download: the source revises past
weeks, so a new download may differ slightly.  This script writes to a separate file and never overwrites the snapshot.
"""
import csv
import json
import urllib.request

URL = "https://api.delphi.cmu.edu/epidata/fluview/?regions=nat&epiweeks=201040-202620"
OUTFILE = "data/fluview_redownload.csv"

with urllib.request.urlopen(URL, timeout=60) as r:
    reply = json.load(r)
if reply.get("result") != 1:
    raise SystemExit(f"API error: {reply.get('message')}")
rows = reply["epidata"]
with open(OUTFILE, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "weeks written to", OUTFILE)
