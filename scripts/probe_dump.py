"""One-off: load live data read-only, tar data_raw + state, encrypt to review_pubkey.pem."""
import base64, io, json, os, sys, tarfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import yaml
from data.loader import load
from optimize.journal import encrypt_report
cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
snap = load(cfg)
from data.sleeper import SleeperClient
from data import news as nw
SleeperClient(cfg["cache_dir"]).get(nw.URL, "espn/injuries.json", max_age_h=0)
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    for d in ("data_raw", "state"):
        if os.path.isdir(d):
            t.add(d)
rep = dict(now=snap.now.isoformat(), failures=snap.failures, meta=snap.matchup_meta, tar=base64.b64encode(buf.getvalue()).decode())
Path("probe.enc").write_bytes(encrypt_report(rep, Path("review_pubkey.pem").read_bytes()))
print("probe bytes", os.path.getsize("probe.enc"))
