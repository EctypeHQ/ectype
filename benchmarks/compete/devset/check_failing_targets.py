"""The --failing-targets read-out changes no field of a results line (fabricated table)."""
import json
import sys

off, on = (json.loads(open(p, encoding="utf-8").read().splitlines()[-1]) for p in sys.argv[1:3])
#: times, and the saved fingerprint's size, which moves by a few bytes with the timestamps
#: written into it (two runs without the option differ there too)
VOLATILE = {"started_at", "finished_at", "fit_s", "generate_s", "validate_s", "detect_s",
            "privacy_s", "total_s", "wall_s", "peak_rss_mb", "fingerprint_bytes"}
diff = sorted(k for k in set(off) | set(on) if k not in VOLATILE and off.get(k) != on.get(k))
print("fields that differ (times excluded):", diff or "none")
side = json.load(open(sys.argv[3], encoding="utf-8"))
print("read-out:", side["table"], len(side["targets"]), "failing targets")
sys.exit(1 if diff else 0)
