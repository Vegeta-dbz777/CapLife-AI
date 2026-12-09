"""Real-capacitor check of a model directory with the local copies of the public data. Usage: real_check.py MODEL_DIR"""
import sys, json
from pathlib import Path
from caplife.real_capacitor_check import build
R = Path(__file__).resolve().parents[1] / "realdata"
result = build((R / "eos2.zip").read_bytes(), (R / "pofinn.csv").read_bytes(), Path(sys.argv[1]))
for s in result["studies"]:
    print(f"{s['study']:11s} true {s['median_true_rul_h']:8.0f} h  predicted {s['median_predicted_rul_h']:8.0f} h  "
          f"rel.err {s['median_relative_error']:.2f} (trend {s['trend_median_relative_error']:.2f})  "
          f"inside {s['interval_coverage']:.2f}  before {s['share_failed_before_range']:.2f}  after {s['share_failed_after_range']:.2f}")
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
