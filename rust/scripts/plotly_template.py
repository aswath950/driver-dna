"""Write the Plotly template the Python backend's figures carry.

Plotly embeds its whole default template ("plotly") in every figure's JSON.
The Rust backend builds its figures by hand, so it ships the same template as
a file instead of a Plotly dependency. Run this after a Plotly upgrade:

    python scripts/plotly_template.py           # rewrite the asset
    python scripts/plotly_template.py --check   # fail if it is out of date
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import plotly.graph_objects as go

ASSET = Path(__file__).resolve().parents[1] / "crates/backend/assets/plotly_template.json"


def main() -> int:
    template = json.loads(go.Figure().to_json())["layout"]["template"]
    text = json.dumps(template, separators=(",", ":"), sort_keys=True) + "\n"
    if "--check" in sys.argv:
        if ASSET.read_text() != text:
            print(f"{ASSET} is out of date: run python scripts/plotly_template.py")
            return 1
        return 0
    ASSET.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
