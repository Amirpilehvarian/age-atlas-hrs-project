from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webapp.app import create_app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True, port=8000)
