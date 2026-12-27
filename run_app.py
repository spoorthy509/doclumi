"""Convenience launcher for the doclumi Streamlit interface."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    app_file = Path(__file__).resolve().parent / "app" / "ui" / "streamlit_app.py"
    raise SystemExit(
        subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_file)])
    )
