"""Canonical Streamlit entrypoint: explicit routes, no legacy pages discovery.

Keep this directory free of a `pages/` subdirectory. The app's existing page
registry and shared refresh behavior are executed unchanged from the root.
"""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / 'app.py'), run_name='__main__')
