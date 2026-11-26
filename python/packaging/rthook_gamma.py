# PyInstaller runtime hook: runs before main.py inside the frozen application.
import os

os.environ.setdefault("PROJ_NETWORK", "OFF")
