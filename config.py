"""
DataEngine global configuration.
Set GEMINI_API_KEY in a .env file or as an environment variable.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Gemini ─────────────────────────────────────────────────────────────────
GEMINI_API_KEY   = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL     = "gemini-1.5-flash"          # fast + cheap for agent loops
GEMINI_PRO_MODEL = "gemini-1.5-pro"            # for SimBuilder design passes

# ── Simulation defaults ────────────────────────────────────────────────────
DEFAULT_TICK_RATE   = 0.1          # seconds per simulation tick
DEFAULT_EPISODE_LEN = 200          # ticks per episode
DEFAULT_SCENARIOS   = 20           # episodes per job

# ── Stress / fault injection ───────────────────────────────────────────────
FAULT_RATE_DEFAULT  = 0.15         # 15 % of ticks get a stochastic fault

# ── API ─────────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
