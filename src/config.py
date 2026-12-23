"""Central configuration: paths, target, column rules, constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "flights.csv"
DATA_PROCESSED = ROOT / "data" / "processed" / "flights_clean.csv"
MODEL_SAMPLE = ROOT / "data" / "processed" / "flights_model_sample.csv"
SPLIT_PATH = ROOT / "data" / "processed" / "split_indices.csv"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "is_delayed"

# Target definition (Decision #6): the industry definition of a late arrival.
DELAY_THRESHOLD_MIN = 15

# Never use as features (leakage / post-departure / identifiers).
# Prediction moment: schedule planning, before the day of operation. Anything observed on
# the day of the flight, or derived from the outcome, is forbidden.
FORBIDDEN_COLUMNS = [
    # observed on the day, after departure
    "DEPARTURE_TIME",
    "DEPARTURE_DELAY",
    "TAXI_OUT",
    "WHEELS_OFF",
    "ELAPSED_TIME",
    "AIR_TIME",
    "WHEELS_ON",
    "TAXI_IN",
    "ARRIVAL_TIME",
    "ARRIVAL_DELAY",       # source of the target
    # outcome of the flight itself
    "CANCELLED",
    "DIVERTED",
    "CANCELLATION_REASON",
    # delay-cause decomposition: sums exactly to ARRIVAL_DELAY (verified in Phase 1)
    "AIR_SYSTEM_DELAY",
    "SECURITY_DELAY",
    "AIRLINE_DELAY",
    "LATE_AIRCRAFT_DELAY",
    "WEATHER_DELAY",
    # identifiers: aircraft assigned on the day, and a flight designator with 7,000+ values
    "TAIL_NUMBER",
    "FLIGHT_NUMBER",
]

# Columns that were debated and resolved in Setup (see docs/03_decisions_log.md).
DECIDE_COLUMNS = []
