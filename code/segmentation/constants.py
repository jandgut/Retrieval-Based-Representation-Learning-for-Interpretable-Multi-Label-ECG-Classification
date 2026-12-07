import os

# Paths of the delineator training data (LUDB/QTDB); not used by the retrieval pipeline.
_DATA_ROOT = os.environ.get("ECG_DATA_ROOT", "data")
DATA_PATH = os.path.join(_DATA_ROOT, "physionet.org/files/ludb/1.0.1/data")
QTDB_PATH = os.path.join(_DATA_ROOT, "physionet.org/files/qtdb/1.0.0")

ANNOTATION_MAPPING = {
    0: "i",
    1: "ii",
    2: "iii",
    3: "avr",
    4: "avl",
    5: "avf",
    6: "v1",
    7: "v2",
    8: "v3",
    9: "v4",
    10: "v5",
    11: "v6"
}

CLASS_MAPPING = {
    "N": 1,
    "t": 2,
    "p": 3,
    1: "N",
    2: "t",
    3: "p"
}

WINDOW_STEP = 128
WINDOW_SIZE = 1536

CLASS_COLORS = {
    0: 'gray',     # nothing
    1: 'blue',     # QRS complex
    2: 'red',      # P-wave
    3: 'orange',   # T-wave
}
