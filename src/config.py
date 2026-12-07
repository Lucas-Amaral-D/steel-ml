from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODEL = ROOT / "models" / "selecionado.joblib"
DATASET = "uciml/faulty-steel-plates"
KAGGLE_VERSION = "1"
KAGGLE_SHA256 = "315b45ecd2b7ab441335dc83efa0daed49eb97e6eee59f9612b4b7a1048aeb03"
KAGGLE = f"https://www.kaggle.com/datasets/{DATASET}"
UCI = "https://archive.ics.uci.edu/dataset/198/steel+plates+faults"
CLASSES = "Pastry Z_Scratch K_Scatch Stains Dirtiness Bumps Other_Faults".split()
FEATURES = """X_Minimum X_Maximum Y_Minimum Y_Maximum Pixels_Areas X_Perimeter
Y_Perimeter Sum_of_Luminosity Minimum_of_Luminosity Maximum_of_Luminosity
Length_of_Conveyer TypeOfSteel_A300 TypeOfSteel_A400 Steel_Plate_Thickness
Edges_Index Empty_Index Square_Index Outside_X_Index Edges_X_Index Edges_Y_Index
Outside_Global_Index LogOfAreas Log_X_Index Log_Y_Index Orientation_Index
Luminosity_Index SigmoidOfAreas""".split()
STEEL = ["TypeOfSteel_A300", "TypeOfSteel_A400"]
SEED = 42
TEST_SIZE = 0.20
OUTER = 5
INNER = 3
CANDIDATES = 12
TOLERANCE = 0.005
