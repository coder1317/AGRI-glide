import os

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

class Config:
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.getenv("AGRIGLIDE_DATA_DIR", os.path.join(ROOT, "dataset", "combined"))
    OUTPUT_DIR = os.path.join(ROOT, "artifacts")
    MODELS_DIR = os.path.join(ROOT, "artifacts", "models")
    LABEL_MAP = os.path.join(ROOT, "artifacts", "models", "label_map.json")
    CAUSE_MAP = os.path.join(ROOT, "artifacts", "models", "cause_map.json")
    SEVERITY_MAP = os.path.join(ROOT, "artifacts", "models", "severity_map.json")
    BASELINES = os.path.join(ROOT, "artifacts", "models", "baselines.json")
    KB_PATH = os.path.join(ROOT, "knowledge_base", "diseases.json")
    CHECKPOINT = os.path.join(ROOT, "artifacts", "models", "best_model.pth")
    ONNX_PATH = os.path.join(ROOT, "artifacts", "models", "agriglide.onnx")

    N_DISEASE = 61
    N_CAUSE = 5
    N_SEVERITY = 4
    CNN_OUT = 256
    FEAT_OUT = 64
    FEAT_IN = 78
    DROPOUT_CNN = 0.3
    DROPOUT_FEAT = 0.25
    DROPOUT_MERGE = 0.4

    BATCH_SIZE = 16
    NUM_WORKERS = 2
    PHASE1_EPOCHS = 15
    PHASE2_EPOCHS = 15
    EARLY_STOP_P1 = 8
    EARLY_STOP_P2 = 8
    WIDTH_MULT = 1.0
    # Classes with low recall (<0.6) get upweighted in sampling
    UPWEIGHT_CLASSES = [
        "Apple___Apple_scab","Rice___Leafsmut","Tomato___Early_blight",
        "Tomato___Late_blight","Tomato___Leaf_Mold","Tomato___Target_Spot",
        "Wheat___Aphid","Wheat___Black Rust","Wheat___Blast",
        "Wheat___Brown Rust","Wheat___Common Root Rot",
    ]
    UPWEIGHT_FACTOR = 2.0

    W_DISEASE = 1.0
    W_CAUSE = 0.4
    W_SEVERITY = 0.4
    W_SCORE = 0.2
    LABEL_SMOOTH = 0.1

    # Inference gates
    CONF_THRESHOLD = 0.45       # below this -> "unknown / not a leaf"
    LEAF_GREEN_MIN = 0.05      # min green pixel fraction to consider a leaf

    # Training
    LR_P1 = 1e-3
    LR_P2_CNN = 5e-4
    LR_P2_HEAD = 1e-4
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP = 1.0

    # Web
    HOST = "127.0.0.1"
    PORT = 8000