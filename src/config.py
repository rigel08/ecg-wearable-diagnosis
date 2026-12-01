"""Every decision that can change a result lives here, fixed before any test set was scored."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PTBXL = DATA / "ptbxl"
GEORGIA = DATA / "georgia"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
FIGS = RESULTS / "figures"
CKPT = ROOT / "checkpoints"

# ---- task -------------------------------------------------------------------------------
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]          # PTB-XL diagnostic superclasses
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 100                                                # Hz (records100)
SIG_LEN = 1000                                          # 10 s

# Official stratified folds (Wagner et al. 2020): patient-wise, 9 and 10 are the cleanest labels.
TRAIN_FOLDS = list(range(1, 9))
VAL_FOLD = 9
TEST_FOLD = 10

# ---- lead configurations (headline experiment) ------------------------------------------
# The 6/3/2-lead sets are the reduced-lead sets of the PhysioNet/CinC Challenge 2021
# (Reyna et al. 2021). Lead I alone is what a smartwatch records (wrist-to-finger).
LEAD_SETS = {
    "12": LEADS,
    "6-limb": ["I", "II", "III", "aVR", "aVL", "aVF"],
    "3": ["I", "II", "V2"],
    "2": ["I", "II"],
    "1-leadI": ["I"],
    "1-leadII": ["II"],      # some patches / chest-strap devices record a lead close to II
}
LEAD_SET_ORDER = ["12", "6-limb", "3", "2", "1-leadI", "1-leadII"]

# ---- training -----------------------------------------------------------------------------
CROP = 250              # 2.5 s random crops for training, as in the benchmark (Strodthoff 2021)
EVAL_STRIDE = 125       # test-time sliding windows of 250 samples, stride 125 -> 7 windows / record
BATCH = 128
EPOCHS = 20          # 30 was planned; cut to 20 for time on a shared 8 GB M2 (same for every run)
LR = 1e-3
WEIGHT_DECAY = 1e-2
SEEDS = [0, 1, 2]

# ---- evaluation --------------------------------------------------------------------------
N_BOOT = 1000
BOOT_SEED = 12345
THRESHOLD_RULE = "youden"   # per class, chosen on validation (fold 9) only
REFER_FRACTION = 0.10       # selective prediction: refer the least-confident 10 % (cutoff from val)
ECE_BINS = 15
AGE_BANDS = [(0, 40), (40, 60), (60, 80), (80, 200)]   # PTB-XL codes ages > 89 as 300

# Pre-declared choice of the "main" model: the architecture with the best mean *validation*
# macro AUROC over seeds. The test set is never used to pick it.
MAIN_MODEL_RULE = "best mean validation macro AUROC"

# Robustness (all synthetic, added to the raw mV signal before normalisation)
SNRS_DB = [24, 18, 12, 6, 0]
NOISE_TYPES = ["baseline_wander", "emg", "powerline"]

# Strodthoff et al. 2021 (IEEE JBHI, doi:10.1109/jbhi.2020.3022989), superdiagnostic macro AUC on
# fold 10, as listed in github.com/helme/ecg_ptbxl_benchmarking README section 4 (checked 2026-12-01).
PUBLISHED_BENCHMARK = {
    "resnet1d_wang": 0.930, "xresnet1d101": 0.928, "lstm": 0.927, "fcn_wang": 0.925,
    "inception1d": 0.921, "lstm_bidir": 0.921, "Wavelet+NN": 0.874,
}
