"""Parameters of the 072/406 paper release. Paths are relative to this checkout."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "04-Output Data"
CHECKPOINTS = OUT / "checkpoints"
INPUT = ROOT / "records" / "inputs"
DATA = ROOT / "data"
WORK = Path(os.environ.get("TRUSTSEM_WORK") or (ROOT / ".work")).resolve()
ENGINE = WORK / "engine"
PROJECT = ENGINE / "algorithms" / "project"
RESEARCH = PROJECT / "research" / "condition_combinations_3017"
JOINT = RESEARCH / "training_steps" / "joint_training"
MODELS = ("Guo", "CommIN", "MSCBAM-DDPM", "TrustSem")
SNR = tuple(range(0, 25, 2))
REFERENCE_DB = 8
RETEST_DB = (0, 2, 4, 6, 8)
SEMANTIC_BANDS = (0, 7, 2)
RF_BANDS = (4, 0, 6)
SIM_PSNR = 18
CAPTURE_PSNR = 36
BUDGET = 56
CAPTURE_BUDGET = 8
LEGAL, UNKNOWN = 2560, 4096
CAPTURE_LEGAL, CAPTURE_UNKNOWN = 1254, 562
QUALITY_GRID = (16, 18, 20, 22)
RISK_GRID = (10, 20, 41, 56, 82, 123, 205)
TRAIN_SEED = 1701
DATA_SEEDS = (412188, 412189)
HARDWARE_SEED = 412187
BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 7216, 20000
RECEIVERS = tuple(range(33700, 33716))
REGISTERED_IDS, UNKNOWN_IDS, QUERIES_PER_ID = 5, 8, 32
LEGAL_PER_RX = REGISTERED_IDS * QUERIES_PER_ID
TRAIN_STEPS, ARCH_STEPS = 3800, 3500
WEIGHTS = (0.55, 0.40, 0.05)
SCALES = (0.08425626, 6.59003830, 1.00390816)
SYMBOLS, LEVELS, BAND_SIZE = 256, 3, 32
ENROLLMENT, QUERY, CANDIDATES, GDP_STEPS = 5, 1, 2, 16
STAGES = ("direct", "projection", "semantic_gdp", "rf_diffusion")
# Ordered cumulative states for the first 8 dB batch. The RF pair switches together.
CHAIN_LABELS = {
    "direct": "直接接收", "semantic_gdp": "语义扩散与 GDP 校正",
    "task_bands": "分任务小波选带", "shared_backbone": "共享骨干",
    "rf_projection_diffusion": "固定 RF 投影与受约束 RF 扩散", "task_heads": "分任务双输出头",
}
CHAIN_STAGES = tuple(CHAIN_LABELS)
CHAIN_CONTROLS = ("independent_tied_first_three", "independent_tied_selected")
ARCH = ("shared", "independent_joint_state")
DESIGN_CONTROLS = ("tied_readout", "fixed_first_three")
UNSELECTED_BANDS = (0, 1, 2)
STEMS = (
    "fig1-validation-loss",
    "fig2-joint-and-conditional",
    "fig3-image-pass",
    "fig4-rf-pass",
    "fig5-threshold-heatmap",
    "table1-system-settings",
    "table2a-reference-seed",
    "table2b-repeat-seed",
    "table2c-paired-intervals",
    "table3-module-ablation",
    "table3b-design",
    "table4-backbone-cost",
    "table5-capture-quality",
    "table6-band-swaps",
    "tableS1-capture-marginals",
    "tableS2-joint-and-conditional",
    "tableS3-branch-marginals",
)
