import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("MICRODUCK_ASSETS", ROOT / "assets")).resolve()
WALKERS = {
    "cbf": ("v8", "2fc7f8ee6acd7d0d3f66a99927b5d5a56589aeed02ec714de329b252d5ccf492"),
    "m2": ("archive", "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a"),
}
CBF = {
    "none": "Nominal",
    "moderate": "Moderate",
    "severe": "Severe",
    "delay": "Delay",
    "battery": "Battery",
    "shoves": "Shoves",
    "friction": "Friction",
}
M2 = {
    "none": "Nominal",
    "moderate": "Moderate",
    "severe": "Severe",
    "delay40": "Delay 40 ms",
    "delay": "Delay 100 ms",
    "battery66": "Battery 6.6 V",
    "battery": "Battery 6.0 V",
    "shoves20": "Shoves 2.0 N",
    "shoves": "Shoves 2.5 N",
    "friction40": "Friction 0.4",
    "friction": "Friction 0.3",
}
METHODS = ("standard", "robust")
SEEDS = range(3)
BUDGET = 25


def configure(experiment):
    folder, digest = WALKERS[experiment]
    policy = ASSETS / folder / "velstand.onnx"
    if not policy.is_file() or not (ASSETS / "bam/bam").is_dir():
        raise FileNotFoundError("Run bash experiments/report/prepare.sh first.")
    if hashlib.sha256(policy.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Incorrect walking policy for {experiment}: {policy}")
    robot = ASSETS / "robot"
    if not (robot / "src/mjlab_microduck/robot/microduck/robot_allcollisions.xml").is_file():
        raise FileNotFoundError("Missing robot XML. Run bash experiments/report/prepare.sh.")
    os.environ["MICRODUCK_RL_DIR"] = str(robot)
    os.environ["MICRODUCK_POLICY_DIR"] = str(policy.parent)
