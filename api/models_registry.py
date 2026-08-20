import torch
import torch.nn as nn
import numpy as np
import joblib
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

BASE = Path(__file__).parent.parent / "notebooks/models"


class MaintenanceMultiTask(nn.Module):
    def __init__(self, input_dim, n_causes, n_severities):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 256),       nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, 128),       nn.GELU()
        )
        self.head_cause    = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_causes))
        self.head_duration = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1), nn.Softplus())
        self.head_severity = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, n_severities))

    def forward(self, x):
        s = self.trunk(x)
        return {
            "cause":    self.head_cause(s),
            "duration": self.head_duration(s).squeeze(-1),
            "severity": self.head_severity(s)
        }


def load_all_models():
    encoders = joblib.load(BASE / "label_encoders.pkl")
    le_cause = encoders["cause"]
    le_sev   = encoders["severity"]
    le_bert  = joblib.load(BASE / "le_bert_cause.pkl")

    models = {}

    # ── 1. Random Forest (existant) ───────────────────────────────
    models["rf"] = {
        "clf_cause":    joblib.load(BASE / "clf_cause_v2.pkl"),
        "clf_sev":      joblib.load(BASE / "clf_severity_v2.pkl"),
        "reg_duration": joblib.load(BASE / "reg_duration_v2.pkl"),
        "type":         "sklearn"
    }

    # ── 2. DistilBERT (phase 6) ───────────────────────────────────
    bert_path = BASE / "bert_classifier"
    if bert_path.exists():
        tokenizer_bert = AutoTokenizer.from_pretrained(str(bert_path))
        model_bert     = AutoModelForSequenceClassification.from_pretrained(
            str(bert_path)
        )
        model_bert.eval()
        models["bert"] = {
            "model":     model_bert,
            "tokenizer": tokenizer_bert,
            "le":        le_bert,
            "type":      "bert"
        }
        print("[registry] BERT loaded")
    else:
        print("[registry] BERT not found — skipping")

    # ── 3. Multi-Task (phase 7) ───────────────────────────────────
    mt_path = BASE / "multitask_model.pt"
    if mt_path.exists():
        ckpt     = torch.load(str(mt_path), map_location="cpu")
        model_mt = MaintenanceMultiTask(
            ckpt["input_dim"],
            ckpt["n_causes"],
            ckpt["n_severities"]
        )
        model_mt.load_state_dict(ckpt["model_state_dict"])
        model_mt.eval()
        models["mt"] = {"model": model_mt, "type": "multitask"}
        print("[registry] MultiTask loaded")
    else:
        print("[registry] MultiTask not found — skipping")

    return models, le_cause, le_sev, le_bert