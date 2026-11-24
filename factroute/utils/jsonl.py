"""Predictions JSONL schema + IO (never bare file writes for predictions)."""
import json

PREDICTION_SCHEMA = {
    "required": {"study_id": str, "prediction": str, "reference": str},
    "optional": {"n_images": int, "method": str, "dataset": str, "split": str},
}


def validate_prediction(rec):
    for k, t in PREDICTION_SCHEMA["required"].items():
        if k not in rec:
            raise ValueError(f"prediction missing required field '{k}'")
        if not isinstance(rec[k], t):
            raise ValueError(f"prediction field '{k}' must be {t.__name__}")
    for k, t in PREDICTION_SCHEMA["optional"].items():
        if k in rec and not isinstance(rec[k], t):
            raise ValueError(f"prediction field '{k}' must be {t.__name__}")


def write_predictions(path, records):
    with open(path, "w") as f:
        for rec in records:
            validate_prediction(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_predictions(path):
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                validate_prediction(rec)
                out.append(rec)
    return out
