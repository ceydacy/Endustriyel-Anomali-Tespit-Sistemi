"""Kaydedilmiş modeli eğitim yapmadan yükleyen bağımsız tahmin modülü."""
import argparse
import json
import math
import os
import sys
from pathlib import Path
from collections.abc import Mapping
from numbers import Real

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

ROOT = Path(__file__).resolve().parent


class InputError(ValueError):
    """Kullanıcıdan gelen geçersiz sensör girdisi."""


def validate_sensors(record, features):
    if not isinstance(record, Mapping):
        raise InputError("Girdi bir JSON nesnesi olmalıdır.")
    values = []
    for name in features:
        if name not in record or record[name] is None:
            raise InputError(f"Eksik sensör bilgisi: {name}.")
        value = record[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise InputError(f"{name} sayısal bir değer olmalıdır.")
        try:
            value = float(value)
        except (OverflowError, ValueError) as exc:
            raise InputError(f"{name} hesaplama aralığının dışında.") from exc
        if not math.isfinite(value):
            raise InputError(f"{name} sonlu bir sayı olmalıdır.")
        if name != "Temperature" and value < 0:
            raise InputError(f"{name} negatif olamaz.")
        values.append(value)
    if not any(values):
        raise InputError("Tüm sensörler sıfır; geçersiz ölçüm paketi.")
    if record["Working_Hours"] > 24:
        raise InputError("Working_Hours 24 saatten fazla olamaz.")
    return values


def row_mse(original, reconstructed):
    """Her satır için ölçeklenmiş altı sensörün ortak MSE skoru."""
    return np.mean(np.square(original - reconstructed), axis=1)


class AnomalyDetector:
    def __init__(self, directory=ROOT):
        directory = Path(directory)
        self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.features = self.config["features"]
        self.threshold = float(self.config["threshold"])
        self.model = keras.models.load_model(directory / "anomaly_model.keras", compile=False)
        # joblib dosyasını yalnızca güvenilir proje paketinden yükleyin.
        self.scaler = joblib.load(directory / "scaler.joblib")

    def predict(self, record):
        values = validate_sensors(record, self.features)
        raw = pd.DataFrame([values], columns=self.features)
        scaled = self.scaler.transform(raw).astype("float32")
        if not np.isfinite(scaled).all():
            raise InputError("Sensör değerleri hesaplama aralığının dışında.")
        reconstructed = self.model(scaled, training=False).numpy()
        error = float(row_mse(scaled, reconstructed)[0])
        if not math.isfinite(error):
            raise InputError("Sensör değerleri hesaplama aralığının dışında.")
        anomaly = error > self.threshold
        return {
            "status": "ANOMALİ" if anomaly else "NORMAL",
            "is_anomaly": int(anomaly),
            "reconstruction_mse": error,
            "threshold": self.threshold,
            "model": self.config["selected_model"],
        }


DEMO = {
    "Temperature": 50.0, "Vibration": 0.8, "Pressure": 3.5,
    "Motor_RPM": 1400, "Current": 10.0, "Working_Hours": 12
}


def main():
    parser = argparse.ArgumentParser(description="Eğitilmiş Autoencoder ile tahmin")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--json", help="Altı sensörü içeren JSON metni")
    group.add_argument("--file", type=Path, help="Altı sensörü içeren JSON dosyası")
    args = parser.parse_args()
    try:
        record = json.loads(args.json) if args.json is not None else (
            json.loads(args.file.read_text(encoding="utf-8-sig")) if args.file else DEMO
        )
        result = AnomalyDetector().predict(record)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (InputError, json.JSONDecodeError, OSError) as exc:
        print(json.dumps({"status": "HATA", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
