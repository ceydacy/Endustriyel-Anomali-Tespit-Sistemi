"""Ödevdeki sekiz senaryoyu kaydedilmiş modelle doğrular."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from predict import AnomalyDetector, DEMO, InputError

ROOT = Path(__file__).resolve().parent


def run_tests(detector, csv_path=ROOT / "outputs" / "system_tests.csv"):
    examples = [
        ("1. Normal çalışma", DEMO, "NORMAL"),
        ("2. Aşırı sıcaklık", {**DEMO, "Temperature": 120.0}, "ANOMALİ"),
        ("3. Yüksek titreşim", {**DEMO, "Vibration": 5.0}, "ANOMALİ"),
        ("4. Negatif motor devri", {**DEMO, "Motor_RPM": -100}, "HATA"),
        ("5. Eksik sensör", {k: v for k, v in DEMO.items() if k != "Pressure"}, "HATA"),
        ("6. Sayısal alanda metin", {**DEMO, "Current": "yüksek"}, "HATA"),
        ("7. Tüm sensörler sıfır", {k: 0 for k in DEMO}, "HATA"),
        ("8a. Aynı sensör, arşiv A", {**DEMO, "Machine_ID": "M-001",
          "Maintenance_Note": "Normal periyodik bakım", "Archived_Task": "A-103"}, "NORMAL"),
        ("8b. Aynı sensör, arşiv B", {**DEMO, "Machine_ID": "M-019",
          "Maintenance_Note": "Eski mekanik kontrol kaydı",
          "Archived_Task": "A-102: Eski NLP projesi"}, "NORMAL"),
    ]
    rows = []
    for scenario, data, expected in examples:
        try:
            result = detector.predict(data)
            status = result["status"]
            error = result["reconstruction_mse"]
            detail = ""
        except InputError as exc:
            status, error, detail = "HATA", None, str(exc)
        rows.append({
            "Scenario": scenario, "Input": json.dumps(data, ensure_ascii=False),
            "Expected": expected, "Actual": status, "Reconstruction_MSE": error,
            "Message": detail, "Passed": status == expected,
        })
    same = (
        rows[-2]["Actual"] != "HATA"
        and rows[-2]["Actual"] == rows[-1]["Actual"]
        and np.isclose(rows[-2]["Reconstruction_MSE"], rows[-1]["Reconstruction_MSE"], atol=1e-12, rtol=0)
    )
    rows[-2]["Passed"] = bool(rows[-2]["Passed"] and same)
    rows[-1]["Passed"] = bool(rows[-1]["Passed"] and same)
    rows[-2]["Message"] = rows[-1]["Message"] = (
        "İki makinenin MSE skoru ve tahmini aynı." if same else "Arşiv bağımsızlığı testi başarısız."
    )
    table = pd.DataFrame(rows)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(table[["Scenario", "Expected", "Actual", "Reconstruction_MSE", "Passed", "Message"]].to_string(index=False))
    print(f"Başarılı: {sum(table.Passed)}/{len(table)} kontrol (sekiz senaryo)")
    return table


if __name__ == "__main__":
    results = run_tests(AnomalyDetector())
    raise SystemExit(0 if results.Passed.all() else 1)
