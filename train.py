"""Veri üretimi, üç Autoencoder deneyi, değerlendirme ve artefakt kaydı."""
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

from dataset import FEATURES, SEED, generate_dataset
from predict import AnomalyDetector, row_mse
from test_system import run_tests

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
GRAPHS = ROOT / "graphs"
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
HUBER_DELTA = 1.0
PERCENTILE = 95
LAYER_SIZES = [6, 64, 32, 16, 3, 16, 32, 64, 6]
MODEL_LABELS = ["A - MSE", "B - MAE", "C - Huber"]
COLORS = ["#007f86", "#395ab4", "#c47928"]


def build_model():
    return keras.Sequential([
        keras.Input(shape=(len(FEATURES),), name="sensor_input"),
        keras.layers.Dense(64, activation="relu", name="encoder_64"),
        keras.layers.Dense(32, activation="relu", name="encoder_32"),
        keras.layers.Dense(16, activation="relu", name="encoder_16"),
        keras.layers.Dense(3, activation="linear", name="bottleneck"),
        keras.layers.Dense(16, activation="relu", name="decoder_16"),
        keras.layers.Dense(32, activation="relu", name="decoder_32"),
        keras.layers.Dense(64, activation="relu", name="decoder_64"),
        keras.layers.Dense(len(FEATURES), activation="linear", name="reconstruction"),
    ], name="factory_autoencoder")


def fingerprint(weights):
    hash_obj = hashlib.sha256()
    for weight in weights:
        hash_obj.update(weight.tobytes())
    return hash_obj.hexdigest()


def dataset_xy(x):
    # Her örneğin hedefi yine aynı altı sensör: X -> X.
    ds = tf.data.Dataset.from_tensor_slices((x, x)).batch(BATCH_SIZE)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    options.experimental_deterministic = True
    return ds.with_options(options)


def reconstruct(model, x):
    return model(x, training=False).numpy()


def draw_graphs(results, histories, score_sets, labels):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold", "figure.facecolor": "white",
        "axes.facecolor": "white", "axes.labelcolor": "#27364a",
        "xtick.color": "#27364a", "ytick.color": "#27364a"
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), layout="constrained")
    for ax, label, history, color in zip(axes, MODEL_LABELS, histories, COLORS):
        ax.plot(range(1, EPOCHS + 1), history["loss"], label="Eğitim", color=color, lw=2)
        ax.plot(range(1, EPOCHS + 1), history["val_loss"], label="Doğrulama", color="#667085", ls="--", lw=2)
        ax.set(title=label, xlabel="Epoch", ylabel="Modelin kendi kaybı")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    fig.suptitle("Eğitim ve doğrulama kayıpları", fontsize=15, fontweight="bold")
    fig.savefig(GRAPHS / "loss_curves.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.3), layout="constrained")
    max_count = max(int(results[c].max()) for c in ["TN", "FP", "FN", "TP"])
    for ax, (_, row) in zip(axes, results.iterrows()):
        cm = np.array([[row.TN, row.FP], [row.FN, row.TP]], dtype=int)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max_count)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=20,
                        fontweight="bold", color="white" if cm[i, j] > max_count * .55 else "#152840")
        ax.set_xticks([0, 1], ["Normal", "Anomali"])
        ax.set_yticks([0, 1], ["Normal", "Anomali"])
        ax.set(xlabel="Tahmin", ylabel="Gerçek", title=row.Model)
        ax.spines[:].set_visible(False)
    fig.suptitle("Confusion Matrix • 450 test kaydı", fontsize=15, fontweight="bold")
    fig.savefig(GRAPHS / "confusion_matrices.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained")
    for ax, row, scores in zip(axes, results.itertuples(), score_sets):
        positive = scores[scores > 0]
        lo = max(min(positive.min(), row.Threshold) * .8, 1e-8)
        hi = max(scores.max(), row.Threshold) * 1.1
        bins = np.geomspace(lo, hi, 38)
        ax.hist(scores[labels == 0], bins=bins, label="Normal (300)", color="#007f86", alpha=.8)
        ax.hist(scores[labels == 1], bins=bins, label="Anomali (150)", color="#c47928", alpha=.65)
        ax.axvline(row.Threshold, color="#222d3e", linestyle="--", lw=2,
                   label=f"Eşik: {row.Threshold:.3f}")
        ax.set_xscale("log")
        ax.set(title=row.Model, xlabel="Ortak MSE skoru (log ölçek)", ylabel="Kayıt sayısı")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Test hatalarının dağılımı ve doğrulamadan belirlenen eşikler", fontsize=14, fontweight="bold")
    fig.savefig(GRAPHS / "error_distributions.png", dpi=165)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(metrics))
    for i, (_, row) in enumerate(results.iterrows()):
        bars = ax.bar(x + (i - 1) * .25, row[metrics].astype(float) * 100,
                      width=.24, label=row.Model, color=COLORS[i])
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set_xticks(x, ["Accuracy", "Precision", "Recall", "F1"])
    ax.set_ylim(0, 111)
    ax.set_ylabel("Performans (%)")
    ax.set_title("Üç kayıp fonksiyonunun test performansı")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.savefig(GRAPHS / "metric_comparison.png", dpi=165)
    plt.close(fig)


def main():
    OUTPUTS.mkdir(exist_ok=True)
    GRAPHS.mkdir(exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    df = generate_dataset()
    normal = df[df.Is_Anomaly == 0]
    anomalies = df[df.Is_Anomaly == 1]

    # Normal veriler %70/%10/%20. Anomali yalnızca testte.
    train, remaining = train_test_split(normal, train_size=0.70, random_state=SEED)
    val, test_normal = train_test_split(remaining, train_size=1 / 3, random_state=SEED)
    test = pd.concat([test_normal, anomalies]).sample(frac=1, random_state=SEED)
    # Bölümler örtüşmemeli ve bütün kayıtlar bir kez yer almalı.
    ids = [set(d.Record_ID) for d in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert len(set.union(*ids)) == len(df)
    assert (len(train), len(val), len(test_normal), len(anomalies)) == (1050, 150, 300, 150)
    assert train.Is_Anomaly.sum() == val.Is_Anomaly.sum() == 0
    splits = pd.concat([d[["Record_ID", "Is_Anomaly"]].assign(Split=name)
                        for d, name in [(train, "train"), (val, "validation"), (test, "test")]])
    splits.to_csv(OUTPUTS / "split_membership.csv", index=False)
    scaler = StandardScaler().fit(train[FEATURES])
    assert scaler.n_samples_seen_ == len(train)
    x_train = scaler.transform(train[FEATURES]).astype("float32")
    x_val = scaler.transform(val[FEATURES]).astype("float32")
    np.testing.assert_allclose(scaler.mean_, train[FEATURES].mean().to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(scaler.var_, train[FEATURES].var(ddof=0).to_numpy(), rtol=1e-12)
    print(f"Veri seti: {df.shape}; eğitim X/Y: {x_train.shape}; doğrulama X/Y: {x_val.shape}; test: {len(test)}")
    train_ds, val_ds = dataset_xy(x_train), dataset_xy(x_val)
    steps = math.ceil(len(x_train) / BATCH_SIZE)

    base = build_model()
    initial = [w.copy() for w in base.get_weights()]
    initial_hash = fingerprint(initial)
    parameter_details = [
        {"input": a, "output": b, "params": (a + 1) * b}
        for a, b in zip(LAYER_SIZES, LAYER_SIZES[1:])
    ]
    expected_params = sum(r["params"] for r in parameter_details)
    assert base.count_params() == expected_params == 6217
    with (OUTPUTS / "model_summary.txt").open("w", encoding="utf-8") as stream:
        base.summary(print_fn=lambda line: stream.write(line + "\n"))
        stream.write(f"\nMatematiksel toplam = {expected_params}\n")
    pd.DataFrame(parameter_details).to_csv(OUTPUTS / "parameter_calculation.csv", index=False)

    models, histories, records, history_rows, val_rows = [], [], [], [], []
    losses = [keras.losses.MeanSquaredError(), keras.losses.MeanAbsoluteError(),
              keras.losses.Huber(delta=HUBER_DELTA)]
    for label, loss in zip(MODEL_LABELS, losses):
        # Bağımsız model ve optimizer; ilk katman ağırlıkları birebir aynı.
        model = build_model()
        model.set_weights(initial)
        assert all(np.array_equal(a, b) for a, b in zip(initial, model.get_weights()))
        assert fingerprint(model.get_weights()) == initial_hash
        optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)
        model.compile(optimizer=optimizer, loss=loss)
        started = time.perf_counter()
        hist = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=2).history
        elapsed = time.perf_counter() - started
        iterations = int(optimizer.iterations.numpy())
        assert iterations == steps * EPOCHS
        val_scores = row_mse(x_val, reconstruct(model, x_val))
        threshold = float(np.percentile(val_scores, PERCENTILE))
        val_mse = float(np.mean(val_scores))
        assert np.isfinite(val_scores).all()
        records.append({
            "Model": label, "Loss": loss.name, "Epochs": EPOCHS,
            "Batch_Size": BATCH_SIZE, "Learning_Rate": LEARNING_RATE,
            "Huber_Delta": HUBER_DELTA if label.startswith("C") else None,
            "Initial_Weights_SHA256": initial_hash, "Iterations": iterations,
            "Train_Loss": hist["loss"][-1], "Validation_Loss": hist["val_loss"][-1],
            "Validation_Common_MSE": val_mse, "Training_Seconds": elapsed,
            "Threshold": threshold
        })
        history_rows.extend({"Model": label, "Epoch": i + 1, "Train_Loss": tl, "Validation_Loss": vl}
                            for i, (tl, vl) in enumerate(zip(hist["loss"], hist["val_loss"])))
        val_rows.extend({"Model": label, "Record_ID": rid, "Reconstruction_MSE": float(s)}
                        for rid, s in zip(val.Record_ID, val_scores))
        models.append(model)
        histories.append(hist)
        print(f"{label}: ortak doğrulama MSE={val_mse:.6f}; eşik={threshold:.6f}; süre={elapsed:.3f} sn")

    # Test sensörleri işlenmeden ve test metrikleri görülmeden model seçimi.
    best_index = min(range(len(records)), key=lambda i: records[i]["Validation_Common_MSE"])
    best, selected = models[best_index], records[best_index]
    print("Doğrulamaya göre seçilen model:", selected["Model"])
    config = {
        "selected_model": selected["Model"], "features": FEATURES,
        "threshold": selected["Threshold"], "threshold_percentile": PERCENTILE,
        "selection_metric": "mean_validation_row_mse_minimum",
        "score": "mean_squared_error_over_scaled_features", "comparison": ">",
        "scaler": "StandardScaler", "seed": SEED,
        "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE, "huber_delta": HUBER_DELTA,
        "validation_common_mse": selected["Validation_Common_MSE"],
        "tensorflow_version": tf.__version__, "sklearn_version": sklearn.__version__,
        "keras_version": keras.__version__,
    }
    best.save(ROOT / "anomaly_model.keras")
    joblib.dump(scaler, ROOT / "scaler.joblib")
    (ROOT / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Yalnızca şimdi test verisi modele sunulur.
    x_test = scaler.transform(test[FEATURES]).astype("float32")
    y_test = test.Is_Anomaly.to_numpy(dtype=int)
    print(f"Test X/Y (yeniden oluşturma): {x_test.shape}; gerçek etiketler: {y_test.shape}")
    score_sets, test_rows = [], []
    for record, model in zip(records, models):
        prediction = reconstruct(model, x_test)
        scores = row_mse(x_test, prediction)
        y_pred = (scores > record["Threshold"]).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        record.update({
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1": f1_score(y_test, y_pred, zero_division=0),
            "Test_MSE": float(scores.mean()),
            "Test_MAE": float(np.mean(np.abs(x_test - prediction))),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)
        })
        score_sets.append(scores)
        test_rows.extend({
            "Model": record["Model"], "Record_ID": rid, "Actual": int(y),
            "Predicted": int(p), "Reconstruction_MSE": float(s), "Threshold": record["Threshold"],
        } for rid, y, p, s in zip(test.Record_ID, y_test, y_pred, scores))

    results = pd.DataFrame(records)
    results.to_csv(ROOT / "results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(history_rows).to_csv(OUTPUTS / "training_history.csv", index=False)
    pd.DataFrame(val_rows).to_csv(OUTPUTS / "validation_scores.csv", index=False)
    pd.DataFrame(test_rows).to_csv(OUTPUTS / "test_predictions.csv", index=False)
    print(results.drop(columns="Initial_Weights_SHA256").to_string(index=False))

    # Kaydedilmeden önce eğitilen model ile diskten yüklenen modelin 450 tahmini.
    detector = AnomalyDetector(ROOT)
    reloaded_x = detector.scaler.transform(test[FEATURES]).astype("float32")
    np.testing.assert_array_equal(x_test, reloaded_x)
    before = reconstruct(best, x_test)
    after = reconstruct(detector.model, reloaded_x)
    np.testing.assert_allclose(before, after, rtol=1e-6, atol=1e-7)
    before_scores = row_mse(x_test, before)
    after_scores = row_mse(reloaded_x, after)
    np.testing.assert_allclose(before_scores, after_scores, rtol=1e-6, atol=1e-7)
    before_label = before_scores > selected["Threshold"]
    after_label = after_scores > detector.threshold
    np.testing.assert_array_equal(before_label, after_label)
    check = {
        "test_records": len(test),
        "max_abs_reconstruction_difference": float(np.max(np.abs(before - after))),
        "max_abs_mse_difference": float(np.max(np.abs(before_scores - after_scores))),
        "reconstruction_equal_with_tolerance": True,
        "scaler_output_exactly_equal": True,
        "threshold_exactly_equal": detector.threshold == selected["Threshold"],
        "predicted_labels_exactly_equal": bool(np.array_equal(before_label, after_label)),
    }
    assert check["threshold_exactly_equal"]
    (OUTPUTS / "reload_verification.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    system = run_tests(detector)
    draw_graphs(results, histories, score_sets, y_test)
    info = {
        "python": platform.python_version(), "tensorflow": tf.__version__,
        "keras": keras.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "sklearn": sklearn.__version__, "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__, "seed": SEED,
        "data_shape": list(df.shape), "train_x_shape": list(x_train.shape),
        "train_y_shape": list(x_train.shape), "validation_x_shape": list(x_val.shape),
        "validation_y_shape": list(x_val.shape), "test_x_shape": list(x_test.shape),
        "test_label_shape": list(y_test.shape),
        "normal_total": len(normal), "anomaly_total": len(anomalies),
        "test_normal": len(test_normal), "test_anomaly": len(anomalies),
        "train_steps_per_epoch": steps, "iterations_total": int(results.Iterations.sum()),
        "parameters": expected_params, "chosen_model": selected["Model"],
        "system_checks_passed": int(system.Passed.sum()), "system_checks_total": len(system),
        "same_initial_weights": bool(results.Initial_Weights_SHA256.nunique() == 1),
        "scaler_fit_rows": int(scaler.n_samples_seen_),
    }
    (OUTPUTS / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Eğitim ve değerlendirme tamamlandı.")


if __name__ == "__main__":
    main()
