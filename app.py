import os
import sys
import threading
from pathlib import Path

os.environ["PYSPARK_PYTHON"] = sys.executable

from flask import Flask, jsonify, render_template, request
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, trim
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

app = Flask(__name__)

# Keep models in memory only. No model files are written to disk.
STATE = {
    "ready": False,
    "error": None,
    "spark": None,
    "lr_model": None,
    "rf_model": None,
    "metrics": {},
    "categories": {},
    "class_labels": [],
    "feature_cols": [],
    "row_count": 0,
    "train_count": 0,
    "test_count": 0,
}
STARTUP_LOCK = threading.Lock()

DATASET_PATH = os.environ.get(
    "DIABETES_DATASET",
    "Diabetes dataset 2021(1).csv"
)

CATEGORICAL_COLS = [
    "High_BP",
    "Physical Activity",
    "General Health",
    "Smoked",
    "Gender",
]
NUMERIC_COLS = ["Age", "BMI"]
TARGET_COL = "Diabetic"
FEATURE_COLS = [
    "Age",
    "BMI",
    "High_BP_index",
    "Physical_Activity_index",
    "General_Health_index",
    "Smoked_index",
    "Gender_index",
]
REQUIRED_COLS = NUMERIC_COLS + CATEGORICAL_COLS + [TARGET_COL]


def evaluator_metric(predictions, metric_name):
    evaluator = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName=metric_name,
    )
    return float(evaluator.evaluate(predictions))


def build_pipeline(classifier):
    feature_indexers = [
        StringIndexer(
            inputCol=column,
            outputCol=column.replace(" ", "_") + "_index",
            handleInvalid="keep",
        )
        for column in CATEGORICAL_COLS
    ]
    label_indexer = StringIndexer(
        inputCol=TARGET_COL,
        outputCol="label",
        handleInvalid="skip",
    )
    assembler = VectorAssembler(
        inputCols=FEATURE_COLS,
        outputCol="features",
        handleInvalid="keep",
    )
    return Pipeline(stages=feature_indexers + [label_indexer, assembler, classifier])


def initialize_models():
    """Read the CSV and train both models once, in memory."""
    with STARTUP_LOCK:
        if STATE["ready"]:
            return
        if STATE["error"]:
            # Allow a manual retry after the dataset/path is corrected.
            STATE["error"] = None

        spark = None
        try:
            path = Path(DATASET_PATH)
            if not path.exists():
                raise FileNotFoundError(
                    f"Dataset not found: {path.resolve()}. Put the CSV beside app.py "
                    "or set the DIABETES_DATASET environment variable."
                )

            spark = (
                SparkSession.builder
                .appName("Diabetes Analytics Flask Dashboard")
                .getOrCreate()
            )
            spark.sparkContext.setLogLevel("WARN")

            df = spark.read.csv(str(path), header=True, inferSchema=True)
            df = df.toDF(*[name.strip() for name in df.columns])

            missing = [name for name in REQUIRED_COLS if name not in df.columns]
            if missing:
                raise ValueError(
                    f"Required columns missing: {missing}. "
                    f"Columns found: {df.columns}"
                )

            # Normalize numeric and target columns.
            df = df.withColumn("Age", col("Age").cast("double"))
            df = df.withColumn("BMI", col("BMI").cast("double"))
            df = df.withColumn(TARGET_COL, trim(col(TARGET_COL).cast("string")))
            df = df.dropna(subset=NUMERIC_COLS + [TARGET_COL])

            # Remove blank target strings and unusable numeric rows.
            df = df.filter(
                (col(TARGET_COL) != "") &
                col("Age").isNotNull() &
                col("BMI").isNotNull()
            )

            row_count = df.count()
            if row_count < 20:
                raise ValueError(
                    f"Only {row_count} usable rows were found. "
                    "Check that the correct CSV was loaded."
                )

            categories = {}
            for column in CATEGORICAL_COLS:
                values = [
                    row[0] for row in
                    df.select(trim(col(column).cast("string")).alias("v"))
                      .where(col("v").isNotNull() & (col("v") != ""))
                      .distinct()
                      .orderBy("v")
                      .collect()
                ]
                categories[column] = [str(value) for value in values]
                df = df.withColumn(column, trim(col(column).cast("string")))

            # Remove rows with missing categorical inputs; StringIndexer keeps
            # unseen values for future user inputs.
            df = df.dropna(subset=CATEGORICAL_COLS)
            train_data, test_data = df.randomSplit([0.8, 0.2], seed=42)
            train_count, test_count = train_data.count(), test_data.count()
            if train_count == 0 or test_count == 0:
                raise ValueError("Train/test split is empty. Check the dataset.")

            lr_classifier = LogisticRegression(
                featuresCol="features",
                labelCol="label",
                maxIter=100,
            )
            rf_classifier = RandomForestClassifier(
                featuresCol="features",
                labelCol="label",
                numTrees=100,
                maxDepth=5,
                seed=42,
            )

            lr_pipeline = build_pipeline(lr_classifier)
            rf_pipeline = build_pipeline(rf_classifier)

            lr_model = lr_pipeline.fit(train_data)
            rf_model = rf_pipeline.fit(train_data)

            lr_predictions = lr_model.transform(test_data)
            rf_predictions = rf_model.transform(test_data)

            metric_names = [
                ("accuracy", "accuracy"),
                ("f1", "f1"),
                ("precision", "weightedPrecision"),
                ("recall", "weightedRecall"),
            ]
            metrics = {"logistic_regression": {}, "random_forest": {}}
            for display_name, spark_metric in metric_names:
                metrics["logistic_regression"][display_name] = round(
                    evaluator_metric(lr_predictions, spark_metric), 4
                )
                metrics["random_forest"][display_name] = round(
                    evaluator_metric(rf_predictions, spark_metric), 4
                )

            # The label StringIndexer is the second-last stage before the
            # assembler/classifier. Its labels define the numeric label order.
            label_stage = lr_model.stages[len(CATEGORICAL_COLS)]
            class_labels = list(label_stage.labels)

            feature_importance = []
            rf_classifier_model = rf_model.stages[-1]
            for name, value in zip(
                FEATURE_COLS, rf_classifier_model.featureImportances.toArray()
            ):
                feature_importance.append({
                    "feature": name.replace("_index", "").replace("_", " "),
                    "importance": round(float(value), 5),
                })
            feature_importance.sort(key=lambda item: item["importance"], reverse=True)

            STATE.update({
                "ready": True,
                "error": None,
                "spark": spark,
                "lr_model": lr_model,
                "rf_model": rf_model,
                "metrics": metrics,
                "categories": categories,
                "class_labels": class_labels,
                "feature_cols": FEATURE_COLS,
                "row_count": row_count,
                "train_count": train_count,
                "test_count": test_count,
                "feature_importance": feature_importance,
            })
            print("Diabetes Analytics models trained successfully.")
        except Exception as exc:
            STATE["error"] = str(exc)
            if spark is not None:
                try:
                    spark.stop()
                except Exception:
                    pass
            STATE["spark"] = None
            STATE["ready"] = False
            print(f"Could not initialize Diabetes Analytics: {exc}")


@app.route("/")
def index():
    if not STATE["ready"] and not STATE["error"]:
        initialize_models()
    return render_template(
        "index.html",
        ready=STATE["ready"],
        error=STATE["error"],
    )


@app.route("/api/status")
def api_status():
    if not STATE["ready"] and not STATE["error"]:
        initialize_models()
    return jsonify({
        "ready": STATE["ready"],
        "error": STATE["error"],
        "dataset_rows": STATE["row_count"],
        "train_rows": STATE["train_count"],
        "test_rows": STATE["test_count"],
    })


@app.route("/api/dashboard")
def api_dashboard():
    if not STATE["ready"]:
        initialize_models()
    if not STATE["ready"]:
        return jsonify({"error": STATE["error"] or "Models are not ready."}), 503
    return jsonify({
        "metrics": STATE["metrics"],
        "categories": STATE["categories"],
        "class_labels": STATE["class_labels"],
        "dataset_rows": STATE["row_count"],
        "train_rows": STATE["train_count"],
        "test_rows": STATE["test_count"],
        "feature_importance": STATE.get("feature_importance", []),
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not STATE["ready"]:
        initialize_models()
    if not STATE["ready"]:
        return jsonify({"error": STATE["error"] or "Models are not ready."}), 503

    payload = request.get_json(silent=True) or {}
    try:
        age = float(payload["Age"])
        bmi = float(payload["BMI"])
        if not (0 < age <= 120):
            raise ValueError("Age must be between 1 and 120.")
        if not (10 <= bmi <= 100):
            raise ValueError("BMI must be between 10 and 100.")

        row = {
            "Age": age,
            "BMI": bmi,
            TARGET_COL: STATE["class_labels"][0],
        }
        for column in CATEGORICAL_COLS:
            value = str(payload.get(column, "")).strip()
            if not value:
                raise ValueError(f"Please select {column}.")
            row[column] = value

        spark = STATE["spark"]
        input_df = spark.createDataFrame([row])
        lr_result = STATE["lr_model"].transform(input_df).first()
        rf_result = STATE["rf_model"].transform(input_df).first()

        def format_result(result):
            predicted_index = int(result["prediction"])
            predicted_label = (
                STATE["class_labels"][predicted_index]
                if predicted_index < len(STATE["class_labels"])
                else str(predicted_index)
            )
            probabilities = result["probability"].toArray().tolist()
            probability_items = []
            for i, label in enumerate(STATE["class_labels"]):
                probability_items.append({
                    "label": label,
                    "probability": round(float(probabilities[i]) * 100, 2)
                    if i < len(probabilities) else 0,
                })
            return {
                "prediction": predicted_label,
                "probabilities": probability_items,
            }

        return jsonify({
            "logistic_regression": format_result(lr_result),
            "random_forest": format_result(rf_result),
            "notice": (
                "Educational model output only. This is not a medical diagnosis "
                "or a substitute for advice from a qualified healthcare professional."
            ),
        })
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


if __name__ == "__main__":
    # Train both models at startup; debug=False avoids Flask reloader training twice.
    initialize_models()
    app.run(host=os.environ.get("FLASK_HOST", "127.0.0.1"), port=5000, debug=False)
