# Diabetes Analytics Dashboard (Flask + PySpark)

A local web dashboard that trains Logistic Regression and Random Forest models in memory at startup, compares their evaluation metrics, and provides a form for educational sample predictions. **The app does not save model files.**

## 1. Project files

```text
Diabetes_Analytics_Flask/
├── app.py
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/dashboard.js
```

## 2. Dataset

Place your existing CSV beside `app.py` and name it:

`Diabetes dataset 2021(1).csv`

The app expects these exact column names:

- `Age`
- `BMI`
- `High_BP`
- `Physical Activity`
- `General Health`
- `Smoked`
- `Gender`
- `Diabetic`

Column names are trimmed for extra leading/trailing spaces. If your CSV uses different names, edit `REQUIRED_COLS`, `NUMERIC_COLS`, and `CATEGORICAL_COLS` in `app.py` to match.

Alternatively, set the dataset path before running the app in PowerShell:

```powershell
$env:DIABETES_DATASET = "C:\full\path\to\your\dataset.csv"
python app.py
```

## 3. Windows setup in VS Code

Use the same Python interpreter where you installed PySpark. PySpark 3.5.5 requires a compatible Java installation (Java 8, 11, or 17 are typical supported choices; verify your local Spark/Java setup).

```powershell
cd "C:\Users\ASUS\OneDrive\Desktop\Diabetes_INT315"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Copy the project files from this folder into your `Diabetes_INT315` folder, and put the CSV next to `app.py`.

Start the dashboard:

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

If PowerShell blocks activation, run the interpreter directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

## 4. Run with Docker

With Docker Desktop running, build and start the app from the project folder:

```powershell
docker build -t diabetes-analytics .
docker run --rm -p 5000:5000 diabetes-analytics
```

Open `http://127.0.0.1:5000`. The image includes the CSV in this project and installs Java 17 for Spark. The first startup can take a while while both models train.

To use another CSV, mount it into the container and set `DIABETES_DATASET` to its container path:

```powershell
docker run --rm -p 5000:5000 `
  -e DIABETES_DATASET=/data/diabetes.csv `
  -v "C:\full\path\to\your\dataset.csv:/data/diabetes.csv:ro" `
  diabetes-analytics
```

## 5. What it does

- Starts Spark and reads the CSV.
- Cleans Age, BMI and target values.
- Uses StringIndexer for categorical inputs and the target.
- Splits the data into 80% training and 20% testing with seed 42.
- Trains Logistic Regression and Random Forest.
- Displays accuracy, F1, weighted precision and weighted recall.
- Displays Random Forest feature importance.
- Accepts a health profile and returns both models' predicted classes and class probabilities.
- Trains in memory and does not write model files.

## 6. Notes

- First startup can take a while because both models train before the dashboard data is ready.
- The dataset's category labels populate the form dynamically.
- Metrics depend on the dataset and split; the app does not hard-code sample scores.
- Spark can show non-fatal startup warnings on Windows. If `HADOOP_HOME`/`winutils.exe` errors occur, see the Windows Hadoop utilities setup appropriate for your Spark distribution.
- This project is for education only. Model outputs are not medical advice or diagnosis.
- This local development app binds to `127.0.0.1`; it is not configured as a production medical service.
