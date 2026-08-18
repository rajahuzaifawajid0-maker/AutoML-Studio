# =====================================================
# STEP 1 : Import Libraries
# =====================================================

from flask import Flask, render_template, request, send_file
from preprocessing import preprocess_data
from model_training import train_model, models
import pandas as pd
import os


# =====================================================
# STEP 2 : Create Flask Application
# =====================================================

app = Flask(__name__)


# =====================================================
# STEP 3 : Create Required Folders
# =====================================================

UPLOAD_FOLDER = "uploads"
PROCESSED_FOLDER = "processed"
MODEL_FOLDER = "models"
STATIC_FOLDER = "static"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Tracks the exact file the user most recently uploaded, so /preprocess and
# /train always operate on THAT dataset instead of guessing from folder listing.
LAST_UPLOADED_FILE = None


# =====================================================
# STEP 4 : Home Page
# =====================================================

@app.route("/")
def home():
    return render_template("index.html")


# =====================================================
# STEP 5 : Upload CSV File
# =====================================================

@app.route("/upload", methods=["POST"])
def upload():
    global LAST_UPLOADED_FILE

    if "file" not in request.files:
        return "No File Selected", 400

    file = request.files["file"]

    if file.filename == "":
        return "No File Selected", 400

    if not file.filename.lower().endswith(".csv"):
        return "Only .csv files are supported.", 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        os.remove(filepath)
        return f"Could not read that file as a CSV: {e}", 400

    if df.shape[1] < 2:
        os.remove(filepath)
        return "The dataset needs at least 2 columns (features + a target column).", 400

    # Remember exactly which file this was, for the next steps.
    LAST_UPLOADED_FILE = filepath

    rows = df.shape[0]
    columns = df.shape[1]
    preview = df.head().to_html()

    return f"""

    <h1>CSV Uploaded Successfully</h1>

    <hr>

    <h3>File Name : {file.filename}</h3>

    <h3>Total Rows : {rows}</h3>

    <h3>Total Columns : {columns}</h3>


    <h2>Dataset Preview</h2>

    {preview}

    """


# =====================================================
# STEP 7 : Dynamic Preprocessing
# =====================================================

@app.route("/preprocess")
def preprocess():
    if not LAST_UPLOADED_FILE or not os.path.exists(LAST_UPLOADED_FILE):
        return "No dataset uploaded yet. Please upload a CSV first.", 400

    try:
        X_train, X_test, y_train, y_test, df = preprocess_data(LAST_UPLOADED_FILE)
    except ValueError as e:
        return str(e), 400
    except Exception as e:
        return f"Preprocessing failed: {e}", 500

    return """

    <h1>
    Dynamic Preprocessing Completed
    </h1>


    <hr>


    <h3>
    Missing Values Handled
    </h3>


    <h3>
    Categorical Encoding Completed
    </h3>


    <h3>
    Feature Scaling Completed
    </h3>


    <h3>
    Duplicate Rows Removed
    </h3>


    <h3>
    Train Test Split Completed
    </h3>


    <br>


    <a href="/download">
    Download Preprocessed Dataset
    </a>

    """


# =====================================================
# STEP 8 : Download Processed Dataset
# =====================================================

@app.route("/download")
def download():
    file_path = "processed/preprocessed_data.csv"

    if not os.path.exists(file_path):
        return "No preprocessed dataset available yet. Run preprocessing first.", 400

    return send_file(file_path, as_attachment=True)


# =====================================================
# STEP 9 : Train Model
# =====================================================

@app.route("/train", methods=["POST"])
def train():
    if not LAST_UPLOADED_FILE or not os.path.exists(LAST_UPLOADED_FILE):
        return "No dataset uploaded yet. Please upload a CSV first.", 400

    model_name = request.form.get("model")

    if model_name not in models:
        return f"Unknown model: {model_name}", 400

    try:
        X_train, X_test, y_train, y_test, df = preprocess_data(LAST_UPLOADED_FILE)
        result = train_model(model_name, X_train, X_test, y_train, y_test)
    except ValueError as e:
        return str(e), 400
    except Exception as e:
        return f"Training failed: {e}", 500

    return f"""

     <h1>
     Model Evaluation Result
     </h1>

     <h2>
     Selected Model:
     {model_name}
     </h2>


     <h3>
     Accuracy:
     {result["accuracy"] * 100:.2f} %
     </h3>


     <h3>
     Precision:
     {result["precision"] * 100:.2f} %
     </h3>


     <h3>
     Recall:
     {result["recall"] * 100:.2f} %
     </h3>


     <h3>
     F1 Score:
     {result["f1"] * 100:.2f} %
     </h3>


     <h2>
     Metrics at a Glance
     </h2>


     <img src="/static/metrics_chart.png"
     width="450">


     <h2>
     Confusion Matrix
     </h2>


     <img src="/static/confusion_matrix.png"
     width="400">


     <h2>
     Classification Report
     </h2>


     <pre>
     {result["report"]}
     </pre>

     """


if __name__ == "__main__":
    app.run(debug=True, port=800)