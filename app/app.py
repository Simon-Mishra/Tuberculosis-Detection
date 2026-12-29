"""Healthcare 4.0 TB screening web app.

- Doctor/technician uploads a chest X-ray with patient details
- AI model returns TB probability, risk level and a Grad-CAM heatmap
- Every screening is stored as a digital patient record (SQLite)
- /api/predict exposes the model as a REST service for hospital systems / mobile apps

Run:  python -m app.app   then open http://127.0.0.1:5000
"""
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, g, jsonify, redirect, render_template, request, url_for

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "records.db"
SCAN_DIR = APP_DIR / "static" / "scans"
ALLOWED = {".png", ".jpg", ".jpeg", ".bmp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

_predictor = None


def get_predictor():
    """Load TensorFlow + the model only once, on first use."""
    global _predictor
    if _predictor is None:
        from src.inference import TBPredictor
        _predictor = TBPredictor()
    return _predictor


# ---------------------------------------------------------------- database
def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def init_db():
    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS screenings (
            id TEXT PRIMARY KEY, created_at TEXT, patient_id TEXT, patient_name TEXT,
            age INTEGER, gender TEXT, label TEXT, tb_probability REAL, risk TEXT,
            image_file TEXT, gradcam_file TEXT)""")


# ---------------------------------------------------------------- core
def run_screening(file_storage, patient):
    ext = Path(file_storage.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise ValueError(f"Unsupported file type '{ext}'. Use PNG or JPG.")
    data = file_storage.read()
    result = get_predictor().predict(data)

    rid = uuid.uuid4().hex[:12]
    (SCAN_DIR / f"{rid}_xray.png").write_bytes(result["processed_png"])
    (SCAN_DIR / f"{rid}_gradcam.png").write_bytes(result["gradcam_png"])

    record = {
        "id": rid,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "patient_id": patient.get("patient_id") or "-",
        "patient_name": patient.get("patient_name") or "-",
        "age": int(patient["age"]) if str(patient.get("age") or "").isdigit() else None,
        "gender": patient.get("gender") or "-",
        "label": result["label"],
        "tb_probability": result["tb_probability"],
        "risk": result["risk"],
        "image_file": f"scans/{rid}_xray.png",
        "gradcam_file": f"scans/{rid}_gradcam.png",
    }
    db().execute(f"INSERT INTO screenings ({','.join(record)}) VALUES ({','.join('?' * len(record))})",
                 list(record.values()))
    db().commit()
    return record


# ---------------------------------------------------------------- pages
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/screen", methods=["POST"])
def screen():
    f = request.files.get("xray")
    if not f or not f.filename:
        return render_template("index.html", error="Please choose an X-ray image."), 400
    try:
        record = run_screening(f, request.form)
    except ValueError as e:
        return render_template("index.html", error=str(e)), 400
    return redirect(url_for("result", rid=record["id"]))


@app.route("/result/<rid>")
def result(rid):
    row = db().execute("SELECT * FROM screenings WHERE id = ?", (rid,)).fetchone()
    if row is None:
        return "Record not found", 404
    return render_template("result.html", r=row)


@app.route("/history")
def history():
    rows = db().execute("SELECT * FROM screenings ORDER BY created_at DESC").fetchall()
    total = len(rows)
    tb = sum(1 for r in rows if r["label"] == "Tuberculosis")
    return render_template("history.html", rows=rows, total=total, tb=tb)


# ---------------------------------------------------------------- REST API
@app.route("/api/predict", methods=["POST"])
def api_predict():
    f = request.files.get("xray")
    if not f or not f.filename:
        return jsonify(error="send the image as multipart field 'xray'"), 400
    try:
        record = run_screening(f, request.form)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    record["gradcam_url"] = url_for("static", filename=record["gradcam_file"], _external=True)
    return jsonify(record)


@app.route("/api/records")
def api_records():
    rows = db().execute("SELECT * FROM screenings ORDER BY created_at DESC").fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/health")
def health():
    return jsonify(status="ok")


init_db()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
