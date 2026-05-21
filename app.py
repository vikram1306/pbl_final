from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import pickle, hashlib, json, os, numpy as np

app = Flask(__name__)
CORS(app)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "data")
USERS_FILE = os.path.join(DATA_DIR, "users.json")

os.makedirs(DATA_DIR, exist_ok=True)
if not os.path.exists(USERS_FILE):
    with open(USERS_FILE, "w") as f:
        json.dump({}, f)

# ── Load models ───────────────────────────────────────────────────────────────
def _load(name):
    with open(os.path.join(MODELS_DIR, name), "rb") as f:
        return pickle.load(f)

rf_model        = _load("model.pkl")
lr_model        = _load("lr_model.pkl")
xgb_model       = _load("xgb_model.pkl")
columns         = _load("columns.pkl")
lr_features     = _load("lr_features.pkl")
scaler_lr       = _load("scaler_lr.pkl")
feature_means   = _load("feature_means.pkl")
encoders        = _load("encoders.pkl")
model_price_map = _load("model_price_map.pkl")
brand_price_map = _load("brand_price_map.pkl")
model_specs     = _load("model_specs.pkl")

# ── Load car data for dropdowns ────────────────────────────────────────────────
df = pd.read_csv(os.path.join(DATA_DIR, "car.csv"))
df["brand"] = df["brand"].str.title().str.strip()
df["model"] = df["model"].str.title().str.strip()

# ── Helpers ───────────────────────────────────────────────────────────────────
def _hash(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def _load_users():
    with open(USERS_FILE) as f:
        return json.load(f)

def _save_users(u):
    with open(USERS_FILE, "w") as f:
        json.dump(u, f, indent=2)

def _encode(encoder, value):
    try:
        return int(encoder.transform([value])[0])
    except ValueError:
        return 0

def analyze_image_bytes(data: bytes) -> int:
    try:
        import cv2
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return 0
        gray      = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        brightness = np.mean(gray)
        score  = 5 if sharpness  > 100 else -3
        score += 3 if brightness > 100 else -2
        return score
    except Exception:
        return 0

# ── Auth routes ───────────────────────────────────────────────────────────────
@app.route("/api/login", methods=["POST"])
def login():
    body = request.get_json()
    username, password = body.get("username",""), body.get("password","")
    users = _load_users()
    if username in users and users[username] == _hash(password):
        return jsonify({"ok": True, "username": username})
    return jsonify({"ok": False, "error": "Invalid username or password"}), 401

@app.route("/api/register", methods=["POST"])
def register():
    body = request.get_json()
    username, password = body.get("username","").strip(), body.get("password","")
    if not username or not password:
        return jsonify({"ok": False, "error": "Fill all fields"}), 400
    if len(password) < 6:
        return jsonify({"ok": False, "error": "Password must be at least 6 characters"}), 400
    users = _load_users()
    if username in users:
        return jsonify({"ok": False, "error": "Username already taken"}), 400
    users[username] = _hash(password)
    _save_users(users)
    return jsonify({"ok": True})

# ── Data route ────────────────────────────────────────────────────────────────
@app.route("/api/brands", methods=["GET"])
def brands():
    brand_model = {
        b: sorted(df[df["brand"] == b]["model"].unique().tolist())
        for b in sorted(df["brand"].unique())
    }
    return jsonify(brand_model)

@app.route("/api/specs/<model_name>", methods=["GET"])
def specs(model_name):
    key = model_name.lower().strip()
    s = model_specs.get(key, {})
    return jsonify({
        "mileage":   float(s.get("mileage",  20.0)),
        "engine":    float(s.get("engine",  1200.0)),
        "max_power": float(s.get("max_power", 80.0)),
    })

# ── Predict route ─────────────────────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def predict():
    # Inputs come as multipart/form-data (supports optional image files)
    form = request.form
    inputs = {
        "brand":             form.get("brand", ""),
        "model":             form.get("model", ""),
        "km":                float(form.get("km", 30000)),
        "vehicle_age":       float(form.get("vehicle_age", 3)),
        "mileage":           float(form.get("mileage", 20.0)),
        "engine":            float(form.get("engine", 1200.0)),
        "max_power":         float(form.get("max_power", 80.0)),
        "seats":             float(form.get("seats", 5)),
        "fuel_type":         form.get("fuel_type", "Petrol"),
        "transmission_type": form.get("transmission", "Manual"),
        "seller_type":       form.get("seller_type", "Individual"),
    }

    model_lower = inputs["model"].lower().strip()
    brand_lower = inputs["brand"].lower().strip()

    model_avg = model_price_map.get(model_lower, 500_000)
    brand_avg = brand_price_map.get(brand_lower, 500_000)

    sp = model_specs.get(model_lower, {})
    def_mileage = float(sp.get("mileage", inputs["mileage"]))
    def_engine  = float(sp.get("engine",  inputs["engine"]))
    def_power   = float(sp.get("max_power", inputs["max_power"]))

    price = model_avg

    # Spec adjustments (relative to model defaults)
    if def_mileage > 0:
        price *= 1 + (inputs["mileage"] - def_mileage) / def_mileage * 0.10
    if def_power > 0:
        price *= 1 + (inputs["max_power"] - def_power) / def_power * 0.15
    if def_engine > 0:
        price *= 1 + (inputs["engine"] - def_engine) / def_engine * 0.10

    # Age depreciation: ~15% per year, flooring at 15% of original value
    age = inputs["vehicle_age"]
    age_factor = max(0.15, 1 - 0.15 * age)
    price *= age_factor

    # KM depreciation: continuous, -1% per 10,000 km over 20,000 baseline
    km = inputs["km"]
    km_factor = max(0.50, 1 - max(0, km - 20_000) / 10_000 * 0.01)
    price *= km_factor

    # Clamp AFTER all adjustments: allow ±60% of model average
    price = max(model_avg * 0.10, min(price, model_avg * 1.40))

    # Image scoring
    files = request.files.getlist("images")
    if files:
        scores = [analyze_image_bytes(f.read()) for f in files]
        avg = sum(scores) / len(scores)
        if avg > 5:
            price *= 1.08
        elif avg < 0:
            price *= 0.90

    # ML feature row
    row = dict(feature_means)
    row["km_driven"]         = inputs["km"]
    row["vehicle_age"]       = inputs["vehicle_age"]
    row["mileage"]           = inputs["mileage"]
    row["engine"]            = inputs["engine"]
    row["max_power"]         = inputs["max_power"]
    row["seats"]             = inputs["seats"]
    row["model_avg_price"]   = model_avg
    row["brand_avg_price"]   = brand_avg
    row["fuel_type"]         = _encode(encoders["fuel_type"],         inputs["fuel_type"])
    row["transmission_type"] = _encode(encoders["transmission_type"], inputs["transmission_type"])
    row["seller_type"]       = _encode(encoders["seller_type"],       inputs["seller_type"])

    input_df = pd.DataFrame([row])[columns]

    lr_log  = lr_model.predict(scaler_lr.transform(input_df[lr_features]))[0]
    lr_pred = float(max(np.expm1(lr_log), 50_000))
    rf_pred  = float(rf_model.predict(input_df)[0])
    xgb_pred = float(xgb_model.predict(input_df)[0])

    return jsonify({
        "base_price":      int(model_avg),
        "predicted_price": int(price),
        "lr":              int(lr_pred),
        "rf":              int(rf_pred),
        "xgb":             int(xgb_pred),
    })

@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "Smart AutoPrice API running"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)