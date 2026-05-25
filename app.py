from flask import Flask, request, jsonify, send_from_directory, Response, session
import tensorflow as tf
from PIL import Image
import numpy as np
import base64
import io
import os
import json
import logging
import threading
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder=".")
app.secret_key = os.environ.get("SECRET_KEY", os.urandom(32))

HISTORY_PATH = os.environ.get("HISTORY_PATH", "prediction_history.json")
IMG_SIZE  = (224, 224)
MAX_FILE_SIZE_MB   = 10
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}

CLASS_NAMES = [
    "actinic_keratoses",
    "basal_cell_carcinoma",
    "benign_keratosis",
    "dermatofibroma",
    "melanoma",
    "nevus",
    "vascular",
]

CANCEROUS_CLASSES    = {"melanoma", "basal_cell_carcinoma"}
PRECANCEROUS_CLASSES = {"actinic_keratoses"}
HIGH_RISK_CLASSES    = CANCEROUS_CLASSES | PRECANCEROUS_CLASSES

# ── Single source of truth for all disease data ──────────────────────────────
DISEASE_INFO = {
    "actinic_keratoses": {
        "severity": "medium",
        "urgency":  "moderate",
        "is_cancerous":   False,
        "is_precancerous": True,
        "description": (
            "A precancerous skin condition caused by prolonged sun exposure. "
            "It may develop into squamous cell carcinoma if untreated."
        ),
        "symptoms": [
            "Rough, scaly patches",
            "Dry or crusty skin",
            "Slightly raised lesions",
            "Red or brown discoloration",
        ],
        "risk_factors": [
            "Chronic sun exposure",
            "Fair skin",
            "Older age",
        ],
        "recommended_action": "Consult a dermatologist for evaluation and possible treatment.",
        "precautions": [
            "Apply broad-spectrum SPF 30+ sunscreen daily.",
            "Wear protective clothing and hats outdoors.",
            "Avoid peak sun hours (10 am – 4 pm).",
            "Do not pick or scratch the affected area.",
        ],
        "actions": [
            "Schedule an appointment with a dermatologist within 4 weeks.",
            "Discuss treatment options such as cryotherapy or topical creams.",
            "Get a full-body skin examination to check for additional lesions.",
            "Follow up every 6–12 months after treatment.",
        ],
    },
    "basal_cell_carcinoma": {
        "severity": "medium",
        "urgency":  "moderate",
        "is_cancerous":   True,
        "is_precancerous": False,
        "description": (
            "The most common type of skin cancer. It grows slowly and rarely spreads "
            "but can cause local tissue damage and requires treatment."
        ),
        "symptoms": [
            "Pearly or waxy bump",
            "Visible blood vessels",
            "Non-healing sore",
            "Shiny pink growth",
        ],
        "risk_factors": [
            "UV exposure",
            "Fair skin",
            "History of skin cancer",
        ],
        "recommended_action": "Seek medical attention for diagnosis and treatment.",
        "precautions": [
            "Avoid prolonged unprotected sun exposure.",
            "Apply SPF 50+ sunscreen every two hours outdoors.",
            "Do not delay medical consultation.",
            "Photograph the lesion monthly to track any changes.",
        ],
        "actions": [
            "Book a dermatology appointment within 2 weeks.",
            "Ask about biopsy to confirm the diagnosis.",
            "Discuss surgical or non-surgical removal options with your doctor.",
            "Arrange a follow-up skin check 3 months after treatment.",
        ],
    },
    "benign_keratosis": {
        "severity": "low",
        "urgency":  "low",
        "is_cancerous":   False,
        "is_precancerous": False,
        "description": (
            "A non-cancerous skin growth such as seborrheic keratosis. "
            "Generally harmless and does not require treatment."
        ),
        "symptoms": [
            "Waxy or wart-like appearance",
            "Brown, black, or tan color",
            "Stuck-on look",
        ],
        "risk_factors": [
            "Aging",
            "Genetics",
        ],
        "recommended_action": "No treatment required unless irritation occurs. Monitor for changes.",
        "precautions": [
            "Monitor the lesion for any sudden size or color change.",
            "Avoid aggressive scrubbing of the area.",
            "Use a moisturizer if the patch feels dry or itchy.",
            "See a dermatologist if the lesion becomes painful.",
        ],
        "actions": [
            "Schedule a routine dermatology check if you have not had one recently.",
            "Document the lesion with photos for future comparison.",
            "Request removal only if the lesion is cosmetically bothersome.",
            "Continue annual skin examinations.",
        ],
    },
    "dermatofibroma": {
        "severity": "low",
        "urgency":  "low",
        "is_cancerous":   False,
        "is_precancerous": False,
        "description": (
            "A benign skin nodule often caused by minor injury or insect bites. "
            "Usually harmless."
        ),
        "symptoms": [
            "Firm, small bump",
            "Brown or reddish color",
            "Dimple when pinched",
        ],
        "risk_factors": [
            "Minor skin trauma",
            "Insect bites",
        ],
        "recommended_action": "No treatment needed unless painful or changing.",
        "precautions": [
            "Avoid picking or scratching the nodule.",
            "Protect the area from repeated trauma.",
            "Use sunscreen on exposed skin.",
            "Visit a doctor if the nodule grows rapidly or becomes tender.",
        ],
        "actions": [
            "No urgent action required; routine monitoring is sufficient.",
            "Visit a dermatologist if the nodule changes or causes discomfort.",
            "Keep a photo record of the lesion every 6 months.",
            "Discuss excision with a doctor if the nodule is in an irritating location.",
        ],
    },
    "melanoma": {
        "severity": "high",
        "urgency":  "immediate",
        "is_cancerous":   True,
        "is_precancerous": False,
        "description": (
            "A serious and potentially life-threatening skin cancer that can spread "
            "rapidly to other parts of the body."
        ),
        "symptoms": [
            "Asymmetry in shape",
            "Irregular or blurred borders",
            "Multiple colors",
            "Diameter larger than 6mm",
            "Evolving size or shape",
        ],
        "risk_factors": [
            "Excessive UV exposure",
            "Fair skin",
            "Family history of melanoma",
            "Frequent sunburns",
        ],
        "recommended_action": "Seek immediate medical attention. Early diagnosis is critical.",
        "precautions": [
            "Avoid all unprotected sun and UV exposure immediately.",
            "Do not attempt any home treatment or removal.",
            "Keep the area clean and do not disturb the lesion.",
            "Inform close family members — melanoma has a hereditary component.",
        ],
        "actions": [
            "Seek a dermatologist or oncologist appointment within 48 hours.",
            "Request an urgent biopsy for histological confirmation.",
            "Discuss staging and imaging (dermoscopy, sentinel node biopsy) with your doctor.",
            "Contact a cancer support service for guidance and emotional support.",
        ],
    },
    "nevus": {
        "severity": "low",
        "urgency":  "low",
        "is_cancerous":   False,
        "is_precancerous": False,
        "description": (
            "A common benign mole composed of melanocytes. "
            "Usually harmless but should be monitored."
        ),
        "symptoms": [
            "Uniform color",
            "Round or oval shape",
            "Stable size over time",
        ],
        "risk_factors": [
            "Genetics",
            "Sun exposure",
        ],
        "recommended_action": "Monitor for any changes in size, color, or shape.",
        "precautions": [
            "Perform monthly self-examinations using the ABCDE rule.",
            "Apply sunscreen to moles regularly.",
            "Avoid tanning beds.",
            "See a dermatologist annually for a full-body skin check.",
        ],
        "actions": [
            "Photograph the mole today and every 3 months going forward.",
            "Schedule an annual dermatology visit for professional monitoring.",
            "Report immediately if you notice asymmetry, border changes, or color variation.",
            "Use the free mole-mapping apps or services available in your region.",
        ],
    },
    "vascular": {
        "severity": "low",
        "urgency":  "low",
        "is_cancerous":   False,
        "is_precancerous": False,
        "description": (
            "A benign lesion caused by blood vessel abnormalities, "
            "such as hemangiomas or angiomas."
        ),
        "symptoms": [
            "Red or purple color",
            "Small raised bumps",
            "Bleeds easily if injured",
        ],
        "risk_factors": [
            "Genetic predisposition",
            "Aging",
        ],
        "recommended_action": (
            "Typically harmless; consult a doctor if changes occur or bleeding persists."
        ),
        "precautions": [
            "Protect the lesion from accidental injury to prevent bleeding.",
            "Avoid harsh pressure or friction on the affected area.",
            "Apply sun protection to exposed lesions.",
            "Seek medical care promptly if the lesion bleeds or rapidly enlarges.",
        ],
        "actions": [
            "No urgent action is required if the lesion is stable.",
            "Consult a dermatologist if the lesion bleeds, itches, or grows rapidly.",
            "Ask about laser treatment options if the lesion is cosmetically concerning.",
            "Follow up with a doctor after any significant change.",
        ],
    },
}

_SEVERITY_TO_RISK = {"low": "Low", "medium": "Medium", "high": "High"}

_URGENCY_TO_MALIGNANCY = {
    "immediate": ("Likely Malignant", True),
    "moderate":  ("Uncertain",        False),
    "low":       ("Likely Benign",    False),
}

_CONFIDENCE_THRESHOLDS = [
    (0.85, "high",     "The model is highly confident in this prediction. The result is considered reliable."),
    (0.65, "medium",   "The model has moderate confidence. A dermatologist review is recommended to confirm."),
    (0.55, "low",      "Confidence is below average. This result may be unreliable. Verify clinically."),
    (0.0,  "very low", "Confidence is very low. This result should be treated as inconclusive and verified clinically."),
]

# ── Report dataclass ──────────────────────────────────────────────────────────

@dataclass
class Report:
    prediction:             str
    confidence_pct:         float
    confidence_level:       str
    confidence_assessment:  str
    risk_level:             str
    risk_description:       str
    is_cancerous:           bool
    is_precancerous:        bool
    malignancy_label:       str
    malignancy_description: str
    condition_summary:      str
    symptoms:               list
    risk_factors:           list
    urgency:                str
    precautions:            list
    recommended_actions:    list

    def to_dict(self) -> dict:
        return asdict(self)


# ── JSON history storage ──────────────────────────────────────────────────────

_history_lock = threading.Lock()


def _read_history_file() -> list:
    """Read all scans from prediction_history.json. Returns a list."""
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _write_history_file(scans: list) -> None:
    """Overwrite prediction_history.json with the given list."""
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(scans, f, indent=2, ensure_ascii=False)


def _session_id() -> str:
    sid = session.get("sid")
    if not sid:
        import secrets
        sid = secrets.token_hex(16)
        session["sid"] = sid
    return sid


def _load_history(session_id: str) -> list:
    with _history_lock:
        all_scans = _read_history_file()
    return [s for s in all_scans if s.get("session_id") == session_id]


def _save_scan(session_id: str, result: dict) -> None:
    with _history_lock:
        all_scans = _read_history_file()
        # Auto-increment id based on global max
        next_id = max((s.get("id", 0) for s in all_scans), default=0) + 1
        record = {
            "id":          next_id,
            "session_id":  session_id,
            "timestamp":   result["timestamp"],
            "prediction":  result["prediction"],
            "confidence":  result["confidence"],
            "all_probs":   result["all_probs"],
            "all_probs_named": result.get("all_probs_named", {}),
            "classes":     result.get("classes", CLASS_NAMES),
            "image":       result.get("image", ""),
        }
        all_scans.append(record)
        _write_history_file(all_scans)


def _delete_scan(session_id: str, scan_id: int) -> bool:
    with _history_lock:
        all_scans = _read_history_file()
        original_len = len(all_scans)
        all_scans = [
            s for s in all_scans
            if not (s.get("session_id") == session_id and s.get("id") == scan_id)
        ]
        if len(all_scans) == original_len:
            return False
        _write_history_file(all_scans)
    return True


def _clear_history(session_id: str) -> None:
    with _history_lock:
        all_scans = _read_history_file()
        all_scans = [s for s in all_scans if s.get("session_id") != session_id]
        _write_history_file(all_scans)


# ── Model ─────────────────────────────────────────────────────────────────────

_model       = None
_model_lock  = threading.Lock()
_model_error = None


def load_model_once():
    global _model, _model_error
    with _model_lock:
        if _model is not None:
            return _model
        path = os.environ.get("MODEL_PATH", "skin_cancer_model1.keras")
        if not os.path.exists(path):
            _model_error = f"Model file not found at: {path}"
            raise FileNotFoundError(_model_error)
        logger.info(f"Loading model from {path}")
        try:
            _model = tf.keras.models.load_model(path)
            logger.info("Model loaded successfully.")
        except Exception as e:
            _model_error = str(e)
            raise
        return _model


# ── Image helpers ─────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_image(raw_bytes: bytes) -> tuple:
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()
        img = Image.open(io.BytesIO(raw_bytes))
    except Exception:
        return None, "Could not open image. Ensure it is a valid, uncorrupted image file."

    if img.format not in {"JPEG", "PNG", "BMP", "WEBP", "GIF"}:
        return None, f"Unsupported image format: {img.format}."

    if img.width < 100 or img.height < 100:
        return None, (
            f"Image too small ({img.width}×{img.height}px). "
            "Please provide a clear close-up photo of at least 100×100 pixels."
        )

    return img, None


def preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE, Image.LANCZOS)
    arr   = np.array(image, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def apply_temperature_scaling(raw_probs: np.ndarray, temperature: float = 1.5) -> np.ndarray:
    logits = np.log(np.clip(raw_probs, 1e-10, 1.0))
    scaled = logits / temperature
    exp    = np.exp(scaled - np.max(scaled))
    probs  = exp / exp.sum()
    return np.clip(probs / probs.sum(), 0.0, 1.0)


# ── Report builder ─────────────────────────────────────────────────────────────

def build_report(prediction: str, confidence: float, _all_probs=None) -> Report:
    info = DISEASE_INFO.get(prediction, {})

    conf_pct   = round(confidence * 100, 1)
    conf_level = "very low"
    conf_msg   = "Confidence is very low. This result should be treated as inconclusive."
    for threshold, level, message in _CONFIDENCE_THRESHOLDS:
        if confidence >= threshold:
            conf_level = level
            conf_msg   = message
            break

    confidence_assessment = (
        f"The model predicted '{prediction.replace('_', ' ')}' with {conf_pct}% confidence "
        f"({conf_level} reliability). {conf_msg}"
    )

    risk_level = _SEVERITY_TO_RISK.get(info.get("severity", "low"), "Low")
    risk_description_map = {
        "Low":    "This condition is generally benign and poses minimal immediate health risk.",
        "Medium": "This condition carries moderate risk and warrants prompt medical evaluation.",
        "High":   "This condition is high-risk. Immediate professional medical attention is strongly advised.",
    }
    risk_description = risk_description_map[risk_level]

    urgency = info.get("urgency", "low")
    malignancy_label, is_cancerous = _URGENCY_TO_MALIGNANCY.get(urgency, ("Likely Benign", False))
    if info.get("is_cancerous", False):
        is_cancerous     = True
    if info.get("is_precancerous", False):
        malignancy_label = "Precancerous"

    malignancy_description = (
        f"{info.get('description', '')} {info.get('recommended_action', '')}"
    ).strip()

    symptoms_str    = ", ".join(info.get("symptoms", []))
    risk_factor_str = ", ".join(info.get("risk_factors", []))
    condition_summary = (
        f"{info.get('description', 'No description available.')} "
        f"Common symptoms include: {symptoms_str or 'not specified'}. "
        f"Key risk factors: {risk_factor_str or 'not specified'}."
    )

    return Report(
        prediction            = prediction,
        confidence_pct        = conf_pct,
        confidence_level      = conf_level,
        confidence_assessment = confidence_assessment,
        risk_level            = risk_level,
        risk_description      = risk_description,
        is_cancerous          = is_cancerous,
        is_precancerous       = info.get("is_precancerous", False),
        malignancy_label      = malignancy_label,
        malignancy_description= malignancy_description,
        condition_summary     = condition_summary,
        symptoms              = info.get("symptoms", []),
        risk_factors          = info.get("risk_factors", []),
        urgency               = urgency,
        precautions           = info.get("precautions", ["Consult a dermatologist for personalised advice."]),
        recommended_actions   = info.get("actions", ["Schedule a dermatology appointment as soon as possible."]),
    )


# ── HTML report renderer ───────────────────────────────────────────────────────

def render_report_html(report: Report, item: dict = None) -> str:
    prediction      = report.prediction.replace("_", " ").title()
    conf_pct        = report.confidence_pct
    risk_level      = report.risk_level
    malignancy      = report.malignancy_label
    is_cancerous    = report.is_cancerous
    is_precancerous = report.is_precancerous

    timestamp = ""
    if item and item.get("timestamp"):
        try:
            dt = datetime.fromisoformat(item["timestamp"].replace("Z", "+00:00"))
            timestamp = dt.strftime("%d %B %Y, %H:%M UTC")
        except Exception:
            timestamp = item["timestamp"]
    else:
        timestamp = datetime.utcnow().strftime("%d %B %Y, %H:%M UTC")

    risk_colors = {"Low": "#4ade80", "Medium": "#ffb830", "High": "#ff4d6d"}
    risk_color  = risk_colors.get(risk_level, "#ffb830")

    img_html = ""
    img_b64  = (item or {}).get("image", "")
    if img_b64:
        img_html = f'<img src="data:image/jpeg;base64,{img_b64}" alt="Lesion image" class="scan-img">'

    prec_items = "".join(f"<li>{p}</li>" for p in report.precautions)
    act_items  = "".join(f"<li>{a}</li>" for a in report.recommended_actions)

    all_probs_named = {}
    if item:
        if item.get("all_probs_named"):
            all_probs_named = item["all_probs_named"]
        elif item.get("all_probs") and item.get("classes"):
            all_probs_named = dict(zip(item["classes"], item["all_probs"]))

    prob_rows = ""
    if all_probs_named:
        for cls, prob in sorted(all_probs_named.items(), key=lambda x: x[1], reverse=True):
            pct     = round(prob * 100, 1)
            bar_col = risk_color if cls == report.prediction else "#2d4a35"
            prob_rows += f"""
            <tr>
              <td>{cls.replace("_", " ").title()}</td>
              <td><div class="prob-bar-wrap"><div class="prob-bar" style="width:{pct}%;background:{bar_col};"></div></div></td>
              <td class="prob-pct">{pct}%</td>
            </tr>"""

    malignancy_color = "#ff4d6d" if is_cancerous else ("#ffb830" if malignancy in ("Uncertain", "Precancerous") else "#4ade80")

    alert_html = ""
    if is_cancerous:
        alert_html = '<div class="alert-box"><span class="alert-icon">⚠️</span><span>This scan detected a potentially malignant lesion. Please seek immediate medical attention from a qualified dermatologist or oncologist.</span></div>'
    elif is_precancerous:
        alert_html = '<div class="alert-box precancerous"><span class="alert-icon">⚠️</span><span>A precancerous lesion was detected. Please consult a dermatologist promptly to discuss treatment options.</span></div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>DermaScan AI Report — {prediction}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');
  *,*::before,*::after{{box-sizing:border-box;margin:0;padding:0;}}
  body{{font-family:'DM Sans',sans-serif;background:#f5f7f5;color:#1a2e1e;font-size:14px;line-height:1.6;}}
  .page{{max-width:820px;margin:0 auto;background:#fff;min-height:100vh;}}
  .header{{background:#040a06;padding:30px 48px 26px;display:flex;align-items:center;justify-content:space-between;gap:20px;}}
  .header-brand{{display:flex;align-items:center;gap:12px;}}
  .header-logo{{width:38px;height:38px;background:linear-gradient(135deg,#22c55e,#10b981);border-radius:11px;display:flex;align-items:center;justify-content:center;}}
  .brand-name{{font-family:'Syne',sans-serif;font-size:19px;font-weight:700;color:#eef5f0;}}
  .header-meta{{text-align:right;}}
  .header-meta .report-label{{font-size:10px;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:#4ade80;margin-bottom:3px;}}
  .header-meta .report-date{{font-size:12px;color:#7da98a;font-weight:300;}}
  .hero{{background:linear-gradient(135deg,#040a06 0%,#0d1f11 100%);padding:34px 48px 30px;border-bottom:3px solid {risk_color};display:flex;gap:30px;align-items:flex-start;}}
  .scan-img{{width:110px;height:110px;object-fit:cover;border-radius:14px;border:2px solid rgba(255,255,255,.1);flex-shrink:0;}}
  .hero-info{{flex:1;}}
  .risk-badge{{display:inline-flex;align-items:center;gap:5px;padding:3px 13px;border-radius:100px;font-size:10.5px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;margin-bottom:10px;background:rgba(255,255,255,.06);color:{risk_color};border:1px solid {risk_color}40;}}
  .prediction-name{{font-family:'Syne',sans-serif;font-size:30px;font-weight:800;letter-spacing:-.5px;color:#eef5f0;margin-bottom:10px;}}
  .conf-row{{display:flex;align-items:center;gap:10px;margin-bottom:8px;}}
  .conf-label{{font-size:11.5px;color:#7da98a;flex-shrink:0;}}
  .conf-track{{flex:1;height:5px;background:rgba(255,255,255,.06);border-radius:100px;overflow:hidden;}}
  .conf-fill{{height:100%;border-radius:100px;background:linear-gradient(90deg,#4ade80,#22d3ee);width:{conf_pct}%;}}
  .conf-pct{{font-size:12.5px;font-weight:600;color:#4ade80;flex-shrink:0;}}
  .malignancy-row{{display:inline-flex;align-items:center;gap:7px;margin-top:3px;}}
  .m-dot{{width:7px;height:7px;border-radius:50%;background:{malignancy_color};box-shadow:0 0 5px {malignancy_color}80;}}
  .m-label{{font-size:12.5px;font-weight:600;color:#eef5f0;}}
  .body{{padding:34px 48px;}}
  .section{{margin-bottom:26px;}}
  .section-title{{font-family:'Syne',sans-serif;font-size:10.5px;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:#2d6b3a;margin-bottom:13px;padding-bottom:7px;border-bottom:1px solid #e5ede7;display:flex;align-items:center;gap:7px;}}
  .section-title .dot{{width:5px;height:5px;border-radius:50%;background:#4ade80;}}
  .info-grid{{display:grid;grid-template-columns:1fr 1fr;gap:10px;}}
  .info-block{{background:#f5f7f5;border-radius:11px;padding:14px 16px;border:1px solid #e5ede7;}}
  .info-block-label{{font-size:9.5px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:#7da98a;margin-bottom:7px;}}
  .info-block-value{{font-size:12.5px;color:#1a2e1e;line-height:1.65;}}
  .risk-pill{{display:inline-flex;align-items:center;gap:4px;padding:2px 11px;border-radius:100px;font-size:10.5px;font-weight:700;background:{risk_color}18;color:{risk_color};border:1px solid {risk_color}40;margin-bottom:5px;}}
  .prob-table{{width:100%;border-collapse:collapse;}}
  .prob-table td{{padding:6px 0;vertical-align:middle;}}
  .prob-table td:first-child{{width:170px;font-size:12px;color:#3a5c42;padding-right:12px;}}
  .prob-bar-wrap{{background:#e5ede7;border-radius:100px;height:7px;overflow:hidden;}}
  .prob-bar{{height:100%;border-radius:100px;}}
  .prob-pct{{width:50px;text-align:right;font-size:11.5px;font-weight:600;color:#1a2e1e;padding-left:10px;}}
  .styled-list{{list-style:none;display:flex;flex-direction:column;gap:7px;}}
  .styled-list li{{display:flex;align-items:flex-start;gap:9px;font-size:12.5px;color:#3a5c42;line-height:1.6;}}
  .styled-list li::before{{content:'';width:5px;height:5px;border-radius:50%;background:#4ade80;flex-shrink:0;margin-top:7px;}}
  .action-list{{counter-reset:action-counter;}}
  .action-list li{{counter-increment:action-counter;}}
  .action-list li::before{{content:counter(action-counter);width:17px;height:17px;border-radius:50%;background:#040a06;color:#4ade80;font-size:8.5px;font-weight:700;display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:2px;}}
  .alert-box{{background:#fff5f6;border:1px solid #ffb3be;border-radius:11px;padding:13px 16px;font-size:12.5px;color:#8b1a2a;line-height:1.6;margin-bottom:24px;display:flex;gap:9px;align-items:flex-start;}}
  .alert-box.precancerous{{background:#fff8ed;border-color:#f5d08a;color:#7a5200;}}
  .alert-icon{{font-size:15px;flex-shrink:0;}}
  .footer{{background:#040a06;padding:22px 48px;text-align:center;}}
  .footer p{{font-size:11px;color:#2d4a35;line-height:1.7;}}
  .footer .gen-info{{font-size:10px;color:#1a2e1e;margin-top:7px;}}
  @media print{{body{{background:#fff;}}.page{{max-width:100%;}}.header,.hero,.footer{{-webkit-print-color-adjust:exact;print-color-adjust:exact;}}}}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div class="header-brand">
      <div class="header-logo">
        <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a10 10 0 1 0 0 20A10 10 0 0 0 12 2z"/><circle cx="12" cy="12" r="3"/></svg>
      </div>
      <div class="brand-name">DermaScan AI</div>
    </div>
    <div class="header-meta">
      <div class="report-label">Clinical Report</div>
      <div class="report-date">{timestamp}</div>
    </div>
  </div>
  <div class="hero">
    {img_html}
    <div class="hero-info">
      <div class="risk-badge">● {risk_level} Risk</div>
      <div class="prediction-name">{prediction}</div>
      <div class="conf-row">
        <div class="conf-label">Confidence</div>
        <div class="conf-track"><div class="conf-fill"></div></div>
        <div class="conf-pct">{conf_pct}%</div>
      </div>
      <div class="malignancy-row">
        <div class="m-dot"></div>
        <div class="m-label">{malignancy}</div>
      </div>
    </div>
  </div>
  <div class="body">
    {alert_html}
    <div class="section">
      <div class="section-title"><span class="dot"></span>Assessment overview</div>
      <div class="info-grid">
        <div class="info-block">
          <div class="info-block-label">Confidence assessment</div>
          <div class="info-block-value">{report.confidence_assessment}</div>
        </div>
        <div class="info-block">
          <div class="info-block-label">Risk level</div>
          <div class="risk-pill">● {risk_level} Risk</div>
          <div class="info-block-value">{report.risk_description}</div>
        </div>
        <div class="info-block">
          <div class="info-block-label">Malignancy status</div>
          <div class="malignancy-row" style="margin-bottom:5px;">
            <div class="m-dot"></div>
            <div class="m-label" style="color:#1a2e1e;">{malignancy}</div>
          </div>
          <div class="info-block-value">{report.malignancy_description}</div>
        </div>
        <div class="info-block">
          <div class="info-block-label">Condition summary</div>
          <div class="info-block-value">{report.condition_summary}</div>
        </div>
      </div>
    </div>
    {f'<div class="section"><div class="section-title"><span class="dot"></span>Probability breakdown</div><table class="prob-table">{prob_rows}</table></div>' if prob_rows else ''}
    <div class="section">
      <div class="section-title"><span class="dot"></span>Precautions</div>
      <ul class="styled-list">{prec_items}</ul>
    </div>
    <div class="section">
      <div class="section-title"><span class="dot"></span>Recommended actions</div>
      <ul class="styled-list action-list">{act_items}</ul>
    </div>
  </div>
  <div class="footer">
    <p>This AI-generated report is for educational and informational purposes only. It does not constitute medical advice, diagnosis, or treatment. Always seek the advice of a qualified dermatologist or physician.</p>
    <p class="gen-info">Generated by DermaScan AI · {timestamp}</p>
  </div>
</div>
</body>
</html>"""


# ── App startup ────────────────────────────────────────────────────────────────

with app.app_context():
    try:
        load_model_once()
    except Exception as e:
        logger.warning(f"Model not loaded at startup: {e}")


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return send_from_directory(".", "index.html")


@app.route("/health")
def health():
    model_ok = _model is not None
    return jsonify({
        "status":       "ok" if model_ok else "degraded",
        "model_ready":  model_ok,
        "model_error":  _model_error,
        "history_file": os.path.exists(HISTORY_PATH),
    }), 200 if model_ok else 503


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"}), 415

    raw_bytes = file.read()
    if len(raw_bytes) > MAX_FILE_SIZE_MB * 1024 * 1024:
        return jsonify({"error": f"File exceeds {MAX_FILE_SIZE_MB} MB limit."}), 413

    image, err = validate_image(raw_bytes)
    if err:
        return jsonify({"error": err}), 422

    try:
        model = load_model_once()
    except Exception as e:
        return jsonify({"error": f"Model unavailable: {e}"}), 503

    try:
        img_tensor  = preprocess(image)
        raw_probs   = model.predict(img_tensor, verbose=0)[0]
        temperature = float(os.environ.get("TEMP_SCALE", "1.5"))
        cal_probs   = apply_temperature_scaling(raw_probs, temperature)
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        return jsonify({"error": "Model inference failed."}), 500

    predicted_idx   = int(np.argmax(cal_probs))
    predicted_class = CLASS_NAMES[predicted_idx]
    confidence      = float(cal_probs[predicted_idx])

    if confidence < 0.30:
        return jsonify({
            "error": "inconclusive",
            "message": (
                "The model could not identify a recognisable skin lesion in this image. "
                "Please upload a clear, close-up photo of the affected skin area."
            ),
            "max_confidence": round(confidence, 4),
        }), 422

    img_b64   = base64.b64encode(raw_bytes).decode("utf-8")
    all_probs = [round(float(p), 6) for p in cal_probs]
    report    = build_report(predicted_class, confidence, all_probs)

    result = {
        "timestamp":       datetime.utcnow().isoformat() + "Z",
        "image":           img_b64,
        "prediction":      predicted_class,
        "confidence":      round(confidence, 4),
        "all_probs":       all_probs,
        "all_probs_named": {cls: round(float(p), 6) for cls, p in zip(CLASS_NAMES, cal_probs)},
        "classes":         CLASS_NAMES,
        "report":          report.to_dict(),
        "is_high_risk":    predicted_class in HIGH_RISK_CLASSES,
        "is_cancerous":    predicted_class in CANCEROUS_CLASSES,
        "is_precancerous": predicted_class in PRECANCEROUS_CLASSES,
    }

    try:
        _save_scan(_session_id(), result)
    except Exception as e:
        logger.warning(f"Could not save scan to history: {e}")

    return jsonify(result)


@app.route("/report", methods=["POST"])
def report_endpoint():
    body = request.get_json(silent=True)
    if not body:
        return jsonify({"error": "JSON body required."}), 400

    prediction = body.get("prediction", "")
    if prediction not in CLASS_NAMES:
        return jsonify({"error": f"Unknown prediction class: '{prediction}'."}), 400

    try:
        confidence = float(body.get("confidence", 0.0))
    except (TypeError, ValueError):
        return jsonify({"error": "'confidence' must be a float."}), 400

    return jsonify(build_report(prediction, confidence).to_dict())


@app.route("/report/download", methods=["POST"])
def download_report_from_data():
    body = request.get_json(silent=True)
    if not body:
        return jsonify({"error": "JSON body required."}), 400

    prediction = body.get("prediction", "")
    if prediction not in CLASS_NAMES:
        return jsonify({"error": f"Unknown prediction class: '{prediction}'."}), 400

    try:
        confidence = float(body.get("confidence", 0.0))
    except (TypeError, ValueError):
        return jsonify({"error": "'confidence' must be a float."}), 400

    all_probs = body.get("all_probs", [])
    report    = build_report(prediction, confidence, all_probs)
    item = {
        "timestamp":       body.get("timestamp", ""),
        "image":           body.get("image", ""),
        "all_probs":       all_probs,
        "all_probs_named": body.get("all_probs_named") or dict(zip(CLASS_NAMES, all_probs)),
        "classes":         body.get("classes", CLASS_NAMES),
    }
    html  = render_report_html(report, item)
    fname = f"dermascan_report_{prediction}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.html"
    return Response(html, mimetype="text/html",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.route("/report/download/<int:scan_id>", methods=["GET"])
def download_report_from_history(scan_id: int):
    sid = _session_id()
    history = _load_history(sid)
    item = next((s for s in history if s.get("id") == scan_id), None)
    if not item:
        return jsonify({"error": "Scan not found."}), 404

    prediction = item["prediction"]
    confidence = item["confidence"]
    all_probs  = item["all_probs"]

    if prediction not in CLASS_NAMES:
        return jsonify({"error": f"Unknown class in history: '{prediction}'."}), 400

    report = build_report(prediction, confidence, all_probs)
    html   = render_report_html(report, item)
    fname  = f"dermascan_report_{prediction}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.html"
    return Response(html, mimetype="text/html",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.route("/disease_info", methods=["GET"])
def disease_info_endpoint():
    return jsonify(DISEASE_INFO)


@app.route("/history")
def get_history():
    return jsonify(_load_history(_session_id()))


@app.route("/history/export")
def export_history():
    history = _load_history(_session_id())
    export_payload = {
        "exported_at": datetime.utcnow().isoformat() + "Z",
        "count": len(history),
        "scans": history,
    }
    filename = f"dermascan_history_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    return Response(
        json.dumps(export_payload, indent=2, ensure_ascii=False),
        mimetype="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.route("/history/clear", methods=["POST"])
def clear_history():
    _clear_history(_session_id())
    return jsonify([])


@app.route("/history/<int:scan_id>", methods=["DELETE"])
def delete_history_item(scan_id: int):
    deleted = _delete_scan(_session_id(), scan_id)
    if not deleted:
        return jsonify({"error": "Scan not found or already deleted."}), 404
    return jsonify(_load_history(_session_id()))


if app.debug:
    @app.route("/debug", methods=["POST"])
    def debug_endpoint():
        file       = request.files["file"]
        raw_bytes  = file.read()
        image, err = validate_image(raw_bytes)
        if err:
            return jsonify({"error": err}), 422
        img_tensor  = preprocess(image)
        model       = load_model_once()
        raw_probs   = model.predict(img_tensor, verbose=0)[0]
        temperature = float(os.environ.get("TEMP_SCALE", "1.5"))
        cal_probs   = apply_temperature_scaling(raw_probs, temperature)
        return jsonify({
            "raw_probs": {cls: round(float(p), 6) for cls, p in zip(CLASS_NAMES, raw_probs)},
            "cal_probs": {cls: round(float(p), 6) for cls, p in zip(CLASS_NAMES, cal_probs)},
            "sum_raw":   float(sum(raw_probs)),
            "sum_cal":   float(sum(cal_probs)),
            "predicted": CLASS_NAMES[int(np.argmax(cal_probs))],
        })


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))