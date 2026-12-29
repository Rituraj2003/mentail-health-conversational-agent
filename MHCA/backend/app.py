from datetime import datetime, timedelta, timezone
from functools import wraps
import os
import pickle
import re
import secrets
import sqlite3

from flask import Flask, g, jsonify, request
from flask_cors import CORS
from groq import Groq
import jwt
import nltk
from nltk.corpus import stopwords
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_local_env():
    """Load key=value pairs from a nearby .env file without external dependencies."""
    candidates = [
        os.path.join(BASE_DIR, ".env"),
        os.path.abspath(os.path.join(BASE_DIR, "..", ".env")),
        os.path.abspath(os.path.join(BASE_DIR, "..", "..", ".env")),
    ]
    for env_path in candidates:
        if not os.path.isfile(env_path):
            continue
        with open(env_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
        break


_load_local_env()

app = Flask(__name__)
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*")
CORS(app, resources={r"/*": {"origins": CORS_ORIGINS}})

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
JWT_SECRET = os.environ.get("JWT_SECRET") or secrets.token_hex(32)
JWT_EXPIRY_HOURS = int(os.environ.get("JWT_EXPIRY_HOURS", "24"))
DB_PATH = os.environ.get("MHCA_DB_PATH", os.path.join(BASE_DIR, "mhca.db"))
MAX_MESSAGE_CHARS = 2000

client = Groq(api_key=GROQ_API_KEY, timeout=15.0) if GROQ_API_KEY else None

MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
VEC_PATH = os.path.join(BASE_DIR, "model", "vectorizer.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
with open(VEC_PATH, "rb") as f:
    vectorizer = pickle.load(f)

# -----------------------------------------------
# DATABASE & JWT AUTHENTICATION
# -----------------------------------------------
def _get_db():
    """Return a per-request SQLite connection with Row dict-like access."""
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def _close_db(_exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    """Create users and chat_messages tables if they do not exist."""
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                session_id TEXT NOT NULL,
                message TEXT NOT NULL,
                prediction TEXT NOT NULL,
                reply TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            );

            CREATE INDEX IF NOT EXISTS idx_chat_user_session
            ON chat_messages(user_id, session_id, id);
            """
        )
        conn.commit()
    finally:
        conn.close()


init_db()


def _create_jwt(user_row):
    """Issue a signed HS256 JWT containing user identity and expiration."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_row["id"]),
        "email": user_row["email"],
        "name": user_row["name"],
        "iat": now,
        "exp": now + timedelta(hours=JWT_EXPIRY_HOURS),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm="HS256")


def require_auth(fn):
    """Protect endpoints by validating the Authorization Bearer JWT."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return jsonify({"error": "Authentication required"}), 401

        token = auth_header.split(" ", 1)[1].strip()
        if not token:
            return jsonify({"error": "Authentication required"}), 401

        try:
            payload = jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
            g.current_user = {
                "id": int(payload["sub"]),
                "email": payload["email"],
                "name": payload["name"],
            }
        except jwt.ExpiredSignatureError:
            return jsonify({"error": "Session expired. Please log in again."}), 401
        except (jwt.InvalidTokenError, KeyError, ValueError):
            return jsonify({"error": "Invalid authentication token"}), 401

        return fn(*args, **kwargs)

    return wrapper


def _load_session_history(user_id, session_id, limit=None):
    """Fetch conversation turns for a specific authenticated user and session."""
    db = _get_db()
    if limit is not None:
        rows = db.execute(
            """
            SELECT message, prediction, reply FROM (
                SELECT id, message, prediction, reply
                FROM chat_messages
                WHERE user_id = ? AND session_id = ?
                ORDER BY id DESC
                LIMIT ?
            ) ORDER BY id ASC
            """,
            (user_id, session_id, limit),
        ).fetchall()
    else:
        rows = db.execute(
            """
            SELECT message, prediction, reply
            FROM chat_messages
            WHERE user_id = ? AND session_id = ?
            ORDER BY id ASC
            """,
            (user_id, session_id),
        ).fetchall()
    return [dict(r) for r in rows]


def _save_chat_turn(user_id, session_id, message, prediction, reply):
    """Persist a single chat turn in SQLite."""
    db = _get_db()
    db.execute(
        """
        INSERT INTO chat_messages (user_id, session_id, message, prediction, reply, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, session_id, message, prediction, reply, datetime.now(timezone.utc).isoformat()),
    )
    db.commit()


# -----------------------------------------------
# TEXT CLEANING (matches train_phase1.py)
# -----------------------------------------------
nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))
NEGATIONS = {"not", "no", "never", "none", "nobody", "nothing", "neither", "nor"}
KEYWORD_NEGATIONS = NEGATIONS | {"don't", "dont", "cannot", "can't", "cant", "won't", "wont"}
SUICIDAL_RISK_THRESHOLD = 0.25
SUICIDAL_CONFIDENT_THRESHOLD = 0.40
SUICIDAL_MARGIN_THRESHOLD = 0.15


def clean_text(text):
    """Normalize text while retaining negation tokens for TF-IDF inference."""
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [w for w in words if w not in stop_words or w in NEGATIONS]
    return " ".join(words)


# -----------------------------------------------
# HYBRID EMOTION DETECTION
# Ordered by clinical risk priority: Suicidal checked first
# -----------------------------------------------
KEYWORD_EMOTION_MAP = {
    "Suicidal": [
        "want to die", "end my life", "kill myself", "no reason to live",
        "don't want to be here", "better off dead", "suicide", "suicidal",
    ],
    "Depression": [
        "hopeless", "worthless", "no point", "give up", "empty", "numb",
        "nothing matters", "tired of everything", "pointless", "depressed",
        "miserable", "crying", "no motivation", "not feeling good",
        "not feeling well", "feeling low", "feeling down", "don't feel good",
        "no energy", "falling apart", "drifting apart", "no one cares",
        "nobody cares", "feel lost", "feeling lost", "not happy", "unhappy",
        "feel disconnected", "feel numb", "not feeling like doing anything",
        "not feelin like doing anything", "don't feel like doing anything",
        "no interest in anything", "can't get out of bed",
    ],
    "Anxiety": [
        "anxious", "nervous", "panic", "scared", "fear", "worried", "worry",
        "overthinking", "terrified", "dread", "uneasy", "restless", "tense",
        "afraid", "can't stop thinking", "freaking out", "spiraling",
    ],
    "Stress": [
        "stressed", "overwhelmed", "deadline", "pressure", "burned out",
        "exhausted", "workload", "falling behind", "can't cope", "frustrated",
        "so much going on", "can't keep up", "swamped", "haven't slept",
    ],
}

SHORT_VAGUE_REPLIES = {
    "yes", "yeah", "yup", "no", "nope", "same", "idk", "not really",
    "kind of", "maybe", "a little", "a bit", "i guess", "i don't know",
    "always", "sometimes", "still", "true",
}

POSITIVE_OR_CLOSING_TOKENS = {
    "fine", "good", "great", "better", "okay", "ok", "thanks", "thank",
    "bye", "goodbye", "happy", "awesome", "relieved", "calm",
}

EMOTION_TONE_GUIDANCE = {
    "Depression": "warm, gentle, validating",
    "Anxiety": "calm, grounding, reassuring",
    "Stress": "practical empathy, help them feel heard",
    "Suicidal": "very careful, non-judgmental, safety-focused, and share crisis helpline encouragement",
    "Bipolar": "steady, non-reactive, supportive",
    "Personality disorder": "patient, respectful, consistent, non-judgmental",
    "Normal": "friendly, open, curious",
}

FALLBACK_REPLIES = {
    "Depression": "I hear you, and I'm here with you. Can you tell me more about what's been going on?",
    "Anxiety": "That sounds really overwhelming. Take a breath — I'm listening. What's worrying you most?",
    "Stress": "That's a lot to carry. Let's take it one step at a time. What's been weighing on you most?",
    "Suicidal": "I'm really glad you're talking to me. You don't have to face this alone—please consider reaching out to a local crisis helpline or someone you trust. Are you safe right now?",
    "Bipolar": "Thank you for sharing that with me. I'm here to listen—what has been feeling strongest for you right now?",
    "Personality disorder": "I'm glad you opened up about this. Take your time—what's been weighing on you most today?",
    "Normal": "I'm here and listening. What's on your mind?",
}

REPORT_INSIGHTS = {
    "Suicidal": "User showed signs of distress. Immediate attention recommended.",
    "Depression": "User mostly expressed low mood and emotional heaviness.",
    "Anxiety": "User showed signs of worry and overthinking.",
    "Stress": "User appears to be under pressure or workload stress.",
    "Bipolar": "User expressed notable mood or energy fluctuations.",
    "Personality disorder": "User expressed recurring interpersonal or identity distress.",
    "Normal": "User appears emotionally stable overall.",
}


def _has_negated_suicidal_phrase(tokens):
    """Detect explicit self-reassurance like 'not suicidal' or 'do not want to die'."""
    for idx, tok in enumerate(tokens):
        if tok == "suicidal" and idx > 0 and tokens[idx - 1] in KEYWORD_NEGATIONS:
            return True
    phrase = " ".join(tokens)
    return any(p in phrase for p in ("not want to die", "dont want to die", "don't want to die"))


def _is_negated_occurrence(tokens, start_idx):
    """Return True if a negation token appears within 2 words before start_idx."""
    lookback = tokens[max(0, start_idx - 2) : start_idx]
    return any(t in KEYWORD_NEGATIONS for t in lookback)


def _matches_keyword(text_lower, tokens, kw):
    """Match multi-word phrases or single words while respecting nearby negation."""
    normalized_phrase = " ".join(tokens)
    if " " in kw:
        if kw not in text_lower and kw not in normalized_phrase:
            return False
        kw_tokens = kw.split()
        if kw_tokens[0] in KEYWORD_NEGATIONS:
            return True
        for idx in range(len(tokens) - len(kw_tokens) + 1):
            if tokens[idx : idx + len(kw_tokens)] == kw_tokens and not _is_negated_occurrence(tokens, idx):
                return True
        return False

    return any(tok == kw and not _is_negated_occurrence(tokens, idx) for idx, tok in enumerate(tokens))


def _has_negated_emotion(tokens, target_emotion):
    """Return True if user explicitly negated a single-word keyword for target_emotion."""
    keywords = KEYWORD_EMOTION_MAP.get(target_emotion, [])
    single_words = {kw for kw in keywords if " " not in kw}
    return any(
        tok in single_words and _is_negated_occurrence(tokens, idx)
        for idx, tok in enumerate(tokens)
    )


def detect_emotion(text, model_prediction, history, model_probs=None, class_labels=None):
    """Run hybrid detection: explicit crisis rules, calibrated P(Suicidal) breaker, keywords, context memory."""
    text_lower = str(text).lower()
    tokens = re.findall(r"[a-z']+", text_lower)
    negated_suicide = _has_negated_suicidal_phrase(tokens)

    # Step A1: Explicit Suicidal crisis keywords (highest clinical priority)
    if not negated_suicide:
        for kw in KEYWORD_EMOTION_MAP["Suicidal"]:
            if _matches_keyword(text_lower, tokens, kw):
                return "Suicidal"

    # Step B1: Non-crisis explicit emotion keywords (Depression, Anxiety, Stress)
    keyword_emotion = None
    for emotion in ("Depression", "Anxiety", "Stress"):
        for kw in KEYWORD_EMOTION_MAP[emotion]:
            if _matches_keyword(text_lower, tokens, kw):
                keyword_emotion = emotion
                break
        if keyword_emotion:
            break

    # Step A2: Probabilistic Risk Threshold (Safety Circuit Breaker at P(Suicidal) >= 0.25)
    if model_probs is not None and class_labels is not None and not negated_suicide:
        ranked = sorted(zip(class_labels, model_probs), key=lambda x: x[1], reverse=True)
        prob_map = dict(ranked)
        p_suicidal = float(prob_map.get("Suicidal", 0.0))
        top_prob = float(ranked[0][1])
        in_top_two = any(lbl == "Suicidal" for lbl, _ in ranked[:2])

        if model_prediction == "Suicidal" or p_suicidal >= 0.50:
            return "Suicidal"
        if p_suicidal >= SUICIDAL_CONFIDENT_THRESHOLD and keyword_emotion is None:
            return "Suicidal"
        if (
            p_suicidal >= SUICIDAL_RISK_THRESHOLD
            and in_top_two
            and (top_prob - p_suicidal) <= SUICIDAL_MARGIN_THRESHOLD
            and keyword_emotion is None
        ):
            return "Suicidal"

    if keyword_emotion:
        return keyword_emotion

    # Step C: Short/vague reply -> carry last non-Normal emotion from context
    if len(tokens) <= 5 and history:
        normalized_phrase = " ".join(tokens)
        has_positive_or_closing = any(tok in POSITIVE_OR_CLOSING_TOKENS for tok in tokens)
        is_vague = (
            normalized_phrase in SHORT_VAGUE_REPLIES
            or any(v in normalized_phrase for v in SHORT_VAGUE_REPLIES if " " in v)
            or (len(tokens) <= 2 and not has_positive_or_closing)
        )
        if is_vague and not has_positive_or_closing:
            last_emotion = history[-1].get("prediction", "Normal")
            if last_emotion != "Normal":
                return last_emotion

    # Step D: Calibrated ML model prediction (unless user explicitly negated that emotion)
    if model_prediction in KEYWORD_EMOTION_MAP and _has_negated_emotion(tokens, model_prediction):
        return "Normal"
    return model_prediction


def generate_report(history):
    """Aggregate mood distribution, start/end trend, safety alerts, and session insight."""
    if not history:
        return {"message": "No data available"}

    emotion_count = {}
    timeline = []

    for chat_item in history:
        emo = chat_item["prediction"]
        emotion_count[emo] = emotion_count.get(emo, 0) + 1
        timeline.append(emo)

    total = len(history)
    emotion_percent = {k: round((v / total) * 100, 2) for k, v in emotion_count.items()}
    dominant_emotion = max(emotion_count, key=emotion_count.get)

    window = max(1, total // 3)
    start_slice = timeline[:window]
    end_slice = timeline[-window:]

    def most_common(lst):
        return max(set(lst), key=lst.count)

    suicidal_alerts = emotion_count.get("Suicidal", 0)
    risk_flag = suicidal_alerts > 0
    insight_key = "Suicidal" if risk_flag else dominant_emotion
    insight = REPORT_INSIGHTS.get(insight_key, REPORT_INSIGHTS["Normal"])

    return {
        "total_messages": total,
        "emotion_distribution": emotion_percent,
        "dominant_emotion": dominant_emotion,
        "start_emotion": most_common(start_slice),
        "end_emotion": most_common(end_slice),
        "risk_flag": risk_flag,
        "safety_alerts": suicidal_alerts,
        "insight": insight,
    }


def generate_groq_reply(user_message, emotion, history):
    """Generate an emotion-conditioned response via Groq LLM with safe fallback."""
    tone_guidance = EMOTION_TONE_GUIDANCE.get(emotion, EMOTION_TONE_GUIDANCE["Normal"])
    system_prompt = (
        "You are MindBridge, a compassionate and emotionally intelligent mental health support chatbot.\n\n"
        "Your role:\n"
        "- Listen deeply and respond with genuine empathy\n"
        "- Never give generic or scripted-sounding replies\n"
        "- Always acknowledge what the user actually said\n"
        "- Ask ONE thoughtful follow-up question at the end\n"
        "- Keep responses to 2-4 sentences — concise but warm\n"
        "- Never diagnose, never prescribe, never give medical advice\n"
        "- If the user seems suicidal or in crisis, gently encourage them to reach out to a helpline\n\n"
        f"The user's current emotional state has been detected as: {emotion}\n"
        f"Guide your tone to be: {tone_guidance}."
    )

    messages = [{"role": "system", "content": system_prompt}]
    for item in history[-6:]:
        messages.append({"role": "user", "content": item["message"]})
        messages.append({"role": "assistant", "content": item["reply"]})
    messages.append({"role": "user", "content": user_message})

    if client is None:
        return FALLBACK_REPLIES.get(emotion, "I'm here with you. Can you tell me more?")

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            max_tokens=250,
            temperature=0.7,
        )
        content = response.choices[0].message.content
        return content.strip() if content else FALLBACK_REPLIES.get(emotion, "I'm here with you.")
    except Exception as e:
        print(f"Groq error: {e}")
        return FALLBACK_REPLIES.get(emotion, "I'm here with you. Can you tell me more?")


# -----------------------------------------------
# AUTH ROUTES
# -----------------------------------------------
@app.route("/signup", methods=["POST"])
def signup():
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))

    if not name or not email or "@" not in email:
        return jsonify({"error": "Valid name and email are required"}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400

    db = _get_db()
    try:
        cursor = db.execute(
            "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (name, email, generate_password_hash(password), datetime.now(timezone.utc).isoformat()),
        )
        db.commit()
    except sqlite3.IntegrityError:
        return jsonify({"error": "An account with this email already exists"}), 409

    return jsonify({
        "message": "Account created successfully",
        "user": {"id": cursor.lastrowid, "name": name, "email": email},
    }), 201


@app.route("/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))

    if not email or not password:
        return jsonify({"error": "Email and password are required"}), 400

    db = _get_db()
    user = db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if user is None or not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Invalid email or password"}), 401

    token = _create_jwt(user)
    return jsonify({
        "token": token,
        "user": {"id": user["id"], "name": user["name"], "email": user["email"]},
    })


@app.route("/me", methods=["GET"])
@require_auth
def get_me():
    return jsonify({"user": g.current_user})


# -----------------------------------------------
# PROTECTED CHAT, REPORT & RESET ROUTES
# -----------------------------------------------
@app.route("/chat", methods=["POST"])
@require_auth
def chat():
    try:
        data = request.get_json(silent=True)
        if not data or not str(data.get("message", "")).strip():
            return jsonify({"error": "No message provided"}), 400

        user_message = str(data["message"]).strip()
        if len(user_message) > MAX_MESSAGE_CHARS:
            return jsonify({"error": f"Message exceeds {MAX_MESSAGE_CHARS} characters"}), 400

        session_id = str(data.get("session_id") or "default").strip()[:64] or "default"
        user_id = g.current_user["id"]
        recent_history = _load_session_history(user_id, session_id, limit=10)

        cleaned = clean_text(user_message)
        vec = vectorizer.transform([cleaned])
        model_prediction = model.predict(vec)[0]

        class_labels = getattr(model, "classes_", None)
        model_probs = model.predict_proba(vec)[0] if hasattr(model, "predict_proba") else None
        suicidal_prob = (
            round(float(dict(zip(class_labels, model_probs)).get("Suicidal", 0.0)), 4)
            if model_probs is not None and class_labels is not None
            else None
        )

        prediction = detect_emotion(
            user_message, model_prediction, recent_history, model_probs, class_labels
        )
        reply = generate_groq_reply(user_message, prediction, recent_history)

        _save_chat_turn(user_id, session_id, user_message, prediction, reply)

        return jsonify({
            "session_id": session_id,
            "user_message": user_message,
            "model_prediction": model_prediction,
            "prediction": prediction,
            "suicidal_probability": suicidal_prob,
            "reply": reply,
        })
    except Exception as e:
        print(f"Chat error: {e}")
        return jsonify({"error": "Internal server error"}), 500


@app.route("/report", methods=["GET"])
@require_auth
def get_report():
    session_id = str(request.args.get("session_id") or "default").strip()[:64] or "default"
    history = _load_session_history(g.current_user["id"], session_id)
    return jsonify(generate_report(history))


@app.route("/reset", methods=["POST"])
@require_auth
def reset_session():
    data = request.get_json(silent=True) or {}
    session_id = str(data.get("session_id") or "default").strip()[:64] or "default"
    db = _get_db()
    db.execute(
        "DELETE FROM chat_messages WHERE user_id = ? AND session_id = ?",
        (g.current_user["id"], session_id),
    )
    db.commit()
    return jsonify({"status": "reset", "session_id": session_id})


@app.route("/", methods=["GET"])
def home():
    return "Backend is running"


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode)
