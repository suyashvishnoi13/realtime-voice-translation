!pip install transformers
from flask import Flask, render_template, request, jsonify
from transformers import (
    MBartForConditionalGeneration,
    MBart50TokenizerFast,
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
)
import torch
import os

app = Flask(__name__)

# -----------------------------
# Device configuration
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Model paths and configurations
# -----------------------------
model_paths = {
    "de": {
        "name": "German",
        "path": r"C:\Users\Suyash Vishnoi\mlproject\german",  # local fine-tuned MBART
        "type": "mbart",
        "tgt": "de_DE",
        "use_api": False,
    },
    "hi": {
        "name": "Hindi",
        "path": r"C:\Users\Suyash Vishnoi\mlproject\opus_mt_en_hi_local",  # local Marian
        "type": "marian",
        "tgt": None,
        "use_api": False,
    },
    "fr": {
        "name": "French",
        "path": "facebook/mbart-large-50-many-to-many-mmt",  # ✅ use Hugging Face API
        "type": "mbart",
        "tgt": "fr_XX",
        "use_api": True,
    },
}

# Cache for loaded models
loaded = {}


# -----------------------------
# Model Loading Function
# -----------------------------
def load_model(lang):
    cfg = model_paths[lang]
    print(f"🔹 Loading {cfg['name']} model...")

    if cfg["type"] == "mbart":
        tokenizer = MBart50TokenizerFast.from_pretrained(
            cfg["path"],
            local_files_only=not cfg["use_api"]
        )
        model = MBartForConditionalGeneration.from_pretrained(
            cfg["path"],
            local_files_only=not cfg["use_api"]
        ).to(device)
        tokenizer.src_lang = "en_XX"
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            cfg["path"],
            local_files_only=not cfg["use_api"]
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            cfg["path"],
            local_files_only=not cfg["use_api"]
        ).to(device)

    loaded[lang] = (tokenizer, model)
    print(f"✅ Loaded {cfg['name']} model successfully.")


# -----------------------------
# Flask Routes
# -----------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/translate", methods=["POST"])
def translate():
    data = request.get_json()
    text = data.get("text", "").strip()
    lang = data.get("lang", "hi")

    if not text:
        return jsonify({"translation": ""})

    # Load model if not cached yet
    if lang not in loaded:
        load_model(lang)

    tokenizer, model = loaded[lang]
    cfg = model_paths[lang]

    inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)

    if cfg["type"] == "mbart":
        tgt_id = tokenizer.lang_code_to_id[cfg["tgt"]]
        outputs = model.generate(**inputs, forced_bos_token_id=tgt_id, max_length=80)
    else:
        outputs = model.generate(**inputs, max_length=80)

    translated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"🟢 {cfg['name']} Translation: {translated}")
    return jsonify({"translation": translated})


# -----------------------------
# Run app (Local + Render Compatible)
# -----------------------------
if __name__ == "__main__":
    from waitress import serve
    port = int(os.environ.get("PORT", 5000))
    print(f"🚀 Starting app on port {port} (device: {device})...")
    serve(app, host="0.0.0.0", port=port)
