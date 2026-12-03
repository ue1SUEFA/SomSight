"""Offline backup demo: a local web page with the same model as the bot.

Use it if there is no internet in the room (the Telegram bot needs internet).
  python -m app.web_demo      then open http://127.0.0.1:5000
"""
import os
import sys
from pathlib import Path

from flask import Flask, render_template_string, request
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.bot import answer_for  # noqa: E402  (same wording as the bot)
from src.inference import Predictor  # noqa: E402

predictor = Predictor(ROOT / os.getenv("MODEL_PATH", "models/best.pt"))
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>SomSight</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{font-family:system-ui,sans-serif;max-width:560px;margin:40px auto;padding:0 16px;font-size:18px}
button{font-size:18px;padding:8px 18px}.ans{font-size:32px;font-weight:700;margin:24px 0 8px}
table{border-collapse:collapse;font-size:14px}td{padding:2px 10px}</style></head><body>
<h1>SomSight</h1>
<form method="post" enctype="multipart/form-data">
  <input type="file" name="photo" accept="image/*" capture="environment" required>
  <button>Recognize</button></form>
{% if text %}<div class="ans" role="status" aria-live="polite">{{ text }}</div>
<p>confidence {{ '%.1f' % (conf*100) }}% (threshold {{ '%.0f' % (thr*100) }}%)</p>
<table>{% for c, p in probs %}<tr><td>{{ c }}</td><td>{{ '%.1f' % (p*100) }}%</td></tr>{% endfor %}</table>
{% endif %}</body></html>"""


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template_string(PAGE)
    f = request.files.get("photo")
    try:
        img = Image.open(f.stream)
        img.load()
    except (UnidentifiedImageError, OSError, AttributeError):
        return render_template_string(PAGE, text="Not an image - please upload a photo.",
                                      conf=0, thr=predictor.threshold, probs=[])
    r = predictor.predict(img)
    text, _ = answer_for(r)
    probs = sorted(r["probs"].items(), key=lambda kv: -kv[1])[:5]
    return render_template_string(PAGE, text=text, conf=r["confidence"],
                                  thr=predictor.threshold, probs=probs)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
