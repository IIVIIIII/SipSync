import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from collections import defaultdict, deque

import numpy as np
import soundfile as sf
import tensorflow as tf
import tensorflow_hub as hub
from flask import Flask, render_template, request
from openai import OpenAI

import utils as u

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# Mood -> flavor chart. Order matches the model's output classes.
tastes = {
    "Happy": ["Completely Sweet"],
    "Positive": ["Mildly Sweet", "Fruity"],
    "Love": ["Luscious", "Creamy", "Sugary Sweet"],
    "Romantic": ["Fatty", "Nutty", "Floral"],
    "Energetic": ["Spicy", "Sweet", "Carbonation", "Salty", "Sour"],
    "Party": ["Carbonation", "Citrusy", "Spicy"],
    "Relaxing": ["Light Alcohol", "Umami", "Earthy", "Refreshing", "Mildly Sweet"],
    "Calm": ["Mild Herbal", "Earthy", "Creamy"],
    "Sad": ["Bitter-Sweet", "Sour", "Stronger Alcohol"],
    "Melancholic": ["Tangy", "Sour", "Minty", "Savory"],
}

SAMPLE_RATE = 16000
CLIP_SAMPLES = 29 * SAMPLE_RATE  # the model listens to 29 seconds

# ---------------------------------------------------------------------------
# Models: load once at startup instead of on every request
# ---------------------------------------------------------------------------
mood_model = u.reload_tcn(
    os.path.join(BASE_DIR, "yamnet_model.json"),
    os.path.join(BASE_DIR, "yamnet.weights.h5"),
    "adam", "sparse_categorical_crossentropy", ["accuracy"],
)
yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
predict_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Rate limiting (protects the OpenAI credit on a public site)
# ---------------------------------------------------------------------------
PER_IP_LIMIT = int(os.environ.get("PER_IP_LIMIT", 5))       # per hour
DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", 300))       # whole site, per day
ip_hits = defaultdict(deque)
daily_hits = deque()
rate_lock = threading.Lock()


def client_ip():
    forwarded = request.headers.get("X-Forwarded-For", "")
    return forwarded.split(",")[0].strip() if forwarded else request.remote_addr


def check_rate_limit(ip):
    now = time.time()
    with rate_lock:
        hits = ip_hits[ip]
        while hits and now - hits[0] > 3600:
            hits.popleft()
        while daily_hits and now - daily_hits[0] > 86400:
            daily_hits.popleft()
        if len(daily_hits) >= DAILY_LIMIT:
            return "SipSync has poured all its drinks for today. Come back tomorrow!"
        if len(hits) >= PER_IP_LIMIT:
            return "You've had a few already. Try again in an hour!"
        hits.append(now)
        daily_hits.append(now)
    return None


# ---------------------------------------------------------------------------
# Song lookup: 30-second preview from the iTunes Search API (no key needed)
# ---------------------------------------------------------------------------
def find_song(query):
    url = "https://itunes.apple.com/search?" + urllib.parse.urlencode(
        {"term": query, "entity": "song", "limit": 1}
    )
    with urllib.request.urlopen(url, timeout=10) as resp:
        results = json.load(resp).get("results", [])
    if not results or not results[0].get("previewUrl"):
        return None
    r = results[0]
    return {
        "title": r.get("trackName"),
        "artist": r.get("artistName"),
        "artwork": (r.get("artworkUrl100") or "").replace("100x100", "300x300"),
        "preview_url": r["previewUrl"],
    }


def load_preview_audio(preview_url):
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "preview.m4a")
        wav = os.path.join(tmp, "preview.wav")
        urllib.request.urlretrieve(preview_url, src)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", src,
             "-ac", "1", "-ar", str(SAMPLE_RATE), wav],
            check=True,
        )
        audio, _ = sf.read(wav, dtype="float32")
    if len(audio) < CLIP_SAMPLES:
        audio = np.pad(audio, (0, CLIP_SAMPLES - len(audio)))
    return audio[:CLIP_SAMPLES]


# ---------------------------------------------------------------------------
# Mood prediction
# ---------------------------------------------------------------------------
def predict_moods(audio):
    dataset = u.create_dataset(u.wav_generator, [audio, False, SAMPLE_RATE], (CLIP_SAMPLES,))
    dataset = dataset.map(lambda x, y: (u.extract_yamnet_embedding(x, yamnet), y)).batch(1)
    with predict_lock:
        preds = mood_model.predict(dataset, verbose=0)[0]
    return {mood: round(float(p) * 100, 1) for mood, p in zip(tastes.keys(), preds)}


# ---------------------------------------------------------------------------
# Recipe generation
# ---------------------------------------------------------------------------
# Each mood belongs to a "vibe" that sets the cocktail name's font and color on the page
VIBES = {
    "Happy": "sunny", "Positive": "sunny",
    "Love": "romantic", "Romantic": "romantic",
    "Energetic": "party", "Party": "party",
    "Relaxing": "chill", "Calm": "chill",
    "Sad": "moody", "Melancholic": "moody",
}


def top_vibe(moods):
    return VIBES[max(moods, key=moods.get)]


def generate_cocktail_recipe(moods, song):
    chart = "\n".join(f"{k}: {', '.join(v)}" for k, v in tastes.items())
    mix = ", ".join(f"{k}: {v}%" for k, v in moods.items())
    top = ", ".join(k for k, _ in sorted(moods.items(), key=lambda kv: -kv[1])[:2])
    prompt = (
        f'The song is "{song["title"]}" by {song["artist"]}. Its strongest moods are {top}.\n\n'
        "Create a short cocktail recipe using this chart of moods and the flavors they map to:\n"
        f"{chart}\n\nUse this mood mix to guide the flavor profile:\n{mix}\n\n"
        "Give the cocktail a creative name of 2 to 4 words that captures the song's vibe and mood. "
        "It can nod to the song's title or imagery, but don't just repeat the title.\n\n"
        'Respond with JSON: {"name": string, "ingredients": [string], "instructions": [string]}. '
        "Keep it to at most 6 ingredients and 5 short steps."
    )
    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        max_tokens=400,
        temperature=0.7,
    )
    return json.loads(completion.choices[0].message.content)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    ctx = {"recipe": None, "song": None, "moods": None, "vibe": None, "error": None, "query": ""}
    if request.method == "POST":
        query = (request.form.get("song") or "").strip()[:200]
        ctx["query"] = query
        if not query:
            return render_template("index.html", **ctx)

        error = check_rate_limit(client_ip())
        if error:
            ctx["error"] = error
            return render_template("index.html", **ctx), 429

        try:
            song = find_song(query)
            if not song:
                ctx["error"] = "Couldn't find that song. Try adding the artist name."
                return render_template("index.html", **ctx)
            moods = predict_moods(load_preview_audio(song["preview_url"]))
            ctx.update(song=song, moods=moods, vibe=top_vibe(moods),
                       recipe=generate_cocktail_recipe(moods, song))
        except Exception:
            app.logger.exception("Failed to make cocktail")
            ctx["error"] = "Something went wrong mixing that one. Please try again."
    return render_template("index.html", **ctx)


if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 8080)))
