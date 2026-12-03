from openai import OpenAI
from flask import Flask, request, render_template
import random
import os
import re
import subprocess
import soundfile as sf
import tensorflow as tf
import tensorflow_hub as hub
import utils as u
from googleapiclient.discovery import build

app = Flask(__name__)

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY")
)

# Define the mood-based ingredients
tastes = {
    "Happy": ["Completely Sweet"],
    "Positive": ["Mildy Sweet","Fruity"],
    "Love": ["Luscious", "Creamy", "Sugary Sweet"],
    "Romatic": ["Fatty", "Nutty", "Floral"],
    "Energetic": ["Spicy", "Sweet", "Carbonation", "Salty", "Sour"],
    "Party": ["Carbonation","Citrusy", "Spicy"],
    "Relaxing": ["Light Alcohol", "Umami", "Earthy", "Refreshing", "Mildly Sweet"],
    "Calm":["Mild Herbal", "Earthy", "Creamy"],
    "Sad": ["Bitter-Sweet", "Sour", "Stronger Alcohol"],
    "Melancholic": ["Tangy", "Sour", "Minty", "Savory"]
}

{'mood/theme---happy': 0,
 'mood/theme---positive': 1,
 'mood/theme---love': 2,
 'mood/theme---romantic': 3,
 'mood/theme---energetic': 4,
 'mood/theme---party': 5,
 'mood/theme---relaxing': 6,
 'mood/theme---calm': 7,
 'mood/theme---sad': 8,
 'mood/theme---melancholic': 9}

# YouTube API key
YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY")

# File paths
OUTPUT_FOLDER = os.path.join(os.path.expanduser("~"), "Downloads", "1song2preds")
MP3_PATH = os.path.join(OUTPUT_FOLDER, "song.mp3")
WAV_PATH = os.path.join(OUTPUT_FOLDER, "song.wav")

# Model paths
model_path = "yamnet_model.json"
model_weights = "yamnet.weights.h5"

# Flask route
@app.route('/', methods=['GET', 'POST'])
def index():
    recipe = None
    if request.method == 'POST':
        song_title = request.form.get('song')
        if song_title:
            # Step 1: Get YouTube URL
            youtube_url = search_youtube(song_title)
            if youtube_url:
                # Step 2: Download MP3
                download_song(youtube_url, OUTPUT_FOLDER)
                # Step 3: Convert to WAV
                convert_mp3_to_wav(MP3_PATH, WAV_PATH)
                # Step 4: Predict mood with YAMNet
                preds = predict_song(WAV_PATH)

                # Convert predictions to a dictionary of mood → percentage
                mood_scores = {mood: round(score * 100, 2) for mood, score in zip(tastes.keys(), preds[0])}
                mood_percentages = ", ".join([f"{k}: {v}%" for k, v in mood_scores.items()])
                
                # Step 5: Send to OpenAI
                recipe = generate_cocktail_recipe(mood_percentages)

    return render_template('index.html', recipe=recipe, tastes=tastes)


# Recipe generation
def generate_cocktail_recipe(mood_percentages):
    prompt = (
        "Generate a very short cocktail recipe referencing this chart of moods:\n"
        + "\n".join([f"{k}: {v}" for k, v in tastes.items()]) +
        f"\n\nUse this mood mix to guide the flavor profile:\n{mood_percentages}.\n"
        "Please return a cocktail name, a short list of ingredients, and quick instructions."
    )

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=400,
        temperature=0.7
    )

    # Print full raw response for debugging
    print("=== Raw OpenAI Response ===")
    print(completion)

    recipe = completion.choices[0].message.content.strip()
    recipe = re.sub(r"(^|\n)([A-Za-z\s]+)", r'\1<strong class="cocktail-name">\2</strong>', recipe, count=1)
    return recipe

# YouTube search
def search_youtube(song_name):
    youtube = build('youtube', 'v3', developerKey=YOUTUBE_API_KEY)
    response = youtube.search().list(q=song_name, part='snippet', type='video', maxResults=1).execute()
    if response['items']:
        return f"https://www.youtube.com/watch?v={response['items'][0]['id']['videoId']}"
    return None

# MP3 download
def download_song(youtube_url, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    if os.path.exists(MP3_PATH):
        os.remove(MP3_PATH)
    subprocess.run([
        "yt-dlp", "-f", "bestaudio", "--extract-audio", "--audio-format", "mp3",
        "-o", MP3_PATH, youtube_url
    ], check=True)

# MP3 to WAV conversion
def convert_mp3_to_wav(mp3_path, wav_path):
    subprocess.run(["ffmpeg", "-i", mp3_path, "-ac", "1", "-ar", "16000", wav_path], check=True)

# Load model
def load_model():
    return u.reload_tcn(model_path, model_weights, 'adam', 'sparse_categorical_crossentropy', ["accuracy"])

# Predict
def predict_song(wav_path):
    model = load_model()
    audio, sr = sf.read(wav_path)
    sample_rate = 16000
    input_shape = (29 * sample_rate,)
    x_args = [audio, False, sample_rate]
    dataset = u.create_dataset(u.wav_generator, x_args, input_shape)

    yamnet = hub.load('https://tfhub.dev/google/yamnet/1')
    dataset = dataset.map(lambda x, y: (u.extract_yamnet_embedding(x, yamnet), y)).batch(1)
    preds = model.predict(dataset.prefetch(tf.data.AUTOTUNE))
    print(preds)
    return preds

# Main runner — for testing outside of Flask
if __name__ == "__main__":
    app.run(debug=True, port=8080)
