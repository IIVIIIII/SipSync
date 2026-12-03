---
title: SipSync
emoji: 🍸
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Turn any song into a cocktail recipe based on its mood
---

# SipSync GUI

Flask web app for SipSync. Type a song, and it:

1. Finds a 30-second preview with the iTunes Search API (no key needed)
2. Predicts the song's mood mix with a YAMNet + TCN model trained on MTG-Jamendo
3. Asks OpenAI (`gpt-4o-mini`) for a cocktail that matches those moods

## Run locally

```bash
python3.11 -m venv venv
./venv/bin/pip install -r requirements.txt
./venv/bin/pip install --no-deps keras-tcn==3.5.7
echo "OPENAI_API_KEY=sk-..." > .env
./run.sh
```

Then open http://localhost:8080. Requires `ffmpeg` (`brew install ffmpeg`).

## Deploy (Hugging Face Spaces)

This folder is a ready-to-use Docker Space. Add `OPENAI_API_KEY` as a secret in the Space settings.
Optional variables: `PER_IP_LIMIT` (cocktails per visitor per hour, default 5) and `DAILY_LIMIT` (site-wide per day, default 300).
