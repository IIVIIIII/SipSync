#!/bin/bash
cd "$(dirname "$0")"
export PATH="$PWD/venv/bin:$PATH"
set -a; [ -f .env ] && source .env; set +a
exec ./venv/bin/python -W ignore app.py
