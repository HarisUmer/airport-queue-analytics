#!/bin/bash
# Step 1: Install dependencies
if [ ! -f "requirements.txt" ]; then
  echo "requirements.txt not found!"
  exit 1
fi

pip install -r requirements.txt

# Step 2: Run the script
if [ "$#" -eq 0 ]; then
  echo "Usage: ./bash.sh <input_video_path>"
  exit 1
fi

python3.11 script.py "$1"