#!/bin/bash
# Invoice Extractor - Run Script
# Usage: bash run.sh

# Navigate to the script's directory
cd "$(dirname "$0")"

# Use the local virtual environment Python
PYTHON="./venv/bin/python3"

# Check venv exists
if [ ! -f "$PYTHON" ]; then
    echo "❌ Virtual environment not found. Run setup.sh first."
    exit 1
fi

# Run extractor on all three folders
$PYTHON extractor.py --folder ../1lvl ../2lvl ../3lvl --output ./output
