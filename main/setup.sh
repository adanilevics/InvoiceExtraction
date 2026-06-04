#!/bin/bash
# Invoice Extractor - Setup Script
# Run this once to set up the environment

cd "$(dirname "$0")"

echo "Setting up virtual environment..."
python3 -m venv venv --without-pip
curl -s https://bootstrap.pypa.io/get-pip.py | venv/bin/python3

echo "Installing dependencies..."
venv/bin/pip install anthropic pdf2image openpyxl pillow

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next step: set your API key then run the extractor"
echo "  export ANTHROPIC_API_KEY=your-key-here"
echo "  bash run.sh"
