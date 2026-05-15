# Smart Cycling — MDA Group 25

Predictive analytics platform for Flemish cycling infrastructure
using the AWV fietstellingen dataset.

## Setup
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

## Structure
- src/data    — CyclingDataLoader (ingestion + merging)
- src/features — feature engineering
- src/models  — ML pipeline
- dashboard/  — Shiny for Python app
- notebooks/  — EDA