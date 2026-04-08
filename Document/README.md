# 🛡️ Intelligent Financial Anomaly Detection System

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
├── app.py                 # Main Streamlit dashboard
├── requirements.txt
├── core/
│   ├── __init__.py
│   ├── utils.py           # Data cleaning & sample generation
│   ├── detector.py        # Rule-based anomaly detection
│   ├── ml_model.py        # Isolation Forest ML model
│   └── ai_explainer.py    # Logic-based explanation generator
```

## Features
- CSV upload or manual transaction entry
- Hybrid detection: rule-based + Isolation Forest
- Combined risk scoring (0-1)
- AI-generated plain-language explanations
- Interactive Plotly charts
- CSV export of results
