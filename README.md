# Intelligent Financial Anomaly Detection System

## Overview

The Intelligent Financial Anomaly Detection System is an AI-powered application designed to identify suspicious financial transactions using a combination of rule-based logic, machine learning models, and explainable insights. The system provides an interactive dashboard for analyzing transaction patterns and detecting high-risk activities in real time.

## Features

* Rule-based anomaly detection for identifying suspicious transaction patterns
* Machine learning-based anomaly scoring using classification models
* Combined risk scoring system for improved accuracy
* Explainable AI insights for each flagged transaction
* Interactive dashboard with visual analytics (histograms, pie charts, scatter plots)
* Support for CSV upload, manual entry, and synthetic data generation
* Downloadable results for further analysis

## Tech Stack

* Python
* Streamlit
* Pandas and NumPy
* Scikit-learn
* Plotly

## Project Structure

```
finguard-ai/
│── app.py
│── utils.py
│── detector.py
│── ml_model.py
│── ai_explainer.py
│── requirements.txt
│── README.md
```

## How It Works

1. Input transaction data via CSV upload, manual entry, or sample dataset
2. Apply rule-based checks (e.g., high amount, unusual time, foreign location)
3. Run machine learning model to detect anomalies
4. Combine rule-based and ML scores into a unified risk score
5. Generate human-readable explanations for each transaction
6. Visualize results through interactive charts and dashboards

## Installation

Clone the repository:

```
git clone https://github.com/YOUR_USERNAME/finguard-ai.git
cd finguard-ai
```

Install dependencies:

```
pip install -r requirements.txt
```

Run the application:

```
streamlit run app.py
```

## Usage

* Upload a transaction dataset or use the sample data option
* Analyze transactions to detect anomalies
* Review risk scores and AI-generated explanations
* Download processed results as CSV

## Deployment

This application can be deployed on:

* Hugging Face Spaces
* Streamlit Cloud
* Docker-based environments

## Future Improvements

* Integration with real-time financial data streams
* Advanced anomaly detection using deep learning
* REST API for external system integration
* User authentication and role-based access
* Enhanced explainability using large language models

## License

This project is licensed under the MIT License.

## Author

Developed as part of an AI-driven financial analytics project.
