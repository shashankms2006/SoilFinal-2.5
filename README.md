# Soil Health Analysis Project

Complete soil health analysis system with AI-powered crop recommendations using Gemini 2.5 Flash.

## Features
- 🌱 Soil health card PDF extraction
- 🤖 AI crop recommendations (95.66% training, 93.39% validation accuracy)
- 🌾 Gemini 2.5 Flash integration
- 🌤️ Real-time weather data
- 🏪 Live market prices
- 📊 Comprehensive analysis

## Quick Setup

```bash
git clone https://github.com/shashankms2006/SoilFinal-2.5.git
cd SoilFinal-2.5
pip install -r requirements.txt
python recommendation_training.py  # Generate ML model
streamlit run "streamlit app.py"   # Run application
```

## Requirements
- Python 3.8+
- Gemini API key (set in .env file)
- All dependencies in requirements.txt

## Usage
1. Upload soil health card PDF
2. Enter location and land area
3. Get AI recommendations and Gemini analysis
4. View detailed farming plans and revenue projections

## Model Performance
- Training Accuracy: 95.66%
- Validation Accuracy: 93.39%
- Dataset: 18,079 samples, 40 crops
- Algorithm: RandomForest (300 trees)