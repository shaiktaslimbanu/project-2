SOIL DETECTION USING MOBILE APP - FRONTEND + BACKEND

FILES:
- app.py -> backend Flask code
- templates/index.html -> frontend HTML page
- static/style.css -> frontend CSS design
- requirements.txt -> install libraries

KEEP THESE DATASETS IN THE SAME FOLDER AS app.py:
- train_data folder
- Crop_recommendation.csv
- DATASET - Sheet1.csv

HOW TO RUN:
1. Open CMD in this folder
2. Install libraries:
   python -m pip install -r requirements.txt
3. Run project:
   python app.py
4. Open browser and go to:
   http://127.0.0.1:5000

PROJECT FLOW:
Frontend:
- User uploads soil image
- User clicks Predict Result
- Result shown on screen

Backend:
- Python reads image
- Soil model predicts soil type
- Crop model predicts crop
- Water data is shown from dataset

NOTE:
This is a simple student project demo version.
