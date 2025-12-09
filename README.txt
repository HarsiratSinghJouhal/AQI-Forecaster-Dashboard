AQI Prediction Dashboard Project
Student Name: Harsirat Singh Jouhal, Adeshveer Singh, Saksham Sharma, Yash Kumar Singh, Vaibhav Mehta
------------------------------------------------------------------------------------------------------

Overview:
This project uses Deep Learning (LSTM) and Statistical Models (ARIMA) to predict Air Quality Index (AQI).
It includes a training notebook and an interactive Streamlit dashboard.

Folder Contents:
1. app.py: The source code for the interactive dashboard.
2. AQI_Training.ipynb: The notebook used to train the models and generate plots.
3. city_day.csv: The dataset used for training.
4. Pre-trained Artifacts: lstm_aqi_model.keras, scaler.pkl, and comparison CSVs.

------------------------------------------------------------------------------------------------------
HOW TO RUN THE DASHBOARD
------------------------------------------------------------------------------------------------------

Step 1: Install Dependencies
Open your terminal/command prompt in this folder and run:
   pip install -r requirements.txt

Step 2: Launch the App
Run the following command:
   streamlit run app.py

Step 3: View
The dashboard will automatically open in your default web browser.
---------------------------------------------------------
Troubleshooting:
- If you see a "File Not Found" error, ensure your terminal is cd'd into this specific folder.
- If the browser does not open, click the "Local URL" link shown in the terminal (e.g., http://localhost:8501).