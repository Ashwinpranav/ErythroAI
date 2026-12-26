============================================================
  AnaDetect — AI-Based Anaemia Risk Assessment System
  Setup Guide
============================================================

STEP 1 — FOLDER PLACEMENT
──────────────────────────
Place this AnaDetect_Web folder inside your project root:

  Anaemia_Early_Detection\
  ├── 01_Datasets\
  ├── 03_Models\           ← must have all 5 .pkl files
  ├── 04_Figures\
  └── AnaDetect_Web\       ← this folder
      ├── app.py
      ├── requirements.txt
      ├── static\
      └── templates\


STEP 2 — REQUIRED MODEL FILES in 03_Models\
────────────────────────────────────────────
  random_forest_model.pkl
  svm_model.pkl
  svm_scaler.pkl
  hybrid_stacking_meta_model.pkl
  hybrid_stacking_best_threshold.pkl


STEP 3 — INSTALL DEPENDENCIES
───────────────────────────────
Open terminal / command prompt inside AnaDetect_Web\ and run:

  pip install -r requirements.txt

This installs Flask, NumPy, pandas, scikit-learn, SHAP, openpyxl.


STEP 4 — RUN THE APPLICATION
──────────────────────────────
  python app.py

Then open your browser at:
  http://127.0.0.1:5000


NOTES
──────
• SHAP explainability requires the anemia_preprocessed.csv dataset
  to be present at 01_Datasets\anemia_preprocessed.csv
• If SHAP is not installed, all other features still work normally
• The server runs in debug mode — do NOT use in production as-is
• Python 3.11 is fully supported
============================================================
