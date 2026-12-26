"""
ErythroAI — AI-Based Anaemia Risk Assessment System
"""
import os
os.environ['LOKY_MAX_CPU_COUNT'] = '4'

try:
    import joblib.externals.loky.backend.context as _loky_ctx
    # Return the core count directly instead of calling the missing 'wmic'
    _loky_ctx._count_physical_cores = lambda: (os.cpu_count() or 4, None)
except Exception:
    pass

import os
import io
import warnings
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# ─── SHAP: robust import ──────────────────────────────────────────────────
SHAP_AVAILABLE = False
_shap_import_error = None
try:
    import shap as _shap_module
    assert hasattr(_shap_module, 'KernelExplainer'), "KernelExplainer missing"
    assert hasattr(_shap_module, 'kmeans'),           "kmeans missing"
    import shap
    SHAP_AVAILABLE = True
    print(f"SHAP {shap.__version__} loaded successfully.")
except AssertionError as e:
    _shap_import_error = f"shap API mismatch: {e}"
    print(f"SHAP import warning: {_shap_import_error}")
except Exception as e:
    _shap_import_error = str(e)
    print(f"SHAP not available: {e}")
    print("  Run:  pip install shap>=0.46.0")

app = Flask(__name__)

# ─── PATHS ────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, '..', '03_Models')
DATA_PATH   = os.path.join(BASE_DIR, '..', '01_Datasets', 'anemia_preprocessed.csv')

FEATURE_COLS = ['Gender', 'Age', 'RBC', 'PCV', 'MCV', 'MCH', 'MCHC']
TARGET_COL   = 'Decision_Class'

# ─── FIX: Rebuild LogisticRegression (sklearn >= 1.5 compatibility) ───────
def _rebuild_lr(old_model):
    from sklearn.linear_model import LogisticRegression
    if not isinstance(old_model, LogisticRegression):
        return old_model
    new_lr = LogisticRegression(max_iter=1000, random_state=42)
    for attr in ('coef_', 'intercept_', 'classes_', 'n_features_in_',
                 'n_iter_', 'feature_names_in_'):
        if hasattr(old_model, attr):
            setattr(new_lr, attr, getattr(old_model, attr))
    print(f"  LR rebuilt OK.  coef_={new_lr.coef_}  intercept_={new_lr.intercept_}")
    return new_lr

# ─── LOAD MODELS ──────────────────────────────────────────────────────────
print("Loading models...")
MODELS_LOADED = False
try:
    rf_model    = joblib.load(os.path.join(MODELS_DIR, 'random_forest_model.pkl'))
    svm_model   = joblib.load(os.path.join(MODELS_DIR, 'svm_model.pkl'))
    svm_scaler  = joblib.load(os.path.join(MODELS_DIR, 'svm_scaler.pkl'))
    _raw_meta   = joblib.load(os.path.join(MODELS_DIR, 'hybrid_stacking_meta_model.pkl'))
    meta_model  = _rebuild_lr(_raw_meta)
    best_thresh = joblib.load(os.path.join(MODELS_DIR, 'hybrid_stacking_best_threshold.pkl'))
    print(f"All models loaded.  Hybrid threshold = {best_thresh}")
    MODELS_LOADED = True
except Exception as e:
    import traceback
    print(f"Model loading failed: {e}")
    traceback.print_exc()

# ─── HYBRID PIPELINE ──────────────────────────────────────────────────────
def hybrid_predict_proba(X_input):
    if not isinstance(X_input, np.ndarray):
        X_input = np.array(X_input, dtype=np.float64)
    rf_prob  = rf_model.predict_proba(X_input)[:, 1]
    svm_prob = svm_model.predict_proba(svm_scaler.transform(X_input))[:, 1]
    X_meta   = np.column_stack([rf_prob, svm_prob])
    return meta_model.predict_proba(X_meta)[:, 1]

# ─── SHAP: LAZY INITIALISATION ────────────────────────────────────────────
shap_explainer      = None
shap_init_attempted = False

def _ensure_shap_ready():
    global shap_explainer, shap_init_attempted, SHAP_AVAILABLE
    if shap_init_attempted:
        return
    shap_init_attempted = True
    if not SHAP_AVAILABLE or not MODELS_LOADED:
        return
    try:
        print("Initialising SHAP KernelExplainer (first prediction call)…")
        if not os.path.exists(DATA_PATH):
            print(f"  Dataset not found at: {DATA_PATH}")
            SHAP_AVAILABLE = False
            return
        df_bg = pd.read_csv(DATA_PATH)
        X_bg  = df_bg[FEATURE_COLS].values.astype(np.float64)
        y_bg  = df_bg[TARGET_COL].values
        X_tr, _, _, _ = train_test_split(X_bg, y_bg, test_size=0.20, random_state=42, stratify=y_bg)
        background     = shap.kmeans(X_tr, k=50)
        shap_explainer = shap.KernelExplainer(hybrid_predict_proba, background, link='identity')
        print("SHAP KernelExplainer ready.")
    except Exception as e:
        import traceback
        print(f"SHAP init failed: {e}")
        traceback.print_exc()
        SHAP_AVAILABLE = False

# ─── ANAEMIA TYPE: simplified MCV-based classification ────────────────────
def get_anaemia_type(mcv_value, is_anaemic):
    if not is_anaemic:
        return None, None, None
    mcv = float(mcv_value)
    if mcv < 80:
        return (
            "Microcytic Anemia",
            "microcytic",
            {
                "icon": "🔴",
                "mcv_range": "MCV < 80 fL",
                "brief": f"MCV = {mcv} fL — the patient's red blood cells are smaller than normal. This is most often caused by iron deficiency.",
                "causes": [
                    "Iron deficiency (most common cause)",
                    "Thalassaemia (inherited blood disorder)",
                    "Chronic blood loss (e.g. heavy periods, gut bleeding)",
                    "Sideroblastic anemia"
                ]
            }
        )
    elif mcv <= 100:
        return (
            "Normocytic Anemia",
            "normocytic",
            {
                "icon": "🟡",
                "mcv_range": "MCV 80 – 100 fL",
                "brief": f"MCV = {mcv} fL — the patient's red blood cells are normal in size, but there are not enough of them. Common causes include chronic illness, blood loss, or early nutritional deficiency.",
                "causes": [
                    "Anemia of chronic disease (e.g. infections, inflammation)",
                    "Sudden or ongoing blood loss",
                    "Kidney disease (reduced hormone for RBC production)",
                    "Haemolytic anemia (RBCs being destroyed faster than made)",
                    "Early iron or B12 deficiency"
                ]
            }
        )
    else:
        return (
            "Macrocytic Anemia",
            "macrocytic",
            {
                "icon": "🔵",
                "mcv_range": "MCV > 100 fL",
                "brief": f"MCV = {mcv} fL — the patient's red blood cells are larger than normal. This is most commonly caused by a deficiency of Vitamin B12 or folate.",
                "causes": [
                    "Vitamin B12 deficiency (strict vegetarian diet, poor absorption)",
                    "Folate deficiency (poor diet, alcoholism, pregnancy)",
                    "Liver disease",
                    "Hypothyroidism (underactive thyroid)",
                    "Certain medications"
                ]
            }
        )

# ─── RISK LEVEL ───────────────────────────────────────────────────────────
def get_risk_level(prob):
    if prob >= 0.75:
        return "High Risk",     "danger"
    elif prob >= 0.45:
        return "Moderate Risk", "warning"
    elif prob >= 0.25:
        return "Low Risk",      "info"
    else:
        return "Very Low Risk", "success"

# ─── SHAP-BASED RECOMMENDATIONS ───────────────────────────────────────────
# Applied only when prediction == 1 (Anaemic).
# Maps features with high positive SHAP values → practical health advice.

NORMAL_RANGES_REC = {
    'RBC':  (3.8, 5.5),
    'PCV':  (36,  50),
    'MCV':  (80,  100),
    'MCH':  (27,  33),
    'MCHC': (32,  36),
}

RECOMMENDATION_MAP = {
    'RBC': {
        'low': [
            "The patient's red blood cell count is low — advise daily intake of iron-rich foods such as lentils, beans, spinach, red meat, and fortified cereals",
            "Recommend pairing iron-rich meals with Vitamin C sources (oranges, tomatoes, bell peppers) to enhance iron absorption",
        ],
        'normal': [
            "The patient's RBC count is within range — advise maintaining a balanced diet with adequate iron and protein",
        ]
    },
    'PCV': {
        'low': [
            "The patient's packed cell volume is low — recommend a nutrient-dense, iron-rich diet to support red blood cell production",
            "Advise avoiding tea, coffee, and calcium-rich foods at mealtimes as these inhibit iron absorption",
        ],
        'normal': [
            "The patient's PCV is within range — continue a balanced diet with adequate iron",
        ]
    },
    'MCV': {
        'low': [
            "The patient's red blood cells are smaller than normal, suggesting iron deficiency — increase dietary iron through lean meat, spinach, legumes, and fortified cereals",
            "Advise avoiding tea or coffee with meals, as tannins block non-haeme iron absorption",
        ],
        'high': [
            "The patient's red blood cells are larger than normal, suggesting Vitamin B12 or folate deficiency — recommend foods rich in B12 such as eggs, dairy, meat, and fish",
            "Advise increasing folate intake through leafy greens, beans, citrus fruits, and fortified cereals",
        ],
        'normal': []
    },
    'MCH': {
        'low': [
            "The patient's red blood cells are carrying less haemoglobin than normal — recommend increasing dietary iron and folate, or consider nutritional supplementation",
        ],
        'normal': []
    },
    'MCHC': {
        'low': [
            "The patient's haemoglobin concentration within red blood cells is low — advise a protein-rich, iron-rich diet to support haemoglobin production",
        ],
        'normal': []
    },
    'Age': {
        'any': [
            "Schedule a follow-up CBC in 4–6 weeks to assess response to any dietary or treatment changes",
        ]
    },
    'Gender': {
        'female': [
            "The patient is female — menstrual blood loss is a common contributing factor; assess menstrual history and ensure adequate daily iron intake",
        ],
        'male': []
    }
}

GENERAL_RECS = [
    "Ensure the patient gets adequate sleep, as the body repairs and produces red blood cells during rest",
    "Advise reducing alcohol consumption, which impairs red blood cell production and iron absorption",
]

def generate_care_plan(mcv_value, prediction):
    if prediction != 1:
        return {
            'solution': [
                "This model did not predict anemia, but a CBC and clinical symptoms should still be reviewed by a healthcare professional when there is concern.",
                "Repeat blood tests only according to clinician guidance, especially if symptoms such as fatigue, breathlessness, dizziness, or pallor persist."
            ],
            'foods': [
                "Maintain a balanced diet with adequate iron, protein, vitamin B12, and folate.",
                "Include iron-rich foods with vitamin C sources to support normal red blood cell production."
            ],
            'medications': [
                "Do not start iron, vitamin B12, or folate tablets solely from this prediction.",
                "Ask a clinician before using supplements, as unnecessary treatment can cause side effects or hide an underlying cause."
            ],
            'habits': [
                "Maintain regular sleep, hydration, and light-to-moderate physical activity.",
                "Avoid smoking and excess alcohol; seek medical advice for unexplained ongoing fatigue."
            ]
        }

    mcv = float(mcv_value)
    if mcv < 80:
        likely_type = "microcytic anemia"
        medication = "For suspected iron deficiency, clinicians may confirm ferritin and iron studies before recommending iron tablets. B12 or folate should only be used for a confirmed deficiency."
    elif mcv <= 100:
        likely_type = "normocytic anemia"
        medication = "Medicine selection depends on the cause: blood loss, kidney disease, chronic inflammation, or nutritional deficiency may require different investigations and treatments."
    else:
        likely_type = "macrocytic anemia"
        medication = "Vitamin B12 or folate treatment may be considered only after blood tests confirm deficiency and the cause has been assessed by a clinician."

    return {
        'solution': [
            f"Arrange a consultation with a clinician for confirmatory CBC review and investigations appropriate for {likely_type}.",
            "Seek urgent medical help for chest pain, fainting, severe breathlessness, black or bloody stool, or heavy bleeding.",
            "Treatment should address the underlying cause rather than using supplements or medicines without testing."
        ],
        'foods': [
            "Prioritize iron-rich foods such as lean meat, lentils, beans, spinach, eggs, and fortified cereals.",
            "Pair plant-based iron with vitamin C foods such as citrus fruit, tomatoes, bell peppers, or guava.",
            "Include vitamin B12 and folate sources such as eggs, dairy, fish, leafy greens, beans, and citrus fruit."
        ],
        'medications': [
            medication,
            "No dose or tablet brand is automatically recommended by this application.",
            "Ask a pharmacist or clinician about side effects and interactions; common iron side effects include nausea and constipation."
        ],
        'habits': [
            "Avoid tea or coffee with iron-rich meals because they can reduce iron absorption.",
            "Do not donate blood or increase heavy exercise until medically assessed.",
            "Keep regular follow-up appointments and report persistent fatigue or bleeding."
        ]
    }

def generate_recommendations(shap_values, feature_names, feature_values, prediction):
    """
    Returns a list of personalized health recommendations.
    Only runs when prediction == 1 (Anaemic).
    Based on the top SHAP features driving the anaemia prediction.
    """
    if not prediction or shap_values is None:
        return []

    feature_impacts = []
    for feat, sv, fv in zip(feature_names, shap_values, feature_values):
        if sv > 0.005:   # Only features pushing TOWARD anaemia
            feature_impacts.append((feat, sv, fv))

    # Sort strongest first
    feature_impacts.sort(key=lambda x: x[1], reverse=True)

    recs = []
    seen = set()

    for feat, sv, fv in feature_impacts[:4]:
        direction = 'any'
        if feat in NORMAL_RANGES_REC:
            lo, hi = NORMAL_RANGES_REC[feat]
            direction = 'low' if fv < lo else ('high' if fv > hi else 'normal')
        elif feat == 'Gender':
            direction = 'female' if fv == 0 else 'male'

        feat_pool = RECOMMENDATION_MAP.get(feat, {})
        for rec in feat_pool.get(direction, feat_pool.get('any', [])):
            if rec not in seen:
                recs.append(rec)
                seen.add(rec)

    # Always add the consultation general rec
    for rec in GENERAL_RECS:
        if rec not in seen and len(recs) < 6:
            recs.append(rec)
            seen.add(rec)

    return recs[:6]

# ─── ROUTES ───────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/assessment')
def assessment():
    return render_template('assessment.html')

@app.route('/analytics')
def analytics():
    return render_template('analytics.html')

@app.route('/status')
def status():
    return {
        'models_loaded' : MODELS_LOADED,
        'shap_available': SHAP_AVAILABLE,
        'shap_error'    : _shap_import_error,
        'shap_ready'    : shap_explainer is not None,
        'threshold'     : float(best_thresh) if MODELS_LOADED else None,
    }

# ─── API: PREDICT ─────────────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    if not MODELS_LOADED:
        return jsonify({'success': False,
                        'error': 'Models not loaded. Check server logs.'}), 503
    try:
        data = request.get_json(force=True)

        gender = float(data['gender'])
        age    = float(data['age'])
        rbc    = float(data['rbc'])
        pcv    = float(data['pcv'])
        mcv    = float(data['mcv'])
        mch    = float(data['mch'])
        mchc   = float(data['mchc'])

        X_input = np.array([[gender, age, rbc, pcv, mcv, mch, mchc]], dtype=np.float64)

        rf_prob  = float(rf_model.predict_proba(X_input)[0, 1])
        svm_prob = float(svm_model.predict_proba(svm_scaler.transform(X_input))[0, 1])
        X_meta   = np.array([[rf_prob, svm_prob]])
        hybrid_prob = float(meta_model.predict_proba(X_meta)[0, 1])
        prediction  = int(hybrid_prob >= best_thresh)

        risk_level, risk_color = get_risk_level(hybrid_prob)
        anaemia_type_name, anaemia_type_key, anaemia_type_info = get_anaemia_type(mcv, prediction == 1)

        # ── SHAP ──────────────────────────────────────────────────────────
        _ensure_shap_ready()

        shap_vals = None
        shap_base = None
        if SHAP_AVAILABLE and shap_explainer is not None:
            try:
                sv = shap_explainer.shap_values(X_input, nsamples=150, silent=True)
                shap_vals = sv.flatten().tolist()
                shap_base = float(shap_explainer.expected_value)
            except Exception as e:
                print(f"SHAP computation error: {e}")

        # ── Recommendations ───────────────────────────────────────────────
        feature_vals_list = [gender, age, rbc, pcv, mcv, mch, mchc]
        recommendations   = generate_recommendations(
            shap_vals, FEATURE_COLS, feature_vals_list, prediction
        )
        care_plan = generate_care_plan(mcv, prediction)

        return jsonify({
            'success'           : True,
            'prediction'        : prediction,
            'label'             : 'Anemic' if prediction == 1 else 'Non-Anemic',
            'hybrid_prob'       : round(hybrid_prob * 100, 1),
            'hybrid_prob_raw'   : hybrid_prob,
            'risk_level'        : risk_level,
            'risk_color'        : risk_color,
            'rf_prob'           : round(rf_prob  * 100, 1),
            'rf_pred'           : int(rf_prob  >= 0.50),
            'rf_label'          : 'Anemic' if rf_prob  >= 0.50 else 'Non-Anemic',
            'svm_prob'          : round(svm_prob * 100, 1),
            'svm_pred'          : int(svm_prob >= 0.45),
            'svm_label'         : 'Anemic' if svm_prob >= 0.45 else 'Non-Anemic',
            'shap_values'       : shap_vals,
            'shap_base'         : shap_base,
            'feature_names'     : FEATURE_COLS,
            'feature_values'    : feature_vals_list,
            'threshold'         : best_thresh,
            'anemia_type_name' : anaemia_type_name,
            'anemia_type_key'  : anaemia_type_key,
            'anemia_type_info' : anaemia_type_info,
            'recommendations'   : recommendations,
            'care_plan'         : care_plan,
        })

    except KeyError as e:
        return jsonify({'success': False, 'error': f'Missing field: {e}'}), 400
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

# ─── API: FILE UPLOAD ─────────────────────────────────────────────────────
@app.route('/upload', methods=['POST'])
def upload():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded.'}), 400
        file     = request.files['file']
        filename = file.filename.lower()
        if filename.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(file.read()))
        elif filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(io.BytesIO(file.read()))
        else:
            return jsonify({'success': False,
                            'error': 'Only CSV or Excel files are supported.'}), 400
        df.columns = df.columns.str.strip().str.upper()
        col_map = {
            'GENDER':'gender','AGE':'age','RBC':'rbc',
            'PCV':'pcv','MCV':'mcv','MCH':'mch','MCHC':'mchc'
        }
        result = {}
        for col_upper, field in col_map.items():
            if col_upper in df.columns:
                val = df[col_upper].iloc[0]
                if field == 'gender':
                    s = str(val).strip().upper()
                    result[field] = 1 if s in ('M', 'MALE', '1') else 0
                else:
                    result[field] = round(float(val), 3)
        missing = [k.upper() for k in ['gender','age','rbc','pcv','mcv','mch','mchc']
                   if k not in result]
        if missing:
            return jsonify({'success': False,
                            'error': f'Missing columns in file: {", ".join(missing)}'}), 400
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

# ─── ENTRY POINT ──────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, host='0.0.0.0', port=5000)
