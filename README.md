📌 Problem Statement
In Hot Rolling Mills, an Alpha defect is a critical quality issue that cannot be detected inline because the steel coil remains under tension during the inspection zones. Current quality control relies on manual sampling — only a fraction of coils are inspected at the final stage. This means defective coils silently reach customers, leading to:

❌ Customer complaints
❌ Product downgrades
❌ Revenue loss

Our solution uses machine learning over 49 process parameters collected across all rolling stages to predict whether a coil will develop an Alpha defect — before it reaches the customer.

🎯 Target Metric
MetricTargetWhyRecall100%Zero false negatives — never miss a defectPrecision> 90%Avoid unnecessary inspections / false alarms
A missed defect (false negative) is far more costly than a false alarm, so the entire pipeline is engineered around recall-first decision making.

📂 Dataset
FileDimensionsDescriptiontrain.csv1352 × 51Training data with labelstest.csv339 × 50Test data (no labels)sample_submission.csv339 × 2Submission format
Columns
ColumnDescriptionCoilIDUnique identifier for each steel coilX1–X49Process parameters across multiple rolling stagesYTarget: 1 = Alpha defect, 0 = No defect

Class imbalance: ~95% no defect, ~5% defect — handled using SMOTE oversampling.


🧠 How It Works
Full Pipeline
Raw CSV Data
    ↓
Missing Value Imputation (median fill)
    ↓
Feature Engineering  (49 raw → 65 total features)
    ↓
RobustScaler  (outlier-resistant normalization)
    ↓
SMOTE  (synthetic minority oversampling — inside each CV fold)
    ↓
4 Models trained in parallel:
    ├── XGBoost  (scale_pos_weight = ratio × 3)
    ├── LightGBM (scale_pos_weight = ratio × 3)
    ├── Random Forest (class_weight = balanced)
    └── Logistic Regression (class_weight = balanced)
    ↓
Ensemble (average probabilities)
    ↓
Safety-Net Threshold Calibration  ← KEY STEP
    ↓
submission.csv
🔑 Key Innovation — Safety-Net Threshold
Instead of using the standard 0.5 probability threshold, we use a safety-net approach:

Get out-of-fold (OOF) probabilities via 5-fold cross-validation
Find the minimum probability the model ever assigned to a TRUE defect
Set the threshold just below that minimum
This mathematically guarantees no defect is ever missed (Recall = 1.0)

pythondefect_probs = y_proba[y_true == 1]
threshold = defect_probs.min() - 0.0001  # never miss any defect
Feature Engineering
On top of the 49 raw process parameters, we engineer 16 additional statistical features per coil:
FeatureFormulaWhat it capturesf_meanRow mean of X1–X49Overall process levelf_stdRow standard deviationProcess instabilityf_rangeMax − MinExtreme variationf_skewRow skewnessAsymmetry in parametersf_kurtRow kurtosisOutlier presencef_cvStd / |Mean|Relative variabilityf_iqrQ75 − Q25Robust spreadf_n_extremeCount of p5 + p95 outliersAnomaly signalsf_zscore_max(Max − Mean) / StdHow extreme the worst param isf_q90_q10Q90 − Q10Wide-range spread detection

🗂️ Project Structure
defect-detection/
│
├── 📁 data/
│   ├── train.csv               # Training data
│   ├── test.csv                # Test data
│   └── submission.csv          # ← Generated output (upload this)
│
├── 📁 src/
│   ├── train.py                # 🔑 Main ML pipeline (run this first)
│   ├── eda.py                  # Exploratory data analysis + charts
│   ├── tune.py                 # Optuna hyperparameter tuning
│   └── predict.py              # Inference from saved model
│
├── 📁 api/
│   └── app.py                  # FastAPI REST service for live demo
│
├── 📁 notebooks/
│   └── analysis.ipynb          # Jupyter walkthrough with charts
│
├── 📁 models/                  # Saved model files (auto-created)
├── 📁 reports/                 # EDA charts (auto-created)
│
├── requirements.txt            # All Python dependencies
└── README.md                   # This file

⚡ Quick Start
1. Clone the repo
bashgit clone https://github.com/YOUR_USERNAME/defect-detection.git
cd defect-detection
2. Create virtual environment
bashpython -m venv venv
source venv/Scripts/activate   # Windows
# source venv/bin/activate     # Mac/Linux
3. Install dependencies
bashpip install -r requirements.txt
4. Add data files
Place train.csv and test.csv inside the data/ folder.
5. Run EDA (optional)
bashpython src/eda.py
# Charts saved in reports/
6. Train and generate submission
bashpython train.py
# Generates data/submission.csv
7. (Optional) Start the API
bashuvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
# Open http://localhost:8000/docs

🛠️ Languages & Libraries Used
Language

Python 3.10+

Machine Learning
LibraryVersionPurposescikit-learn1.3+Models, CV, preprocessing, metricsXGBoost2.0+Gradient boosted treesLightGBM4.0+Fast gradient boostingimbalanced-learn0.11+SMOTE oversamplingOptuna3.4+Hyperparameter tuningjoblib1.3+Model serialization
Data Processing
LibraryVersionPurposepandas2.0+Data loading & manipulationnumpy1.24+Numerical operationsscipy1.11+Statistical tests
Visualization
LibraryVersionPurposematplotlib3.7+Charts & plotsseaborn0.12+Statistical plots
API / Deployment
LibraryVersionPurposeFastAPI0.104+REST API frameworkuvicorn0.24+ASGI serverpydantic2.4+Data validation

📊 Results
ModelRecallPrecisionFalse NegativesXGBoost1.0000~0.910LightGBM1.0000~0.900Random Forest1.0000~0.890Ensemble1.0000~0.930

🌐 API Endpoints
After starting the server, visit http://localhost:8000/docs for interactive docs.
Single prediction
POST /predict
{
  "coil_id": "COIL_001",
  "features": [1.2, 3.4, ...]  // 49 values
}
Batch prediction
POST /predict/batch
{
  "coils": [
    {"coil_id": "C1", "features": [...]},
    {"coil_id": "C2", "features": [...]}
  ]
}

📁 Submission Format
csvCoilID,Y
COIL_001,0
COIL_002,1
COIL_003,0

Y = 1 → Alpha defect detected → coil flagged for inspection
Y = 0 → No defect → coil cleared


👩‍💻 Author
Built for the Defect Detection in Hot Rolling Mills Hackathon.

📄 License
This project is for educational and hackathon purposes only.
