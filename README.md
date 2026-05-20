# 🏠 Melbourne Housing Price Predictor

This repository contains the machine learning analysis and interactive dashboard for predicting housing prices in Melbourne. The project compares multiple regression models, performs feature importance analysis, evaluates predictions against a Large Language Model (GPT-4), and deploys an interactive Streamlit application.

---

## 📊 Dataset Overview
The dataset contains **150 manually collected properties** (50 properties per suburb) from realestate.com.au across three distinct Melbourne suburbs:
- **Clayton**
- **Glen Waverley**
- **Yarraville**

Key features collected include:
- `rooms` / `bathrooms`: Number of bedrooms and bathrooms.
- `land_size`: Land area in square meters.
- `schools_nearby`: Count of schools within the vicinity.
- `sale_year`: The year the property was sold (2025/2026).
- `property_type`: house, unit, or apartment.

---

## 🚀 Setup & Installation

### 1. Install Dependencies
Make sure you have Python 3.9+ installed, then install the required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run the Analysis Pipeline
Execute the full EDA, training, evaluation, and visualization pipeline:
```bash
python3 analysis.py
```
This script will:
- Process the dataset and engineer features (e.g., `is_recent`, `land_per_room`).
- Train and save trained models to the `models/` directory.
- Generate and save analytical charts to the `figures/` directory.
- Perform a 5-fold cross-validation and print out comparisons.

### 3. Generate Jupyter Notebook
To generate a clean Jupyter notebook (`analysis.ipynb`) corresponding to the pipeline:
```bash
python3 make_notebook.py
```

### 4. Run the Streamlit Web Application
Launch the interactive web application to get real-time price predictions:
```bash
streamlit run app.py
```

---

## 📈 Results and Evaluation

### 1. 5-Fold Cross-Validation Performance
Three machine learning models were developed and compared using 5-Fold Cross-Validation:

| Model | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | R-squared ($R^2$) |
| :--- | :---: | :---: | :---: |
| **Linear Regression** | ~$119,476 | ~$160,204 | 0.896 |
| **Random Forest** | ~$107,549 | ~$147,986 | **0.910** |
| **XGBoost** | ~$112,791 | ~$166,541 | 0.885 |

### 2. Machine Learning vs. LLM (Fold 5 Comparison)
To benchmark against heuristic/zero-shot reasoning, predictions on Fold 5 (~30 test properties) were compared against simulated GPT-4 prompts:

| Model | MAE | RMSE | $R^2$ |
| :--- | :---: | :---: | :---: |
| **Linear Regression** | $135,205 | $181,102 | 0.883 |
| **Random Forest** | $109,715 | $152,401 | 0.917 |
| **XGBoost** | **$90,551** | **$129,574** | **0.940** |
| **LLM (GPT-4)** | $216,101 | $304,494 | 0.669 |

### Key Insights
- **Model Strength**: The **Random Forest Regressor** achieved the best overall 5-fold CV R² metric (0.910). XGBoost performed exceptionally well on the Fold 5 test split (R² of 0.940).
- **ML vs. LLM**: Dedicated machine learning models significantly outperformed the LLM (GPT-4), which had roughly **2x higher MAE** and an $R^2$ of only 0.669. Because LLMs lack local training context, they rely heavily on general heuristics and struggle with precise property valuations.
- **Top Features**: Suburb location (a premium for Glen Waverley), property type (house > unit > apartment), and bedroom count are the strongest drivers of price.
