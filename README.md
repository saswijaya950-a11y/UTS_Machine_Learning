# UTS Machine Learning - Polynomial Regression

Project ini mengimplementasikan **Polynomial Regression** dengan **Regularization (Ridge & Lasso)** untuk prediksi harga properti menggunakan Python dan Scikit-learn.

## 📋 Deskripsi

Implementasi lengkap machine learning untuk memprediksi harga properti menggunakan:

- **Polynomial Features** (degree 1-5)
- **Linear Regression** (baseline)
- **Ridge Regression** (L2 regularization)
- **Lasso Regression** (L1 regularization)
- **Custom Gradient Descent** implementation

## 🗂️ Struktur Project

```
OKA/
├── UTS_Machine_Learning.ipynb   # Main notebook dengan semua analisis
├── README.md                     # Dokumentasi project
├── requirements.txt              # Dependencies Python
├── best_model.pkl               # Model terbaik (generated)
├── best_poly_transformer.pkl    # Polynomial transformer (generated)
└── scaler.pkl                   # StandardScaler (generated)
```

## 🔧 Cara Install Dependencies

### 1. Install Python

Pastikan Python 3.8+ sudah terinstall:

```bash
python --version
```

### 2. Install Dependencies

Jalankan perintah berikut di terminal:

```bash
pip install -r requirements.txt
```

### Dependencies yang Dibutuhkan:

- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- jupyter

## ▶️ Cara Menjalankan Code

### Opsi 1: Jupyter Notebook

1. Buka terminal di folder project
2. Jalankan Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
3. Buka file `UTS_Machine_Learning.ipynb`
4. Jalankan semua cell secara berurutan (Cell → Run All)

### Opsi 2: VS Code

1. Buka folder project di VS Code
2. Install extension "Jupyter" dari Microsoft
3. Buka file `UTS_Machine_Learning.ipynb`
4. Klik "Run All" atau jalankan cell satu per satu

## 📊 Workflow Notebook

Notebook terbagi dalam 5 section utama:

### 1. Data Preparation

- Generate synthetic property data (250 samples)
- Exploratory Data Analysis (EDA)
- Data preprocessing (split & scaling)

### 2. Model Implementation

- Polynomial feature engineering (degree 1-5)
- Training: Linear, Ridge, Lasso regression
- Custom implementation dengan Gradient Descent

### 3. Model Evaluation

- Metrics calculation (MSE, RMSE, MAE, MAPE, R²)
- Overfitting/underfitting analysis
- Visualization (predicted vs actual, residuals)

### 4. Regularization Analysis

- Ridge vs Lasso comparison
- Feature importance analysis
- Alpha hyperparameter tuning

### 5. Model Selection & Prediction

- Cross-validation (K-Fold)
- Best model selection
- Final predictions untuk data baru

## 📈 Output

Setelah menjalankan notebook, akan dihasilkan:

1. **Model files**: `best_model.pkl`, `best_poly_transformer.pkl`, `scaler.pkl`
2. **Visualizations**: Distribution plots, learning curves, feature importance
3. **Evaluation metrics**: Comprehensive comparison table
4. **Predictions**: Harga properti untuk data baru

## 🎯 Features

### Helper Functions:

- `generate_property_data()` - Generate synthetic dataset
- `preprocess_data()` - Split & scale data
- `train_polynomial_models()` - Train multiple models
- `calculate_metrics()` - Compute evaluation metrics
- `plot_learning_curve()` - Visualize overfitting
- `compare_regularization()` - Ridge vs Lasso analysis
- `predict_property_price()` - Predict new data
- `save_models()` - Save trained models

## 📝 Catatan

- Dataset adalah **synthetic data** untuk keperluan demonstrasi
- Model terbaik dipilih berdasarkan **R² score** dan **RMSE**
- Regularization membantu mencegah **overfitting**
- Lasso dapat melakukan **automatic feature selection**


