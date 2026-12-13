# 🩺 Diabetes Prediction using K-Nearest Neighbors (KNN)

A machine learning project that predicts whether a patient is likely to have diabetes from medical measurements such as glucose level, BMI, blood pressure and age, using the **K-Nearest Neighbors** algorithm in Python.

---

## 📌 Overview

Early detection of diabetes can help patients get treatment sooner. This is a **binary classification** problem (diabetic / not diabetic). The project cleans a medical dataset, handles invalid zero values, scales the features, and trains a KNN classifier to predict the outcome.

**Workflow:** Load data → Understand data → Handle invalid values → Train / test split → Scale features → Train KNN → Evaluate

---

## 📂 Dataset

| Item | Details |
|---|---|
| File | `diabetes.csv` (Pima Indians Diabetes dataset) |
| Records | 768 patients |
| Features | 8 medical measurements |
| Target | `Outcome` (1 = diabetic, 0 = not diabetic) |
| Class balance | About 35% diabetic, 65% not diabetic |

| Feature | Description |
|---|---|
| `Pregnancies` | Number of pregnancies |
| `Glucose` | Plasma glucose concentration |
| `BloodPressure` | Diastolic blood pressure |
| `SkinThickness` | Skin fold thickness |
| `Insulin` | Serum insulin level |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Family history score |
| `Age` | Age in years |

---

## 📚 Libraries

| Library | Purpose |
|---|---|
| **Pandas** | Data loading and cleaning |
| **NumPy** | Numerical operations |
| **Scikit-learn** | Imputation, scaling, train/test split, KNN model, evaluation |
| **Matplotlib** | Plotting |
| **Seaborn** | Visualization |

---

## 🔄 Steps

1. **Data understanding:** checked data types, summary statistics and unique values (no null values in the file)
2. **Handling invalid values**
   - Found zeros in columns where zero is not possible: `Glucose` (5), `BloodPressure` (35), `SkinThickness` (227), `Insulin` (374) and `BMI` (11)
   - Treated these zeros as missing and replaced them with the column **mean** using `SimpleImputer`
3. **Data preparation:** separated features (`X`) and target (`y`)
4. **Train / test split:** 80% training (614 rows), 20% testing (154 rows)
5. **Feature scaling:** applied `StandardScaler`, fitted on the training data only. This matters for KNN because it relies on distances.
6. **Model training:** `KNeighborsClassifier` with **k = 11** and Euclidean distance
7. **Evaluation:** confusion matrix, classification report and accuracy on both training and test data

---

## 📈 Results

| Metric | Training | Test |
|---|---|---|
| **Accuracy** | 81.6% | **70.8%** |

**Test set performance by class**

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Not Diabetic (0) | 0.75 | 0.79 | 0.77 |
| Diabetic (1) | 0.63 | 0.58 | 0.60 |

**Test confusion matrix**

| | Predicted Not Diabetic | Predicted Diabetic |
|---|---|---|
| **Actual Not Diabetic** | 75 | 20 |
| **Actual Diabetic** | 25 | 34 |

**Key takeaways**
- The model reaches about **71% accuracy** on unseen data, compared with 65% for always predicting "not diabetic"
- It correctly identifies **58% of diabetic patients** (recall), so there is room to improve
- Training accuracy (82%) is noticeably higher than test accuracy (71%), a sign of some overfitting

### 🔭 Limitations and Next Steps
- [ ] Use **GridSearchCV** with cross-validation to find the best value of k instead of fixing it at 11
- [ ] Fit the imputer on the **training data only** to avoid data leakage (currently applied before the split)
- [ ] Use the **median** instead of the mean for imputation, since insulin and skin thickness are skewed
- [ ] Improve recall for diabetic patients, which matters most in a medical setting
- [ ] Set a `random_state` in the split so results are reproducible
- [ ] Compare KNN with Logistic Regression, Decision Tree and Random Forest

---

## ▶️ How to Run

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

**2. Install the required libraries**
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

**3. Launch the notebook**
```bash
jupyter notebook KNN_ML.ipynb
```
Run all cells from top to bottom. Keep `diabetes.csv` in the same folder as the notebook.

---

## 📁 Project Structure

```
├── diabetes.csv     # Dataset
├── KNN_ML.ipynb     # Notebook (cleaning, scaling, KNN model, evaluation)
└── README.md
```

---

## 👤 Author

**Arun D**
🔗 [www.linkedin.com/in/arun-durai-d162005](https://www.linkedin.com/in/arun-durai-d162005)
