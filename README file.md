# 🧠 Bank Customer Churn Prediction using Neural Network

## 📌 Overview
This project predicts **bank customer churn** — whether a customer will leave the bank — using a **Neural Network built with TensorFlow and Keras**.  
It uses the [Kaggle Bank Customer Churn Modeling Dataset](https://www.kaggle.com/datasets/barelydedicated/bank-customer-churn-modeling/data) and analyzes features like credit score, age, balance, and account activity to forecast customer behavior.

---

## 🚀 Project Workflow

### 1️⃣ Data Preprocessing
- Encoded categorical variables (`Gender`, `Geography`)
- Normalized numerical features for stable training
- Split dataset into **80% training** and **20% testing**

### 2️⃣ Model Architecture
```python
model = Sequential([
    Dense(64, activation='relu', input_shape=(8,)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dropout(0.1),
    Dense(1, activation='sigmoid')
])
```
- **Optimizer:** Adam  
- **Loss Function:** Binary Crossentropy  
- **Metrics:** Accuracy  

### 3️⃣ Model Training
- Trained for **100 epochs**
- Used `validation_split=0.2`
- Achieved **~82% test accuracy**

---

## 📊 Model Evaluation

### ✅ Classification Report

| Metric | Class 0 | Class 1 |
|:--------:|:---------:|:---------:|
| Precision | 0.82 | 0.79 |
| Recall | 0.99 | 0.14 |
| F1-Score | 0.90 | 0.23 |

**Overall Accuracy:** 0.82  
**Macro Avg (F1):** 0.57  
**Weighted Avg (F1):** 0.77  

📸 *Visualization (Classification Report)*  
![Classification Report](classification_report.png)

---

## 🔍 Confusion Matrix

| Actual \ Predicted | 0 | 1 |
|:------------------:|:--:|:--:|
| **0** | 1593 | 14 |
| **1** | 339 | 54 |

✅ **1593 true negatives**  
✅ **54 true positives**  
⚠️ **339 false negatives (missed churns)**  

📸 *Visualization (Confusion Matrix)*  
![Confusion Matrix](confusion_matrix.png)

---

## 📈 Results Summary

| Metric | Value |
|:--------:|:---------:|
| Accuracy | **0.82** |
| Precision (0 Class) | 0.82 |
| Precision (1 Class) | 0.79 |
| Recall (0 Class) | 0.99 |
| Recall (1 Class) | 0.14 |

🔹 The model performs strongly for customers who **stay (Class 0)**.  
🔹 It struggles with detecting **churned customers (Class 1)** due to class imbalance.

---

## 🧠 Future Improvements
- Apply **class weights** to balance the dataset  
- Use **SMOTE oversampling** to handle minority class  
- Tune **hyperparameters** (learning rate, layers, neurons)  
- Compare with **Random Forest**, **XGBoost**, or **LightGBM**  
- Adjust classification **threshold (0.5 → 0.3–0.4)** to improve recall for churn  

---

## 💻 Technologies Used
| Library | Purpose |
|:----------:|:----------|
| **TensorFlow / Keras** | Model building and training |
| **Pandas / NumPy** | Data handling and preprocessing |
| **Matplotlib / Seaborn** | Data visualization |
| **Scikit-learn** | Evaluation metrics and data splitting |

---

## 📂 Dataset
**Source:** [Kaggle - Bank Customer Churn Modeling](https://www.kaggle.com/datasets/barelydedicated/bank-customer-churn-modeling/data)  
Contains 10,000 customer records with details on demographics, account info, and churn status.

---

## 🧩 Conclusion
This neural network achieved an **accuracy of 82%**, successfully identifying most non-churn customers.  
However, recall for churned customers remains low, indicating that class imbalance impacts performance.  
This project forms a strong foundation for further **customer retention modeling** and **business decision support**.
