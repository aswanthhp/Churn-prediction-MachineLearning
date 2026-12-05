# 🔮 Subscription Customer Churn Prediction Using Machine Learning

## 📌 Project Overview

This project focuses on predicting whether a subscription customer will leave (churn) or stay, using Machine Learning classification algorithms.

Using the **Customer Behavior & Churn Dataset**, the project analyses customer demographics, subscription details, engagement and support activity to identify customers who are likely to churn.

The objective is to spot at-risk customers early so that retention teams can act before they leave.

## 🎯 Project Objective

- Build a classification model that predicts whether a customer will churn (`1`) or stay (`0`).
- Train and compare five Machine Learning algorithms.
- Handle the class imbalance in the data using **SMOTE**.
- Select the best-performing model based on evaluation results.
- Predict churn for new, unseen customer data.

## 📂 Dataset Description

- **Dataset:** Customer Behavior & Churn Dataset
- **Source:** Kaggle
- **Records:** 15,000 customers
- **Columns:** 21
- **Tables:** 1
- **Missing Values:** None
- **Duplicate Rows:** None
- **Churned Customers:** About 32%

### Input Features (X)

After removing `customer_id` and `signup_date`, **18 input features** were used.

| Group              | Features                                                                                          |
| ------------------ | ------------------------------------------------------------------------------------------------- |
| Demographics       | age, gender, region, income_level                                                                 |
| Subscription       | tenure_months, subscription_type, contract_type, monthly_charges, total_charges, payment_method   |
| Engagement         | usage_frequency, avg_session_duration_minutes, number_of_logins_per_month, last_login_days_ago    |
| Support & offers   | number_of_support_tickets, satisfaction_score, promotional_response, discount_used                |

### Target Variable (y)

**churn**

- `0` – Customer retained
- `1` – Customer churned

## 🛠️ Methodology

The project follows these steps:

1. **Data Loading and Inspection** – Imported the dataset (15,000 rows) and checked for missing values and duplicates. None were found.
2. **Data Cleaning** – Dropped `customer_id` and `signup_date`, which do not help prediction.
3. **Encoding** – Label-encoded the 9 categorical columns (gender, region, income level, subscription type, usage frequency, payment method, contract type, promotional response and discount used).
4. **Feature Scaling** – Applied `StandardScaler` to all 18 input features and set `churn` as the target.
5. **Train-Test Split** – Divided the data into 80% training (12,000 customers) and 20% testing (3,000 customers).
6. **Handling Class Imbalance (SMOTE)** – The training set had 3,833 churned and 8,167 retained customers. SMOTE balanced it to 8,167 customers in each class.
7. **Model Building** – Trained five classification algorithms on the balanced training data.
8. **Model Evaluation** – Compared training accuracy, testing accuracy, precision, recall, F1-score and confusion matrices on the same 3,000 unseen test customers.
9. **New Data Prediction** – Applied the best model to predict churn for a new customer.

## 🤖 Applied Machine Learning Algorithms

| Algorithm                    | Settings Used                      | Notes                                       |
| ---------------------------- | ---------------------------------- | ------------------------------------------- |
| Logistic Regression (LR)     | Default settings                   | Simple, interpretable linear baseline       |
| Decision Tree Classifier (DT)| `max_depth = 9`                    | Rule-based splits that are easy to visualise|
| Random Forest Classifier (RF)| `n_estimators = 50`, `max_depth = 9` | Many trees combined; reduces overfitting  |
| K-Nearest Neighbors (KNN)    | `n_neighbors = 6`                  | Classifies by the most similar customers    |
| Support Vector Classifier (SVC)| Linear kernel, `C = 3`           | Finds the best separating boundary          |

## 📊 Model Evaluation and Results

The models were compared on the 3,000 unseen test customers.

| Algorithm                  | Training Accuracy | Testing Accuracy | Churn Precision | Churn Recall | Churn F1 |
| -------------------------- | ----------------- | ---------------- | --------------- | ------------ | -------- |
| Random Forest Classifier   | 95.77%            | **92.60%**       | 0.89            | 0.87         | **0.88** |
| Decision Tree Classifier   | 95.64%            | 91.93%           | 0.89            | 0.85         | 0.87     |
| Logistic Regression        | 91.85%            | 90.93%           | 0.84            | 0.88         | 0.86     |
| Support Vector Classifier  | 91.87%            | 90.93%           | 0.84            | 0.87         | 0.86     |
| K-Nearest Neighbors        | 94.56%            | 87.43%           | 0.82            | 0.77         | 0.80     |

### 🏆 Best Performing Model

**Random Forest Classifier** achieved the highest testing accuracy of **92.60%** and the best churn F1-score of **0.88**.

**Random Forest confusion matrix (test set):**

|                    | Predicted Stay | Predicted Churn |
| ------------------ | -------------- | --------------- |
| **Actual Stay**    | 1,947          | 103             |
| **Actual Churn**   | 119            | 831             |

- It correctly identified **831 of 950 churned customers**.
- It produced 103 false alarms (customers predicted to churn who stayed) and missed 119 churners.

*Note: SMOTE was applied without a fixed random seed, so results may change slightly each time the notebook is run.*

## 💡 Key Findings

- Churn prediction can be approached as a binary classification problem.
- **Random Forest** was the best model, with 92.60% accuracy and a 0.88 churn F1-score.
- **Logistic Regression and SVC** performed almost the same (about 91%), giving a solid and interpretable baseline.
- **KNN** was the weakest model at 87.43%, and it also showed the largest gap between training and testing accuracy.
- Because only about 32% of customers churn, SMOTE was used so that the models could detect churners reliably instead of favouring the majority class.
- Customers with long gaps since their last login, low satisfaction and many support tickets are more likely to churn, and monthly-contract and low-income customers churn the most.

## 🧰 Tools and Technologies

- **Programming Language:** Python
- **Environment:** Jupyter Notebook / Google Colab
- **Libraries:** Pandas, Scikit-learn, Imbalanced-learn, Seaborn
- **Techniques:** Label Encoding, Standard Scaling, SMOTE, Classification Algorithms, Confusion Matrix

## ▶️ How to Run

1. Clone or download this repository.
2. Install the required libraries:

   ```bash
   pip install pandas scikit-learn imbalanced-learn seaborn
   ```

3. Download the dataset from Kaggle and place the CSV file in the same folder as the notebook.
4. In the notebook, update the file path in the `pd.read_csv()` line to match your CSV file location.
5. Run all cells in order.

## 🚀 Conclusion

This project demonstrates how Machine Learning can be used to predict subscription customer churn from demographic, subscription, engagement and support data.

After balancing the training data with SMOTE and comparing five classification algorithms, the Random Forest Classifier gave the best performance with 92.60% testing accuracy and a 0.88 churn F1-score. The model was then applied to new, unseen customer data to predict churn, showing how it can help retention teams act before customers leave.

---

## 👨‍💻 Author

**Aswanth P**

Aspiring Data Analyst | Machine Learning Enthusiast

---

⭐ If you find this project interesting, feel free to explore the repository!
