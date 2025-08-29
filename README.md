# Credit Score Model

This is a machine learning mini-project that predicts **loan default** using applicant financial and loan data.  
The dataset contains information such as income, loan amount, term, and credit history.  

## 📂 Project Structure
credit-score-model/
├── data/ # dataset (CSV file)
├── notebooks/ # Jupyter notebooks
├── scripts/ # Python scripts
├── results/ # charts/outputs
├── requirements.txt # Python dependencies
└── README.md # project documentation


## ⚙️ Steps in the Project
1. **Data Cleaning**
   - Filled missing values in `income` and `loan_amount` with median  
   - Filled missing values in `credit_history` with mode  

2. **Exploratory Data Analysis (EDA)**
   - Income distribution  
   - Loan amount distribution  
   - Loan term distribution  
   - Credit history vs defaulted  
   - Correlation heatmap  

3. **Feature Engineering**
   - Created `term_binary` (short-term vs long-term loans)  
   - Log transformation of skewed features (`income`, `loan_amount`)  
   - Standard scaling  

4. **Model Training**
   - Logistic Regression  
   - Decision Tree  
   - Random Forest  

5. **Evaluation**
   - Accuracy  
   - Classification Report (Precision, Recall, F1-score)  

## 📊 Results
- Logistic Regression: baseline performance  
- Decision Tree: improved interpretability  
- Random Forest: best accuracy among the tested models  

## 🚀 How to Run
```bash
# Clone repository
git clone https://github.com/vijayaregunath-t/credit-score-model.git
cd credit-score-model

# Install dependencies
pip install -r requirements.txt

# Run script
python scripts/credit_score_model.py


