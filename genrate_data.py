import numpy as np 
import pandas as pd 
# set random seed for reproducibility 
np.random.seed(42)

# Number of samples 
n_samples = 5000

# Genrate features 
age = np.random.randint(18,70, n_samples)
income = np.random.randint(20000,200000 , n_samples)
loan_amount = np.random.randint(1000,500000 , n_samples)
credit_score = np.random.randint(300,850,n_samples)
employment_years = np.random.uniform(0,40,n_samples)
debt_to_income = np.random.uniform(0,0.5,n_samples)
education_level = np.random.choice([1,2,3,4],n_samples)

# Create target variable (loan approval) based on realistic rules + no
# Base approval probability: good credit , hogh income ,low DTI, stable 

prob_approval = 1/(1 + np.exp(-(
    (credit_score - 600) / 100
    +(income - 50000) / 50000
    -(debt_to_income - 0.3) * 5 
    +(employment_years - 5) / 10 
    +(education_level - 2) * 0.3
)))

 # Add randomness and convert to binary 
loan_status = (np.random.rand(n_samples) < prob_approval).astype(int)
 
# Create DataFrame 
data = pd.DataFrame({
    'Age': age,
    'income': income ,
    'LoanAmount': loan_amount,
    'creditscore':credit_score,
    'Employmnetyears' : employment_years,
    'DebttoIncomeratio' : debt_to_income,
    'EducationLevel' :education_level,
    'Loan_status': loan_status
})

# save to csv 
data.to_csv('loan_data.csv', index=False)
print("synthetic dataset saved as 'loan_data.csv")
print(f"Shape:{data.shape}")

print(f"Approval rate :{loan_status.mean():.2%}")