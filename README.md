# Experian “Step Up” Career Challenge – Python Track

## Overview

This project was completed as part of the **Experian Step Up Online Career Challenge**, a virtual work experience initiative designed to simulate the responsibilities of a Data Scientist. The challenge focused on identifying patterns and predictors in synthetic financial data that might indicate **Money Mule** behavior—where individuals allow their accounts to be used for illicit financial transfers.

## Objective

To help a high-profile bank identify key characteristics of accounts that are more likely to be involved in money muling. The approach included data auditing, cleaning, feature engineering, analysis, and visual presentation using Python.

---

## Dataset

Three CSV files were provided:

- `Account Data.csv`: Banking account metrics (e.g. balance, transactions).
- `Account Holder Data.csv`: Demographic and behavioural data of account holders.
- `Mule Flag.csv`: Binary flag indicating whether an account has been identified as a mule.

> **Note**: All data is synthetic and created solely for educational purposes.

---

## Tools & Libraries Used

- Python (in VS Code)
- `pandas` for data manipulation
- `datetime` for age calculation
- `matplotlib` and `seaborn` for data visualisation

---

## Process & Steps

### 1. Data Audit
- Checked column names, null values, and duplicates.
- Validated schema alignment across all datasets.

### 2. Data Cleaning
- Removed duplicate entries based on `Identifier`.
- Merged the three datasets on `Identifier` to form a complete view.
- Assessed missing values and handled inconsistencies cautiously.

### 3. Data Creation
- Extracted age from `DateOfBirth`.
- Created categorical age groups (`<18`, `18-24`, etc.).
- Prepared additional features for analysis (e.g., employment status, social media usage).

### 4. Data Analysis
- Identified demographic and behavioural trends among mule accounts.
- Found that:
  - **Students** had the highest proportion of mule accounts.
  - **35–44-year-old males** were highly represented among flagged accounts.
  - **Social media usage** was higher in mule accounts.
  - **Unemployed/Retired individuals** showed account balance patterns worth deeper investigation.

### 5. Data Visualization
Used bar charts to visualise:
- Proportion of mule accounts by **age group** and **gender**.
- Proportion of mule accounts by **employment status**.
- **Social media usage hours** vs. mule status.
- **Average account balances** across mule vs. non-mule accounts.

---

## Key Insights

- Younger users and those with lower or unstable income (e.g., students, unemployed) are at higher risk of being exploited as money mules.
- Social media usage is a potential indicator of mule activity, possibly due to scam exposure.
- The 35–44 male demographic shows notable representation in flagged accounts.

---

## Recommendations to Experian

1. **Targeted Education Campaigns**: Especially for students and young adults, focusing on social media safety and online job scams.
2. **Behaviour-Based Alerts**: Use patterns like frequent social media usage, low average balances, and high transaction counts to flag at-risk accounts.
3. **Enhanced Onboarding Checks**: Stricter KYC checks for account holders in higher-risk demographic groups.

---

## Final Output

The analysis and visual insights were compiled into a presentation to communicate findings clearly to a non-technical audience. This project serves as a practical demonstration of real-world data science skills including:

- Data wrangling
- Exploratory data analysis
- Feature engineering
- Visualisation and storytelling

---

## Author

**Majidu Rahman**  
Completed as part of the [Experian Step Up Challenge]
Virtual Work Experience Program – 2025

---
