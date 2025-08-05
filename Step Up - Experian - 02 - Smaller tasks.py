import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns # Often used with matplotlib for nicer plots

# """
# This Data Scientist Inspired task will focus on the full data journey - from reading in and auditing the data, to cleaning it,
# creating new data points and using all of the available data to infer useful insights and observe patterns.
# """

# %% Background
"""
The context of this task is as follows:
    - A high-profile bank has identified that several of their accounts have recently been used as 'Money Mules'.
    - They have tasked you with conducting some data analytics and investigation to provide them with a list of key predictors for accounts
      that are more likely to become mules.
    - To achieve this, they have provided three data files (in .csv format):
        - 'Account Data.csv': Information about the bank accounts themselves
        - 'Account Holder Data.csv': Personal Information about the account holders
        - 'Mule FLag.csv': A file containing a flag which shows if an account has been a mule or not

NOTE: All of the data in this task is synthetic (meaning we have generated it and it is not real!). In reality, we have to be very careful
how we use personal data and who we share it with. The patterns in the data, however, are similar to patterns that we have observed ourselves
when we have conducted investigations into money mules.
"""

# %% Part 1 - Set Up
"""
We used Spyder (Version 6.x) as our IDE for this tasks and used pip install to add the required packages. Feel free to use whatever IDE and environment
management tool you are most comfortable with. If you need a free tool to set up your environment and IDE we recommend Anaconda (it's free!)
"""
# 1.01 - Read in packages that you will need to complete this task.
# These should be pandas, numpy (if you want to use it), datetime (for working out age later) and a graphing package (we used Matplotlib)
# pandas, datetime, matplotlib, and seaborn imported above. Numpy can be imported if needed for specific steps.

# 1.02 - Read in the three files that you have been supplied with.
# Use pd.read_csv with a file path
try:
    df_account = pd.read_csv('Step Up - Experian Account Data.csv')
    df_account_holder = pd.read_csv('Step Up - Experian Acount Holder Data.csv')
    df_mule_flag = pd.read_csv('Mule Flag.csv')
    print("Successfully read in all data files.")

except FileNotFoundError as e:
    print(f"Error reading file: {e}. Please ensure the CSV files are in the correct directory.")
    # In a real script, you might want to exit or handle the error more robustly
    # For this example, we'll assume the files are present.

# %% Part 2 - Data Audit (Conceptual - performed before coding cleaning steps)
"""
We always need to understand the data we have been provided with - what columns we have, how well they are populated and whether the data aligns
with what we were told we would be given.
"""
# 2.01 - Perform some high-level check on the three files to see what columns we have and how well populated they are.
# This was performed conceptually in the previous steps, examining columns, value counts, duplicates, and file lengths using methods like:
# df_account.columns
# df_account_holder.columns
# df_mule_flag.columns
# df_account.info()
# df_account_holder.info()
# df_mule_flag.info()
# df_account.isnull().sum()
# df_account_holder.isnull().sum()
# df_mule_flag.isnull().sum()
# df_account.duplicated(subset=['Identifier']).sum()
# df_account_holder.duplicated(subset=['Identifier']).sum()
# df_mule_flag.duplicated(subset=['Identifier']).sum()

# 2.02 - Note down any issues/ findings - we will work to resolve these in the next section.
# Findings from the audit: Missing values in several columns, duplicate 'Identifier' rows in Account Holder data, potential ID mismatches across files.

# %% Part 3 - Data Cleaning
"""
The data cleaning phase is really important, because we need to make sure that the information that goes into the analysis is of good quality.
If it isn’t, any conclusions we make, or any predictive power of our models can be worsened.
"""
# 3.01 - Make sure there are no duplicated rows in the data.
# Use df.drop_duplicates()
df_account.drop_duplicates(subset=['Identifier'], inplace=True)
df_account_holder.drop_duplicates(subset=['Identifier'], inplace=True)
df_mule_flag.drop_duplicates(subset=['Identifier'], inplace=True)
print("Removed duplicate rows based on 'Identifier' in each file.")

# 3.02 - Decide what the best thing to do with any missing data is.
# Set default values (we use logic here to suggest a sensible missing value, or keep a blank/ default value if that makes more sense)
# Note that we have to be careful to not just assign a value that will impact our analysis/ conclusions later
# For now, we will keep missing values as they are. Decisions on imputation or default values will be made during analysis if needed.
print("Missing values noted and will be addressed during analysis if required.")


# 3.03 - Complete any other outstanding tasks from the audit.
# Merge the three dfs together
# Merge mule flag first to keep all accounts with a flag, then add account and account holder details.
# Using a 'left' merge on df_mule_flag ensures we keep all records that have a mule flag status.
df_merged = pd.merge(df_mule_flag, df_account, on='Identifier', how='left')
df_merged = pd.merge(df_merged, df_account_holder, on='Identifier', how='left')
print("Merged the three dataframes into df_merged.")

# Display the first few rows and info of the merged dataframe to verify
print("\nMerged Dataframe Head:")
print(df_merged.head())

print("\nMerged Dataframe Info:")
df_merged.info()

# %% Part 4 - Data Creation
"""
We have the raw data, but in order to get useful insight from it we often need to create new data points by combining,
synthesising and performing operations on the data we have.
"""
# 4.01 - Create an age column using Date of Birth. You can use today's date to calculate this.
# You will need to convert the date of birth from a string to a date object then compare it to today's date.
# Handle potential missing DateOfBirth values by coercing errors to NaT (Not a Time)

if 'DateOfBirth' in df_merged.columns:
    print("Unique values in DateOfBirth before conversion (sample):")
    try:
        # Show a few unique values to identify non-standard entries
        print(df_merged['DateOfBirth'].astype(str).unique()[:20]) 
    except Exception as e:
        print(f"Error trying to display unique values: {e}")
    
    print(f"dtype of 'DateOfBirth' BEFORE conversion: {df_merged['DateOfBirth'].dtype}") # ADD THIS LINE
    df_merged['DateOfBirth'] = pd.to_datetime(df_merged['DateOfBirth'], format='%d/%m/%Y', errors='coerce')
    print(f"dtype of 'DateOfBirth' AFTER conversion: {df_merged['DateOfBirth'].dtype}") # ADD THIS LINE

else:
    print("'DateOfBirth' column not found. Age calculation will be affected.")
    # Consider adding a placeholder 'Age' column if DateOfBirth is missing
    # df_merged['Age'] = pd.NA 

today = datetime.now().date()
# Calculate age in years, accounting for leap years
# Check if 'DateOfBirth' is now actually datetime
if 'DateOfBirth' in df_merged.columns and pd.api.types.is_datetime64_any_dtype(df_merged['DateOfBirth']):
    # Create a boolean mask for non-NaT dates
    valid_dates_mask = df_merged['DateOfBirth'].notna()
    # Initialize Age column with NA (pandas' missing value representation)
    df_merged['Age'] = pd.NA 
    # Calculate age only for valid dates
    # Ensure we are subtracting date from date, then getting days
    # .dt.date converts datetime64[ns] to Python date objects
    df_merged.loc[valid_dates_mask, 'Age'] = df_merged.loc[valid_dates_mask, 'DateOfBirth'].apply(
        lambda x: (today - x.date()).days / 365.25 if pd.notnull(x) else pd.NA
    )
else:
    print("Warning: 'DateOfBirth' column is not in datetime format after conversion. Age calculation cannot proceed as intended.")
    if 'DateOfBirth' in df_merged.columns:
        print(f"Current dtype of 'DateOfBirth': {df_merged['DateOfBirth'].dtype}")
    df_merged['Age'] = pd.NA # Assign NA if conversion failed or column missing

print("\nCreated 'Age' column.")

# 4.02 - Create some bins for age to make it categorical (e.g. 18 - 24, 25 - 35, 35 - 45 etc.). You could repeat this with other data points.
# pd.cut, supplied with bins and labels can make this more simple.
# Define age bins and labels
age_bins = [0, 18, 25, 35, 45, 55, 65, 101] # Added 101 to include ages up to 100 in the last bin
age_labels = ['<18', '18-24', '25-34', '35-44', '45-54', '55-64', '65+']

# Create 'Age_Group' column
# Convert 'Age' to a float type for pd.cut, this changes pd.NA to np.nan which pd.cut handles
age_for_binning = pd.to_numeric(df_merged['Age'], errors='coerce')
df_merged['Age_Group'] = pd.cut(age_for_binning, bins=age_bins, labels=age_labels, right=False)

print("Created 'Age_Group' column with bins.")

# Display the first few rows with the new columns
print("\nMerged Dataframe Head with new columns:")
print(df_merged[['Identifier', 'DateOfBirth', 'Age', 'Age_Group']].head())

print("\nValue counts for Age_Group:")
print(df_merged['Age_Group'].value_counts(dropna=False))

# %% Part 5 - Data Analysis
"""
Data analysis involves examining, transforming and modelling the data to discover useful information, draw conclusions, and support decision-making.
It utilizes various techniques and tools to identify patterns, trends, and relationships within data sets.
"""
# 5.01 - Group the data to see if you can spot any trends.
# Use pd.groupby() with columns to group.
# Group by Age_Group and Gender to see the distribution of MuleAccount flag
print("\nAnalyzing trends by Age Group and Gender:")
analysis_age_gender = df_merged.groupby(['Age_Group', 'Gender'])['MuleAccount'].agg(['count', 'sum', 'mean']).reset_index()
analysis_age_gender.rename(columns={'count': 'TotalAccounts', 'sum': 'MuleAccounts', 'mean': 'ProportionMule'}, inplace=True)
print(analysis_age_gender)

# 5.02 - Can you pull together a list of characteristics (personal/ account) that have the highest number of mule accounts?
# Use age and gender as a good starting point
print("\nCharacteristics with highest number/proportion of mule accounts:")

# Sort by the number of mule accounts
analysis_age_gender_sorted_count = analysis_age_gender.sort_values(by='MuleAccounts', ascending=False)
print("\nBy Number of Mule Accounts (Age Group and Gender):")
print(analysis_age_gender_sorted_count)

# Sort by the proportion of mule accounts (excluding groups with very few accounts for reliability)
# Filtering out small groups to make proportion analysis more reliable
analysis_age_gender_filtered = analysis_age_gender[analysis_age_gender['TotalAccounts'] > 10].copy() # Use .copy() to avoid SettingWithCopyWarning
analysis_age_gender_sorted_proportion = analysis_age_gender_filtered.sort_values(by='ProportionMule', ascending=False)
print("\nBy Proportion of Mule Accounts (Age Group and Gender, filtered by TotalAccounts > 10):")
print(analysis_age_gender_sorted_proportion)

# You can extend this to other characteristics as well
print("\nAnalyzing trends by Employment Status:")
analysis_employment = df_merged.groupby('EmploymentStatus')['MuleAccount'].agg(['count', 'sum', 'mean']).reset_index()
analysis_employment.rename(columns={'count': 'TotalAccounts', 'sum': 'MuleAccounts', 'mean': 'ProportionMule'}, inplace=True)
analysis_employment_sorted_proportion = analysis_employment[analysis_employment['TotalAccounts'] > 10].copy().sort_values(by='ProportionMule', ascending=False) # Use .copy()
print("\nBy Proportion of Mule Accounts (Employment Status, filtered by TotalAccounts > 10):")
print(analysis_employment_sorted_proportion)

# Example for another characteristic: Social Media Usage Hours (binning might be needed for better analysis)
# For simplicity, let's look at average social media hours for mule vs non-mule accounts
print("\nAnalyzing Social Media Usage Hours for Mule vs Non-Mule Accounts:")
analysis_social_media = df_merged.groupby('MuleAccount')['SocialMediaUsageHours'].mean().reset_index()
print(analysis_social_media)

# You could similarly analyze other columns like Income, CreditScore, Transaction counts, etc.
# Example: Analyzing AverageBalance for Mule vs Non-Mule Accounts
print("\nAnalyzing Average Balance for Mule vs Non-Mule Accounts:")
analysis_balance = df_merged.groupby('MuleAccount')['AverageBalance'].mean().reset_index()
print(analysis_balance)


# %% Part 6 - Data Visualisation
"""
Data visualization is the graphical representation of data to help people understand complex information quickly and easily.
It uses charts, graphs, maps, and other visual tools to highlight patterns, trends, and insights within the data.
"""
# 6.01 - Create some charts to illustrate your findings. These make it easier to present our findings back to the bank!
# matplotlib makes it relatively straightforward to create charts. Have a play around with this!

# Set a style for the plots for better aesthetics
plt.style.use('seaborn-v0_8-whitegrid')

# Plot Proportion of Mule Accounts by Age Group and Gender
plt.figure(figsize=(12, 6))
sns.barplot(x='Age_Group', y='ProportionMule', hue='Gender', data=analysis_age_gender_filtered)
plt.title('Proportion of Mule Accounts by Age Group and Gender')
plt.xlabel('Age Group')
plt.ylabel('Proportion of Mule Accounts')
plt.ylim(0, analysis_age_gender_filtered['ProportionMule'].max() * 1.1) # Set y-limit for better visualization
plt.show()

# Plot Proportion of Mule Accounts by Employment Status
plt.figure(figsize=(10, 6))
sns.barplot(x='EmploymentStatus', y='ProportionMule', data=analysis_employment_sorted_proportion)
plt.title('Proportion of Mule Accounts by Employment Status')
plt.xlabel('Employment Status')
plt.ylabel('Proportion of Mule Accounts')
plt.xticks(rotation=45, ha='right') # Rotate labels for readability
plt.ylim(0, analysis_employment_sorted_proportion['ProportionMule'].max() * 1.1) # Set y-limit
plt.tight_layout() # Adjust layout to prevent labels overlapping
plt.show()

# Plotting the count of mule accounts by age group and gender as well might be useful
plt.figure(figsize=(12, 6))
sns.barplot(x='Age_Group', y='MuleAccounts', hue='Gender', data=analysis_age_gender_sorted_count)
plt.title('Number of Mule Accounts by Age Group and Gender')
plt.xlabel('Age Group')
plt.ylabel('Number of Mule Accounts')
plt.show()

# Example: Plotting average social media usage for mule vs non-mule accounts
plt.figure(figsize=(7, 5))
sns.barplot(x='MuleAccount', y='SocialMediaUsageHours', data=analysis_social_media)
plt.title('Average Social Media Usage Hours for Mule vs Non-Mule Accounts')
plt.xlabel('Mule Account (0: No, 1: Yes)')
plt.ylabel('Average Social Media Usage Hours')
plt.xticks([0, 1], ['Non-Mule', 'Mule']) # Label x-axis ticks
plt.show()

# Example: Plotting average balance for mule vs non-mule accounts
plt.figure(figsize=(7, 5))
sns.barplot(x='MuleAccount', y='AverageBalance', data=analysis_balance)
plt.title('Average Account Balance for Mule vs Non-Mule Accounts')
plt.xlabel('Mule Account (0: No, 1: Yes)')
plt.ylabel('Average Balance')
plt.xticks([0, 1], ['Non-Mule', 'Mule']) # Label x-axis ticks
plt.show()
