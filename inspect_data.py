import pandas as pd
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')
data_dir = r"d:\High Score Projects (Sahan)\K134\Predict_Renewable_Energy_Adoption_System\Datasets"

print("--- Renewable Energy ---")
df_re = pd.read_excel(os.path.join(data_dir, "RenewableEnergy_Adoption.xlsx"))
print(df_re.columns.tolist())

print("--- CO2 Emissions ---")
df_co2 = pd.read_csv(os.path.join(data_dir, "co-emissions-per-capita", "co-emissions-per-capita.csv"))
print(list(df_co2.columns))
print(df_co2.head(2).to_dict('records'))

print("--- Energy Intensity ---")
df_ei = pd.read_excel(os.path.join(data_dir, "Energy_Intensity.xlsx"))
print(df_ei.columns.tolist())
