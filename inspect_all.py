import pandas as pd
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')
data_dir = r"d:\High Score Projects (Sahan)\K134\Predict_Renewable_Energy_Adoption_System\Datasets"

excel_files = [f for f in os.listdir(data_dir) if f.endswith('.xlsx')]
for file in excel_files:
    print(f"--- {file} ---")
    df = pd.read_excel(os.path.join(data_dir, file))
    print(df.columns.tolist())
    print("\n")
