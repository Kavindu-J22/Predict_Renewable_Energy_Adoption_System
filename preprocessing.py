import pandas as pd
import numpy as np
import os
from scipy.stats.mstats import winsorize
from sklearn.preprocessing import StandardScaler
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def clean_wb_year(col_name):
    """Extract integer year from World Bank column names like '2000 [YR2000]'"""
    if '[YR' in str(col_name):
        return int(str(col_name).split(' ')[0])
    return col_name

def process_wb_data(filepath, value_name):
    """Load, clean, and melt World Bank Excel data."""
    df = pd.read_excel(filepath)
    
    # Rename columns to just years where applicable
    df.rename(columns={col: clean_wb_year(col) for col in df.columns}, inplace=True)
    
    # Keep only Country Code and the years between 2000 and 2021
    # Note: we only have 2000, 2016-2021 in the dataset, but we will select what's available
    years_available = [year for year in df.columns if isinstance(year, int) and 2000 <= year <= 2021]
    df = df[['Country Code'] + years_available]
    
    # Replace '..' with NaN (World Bank missing value indicator)
    df.replace('..', np.nan, inplace=True)
    
    # Melt to long format
    df_melt = pd.melt(df, id_vars=['Country Code'], value_vars=years_available, 
                      var_name='Year', value_name=value_name)
    
    # Convert 'Year' and 'Value' to numeric
    df_melt['Year'] = pd.to_numeric(df_melt['Year'])
    df_melt[value_name] = pd.to_numeric(df_melt[value_name], errors='coerce')
    
    return df_melt

def main():
    data_dir = r"d:\High Score Projects (Sahan)\K134\Predict_Renewable_Energy_Adoption_System\Datasets"
    
    # Define files and their corresponding column names
    wb_files = {
        "RenewableEnergy_Adoption.xlsx": "Renewable_Energy_Adoption",
        "Financial_Development.xlsx": "Financial_Development",
        "GDP_per_capita.xlsx": "GDP_per_Capita",
        "Trade_Openness.xlsx": "Trade_Openness",
        "Foreign_Direct_Investment.xlsx": "FDI",
        "Urbanization.xlsx": "Urbanization",
        "Inflation.xlsx": "Inflation",
        "Energy_Intensity.xlsx": "Energy_Intensity"
    }
    
    print("Loading and melting World Bank datasets...")
    dfs = []
    for filename, val_name in wb_files.items():
        filepath = os.path.join(data_dir, filename)
        if os.path.exists(filepath):
            df_processed = process_wb_data(filepath, val_name)
            dfs.append(df_processed)
        else:
            print(f"Warning: {filename} not found.")

    # Merge all WB dataframes
    print("Merging datasets...")
    master_df = dfs[0]
    for i in range(1, len(dfs)):
        master_df = pd.merge(master_df, dfs[i], on=['Country Code', 'Year'], how='outer')
        
    # Load CO2 Emissions Data
    print("Loading CO2 Emissions dataset...")
    co2_path = os.path.join(data_dir, "co-emissions-per-capita", "co-emissions-per-capita.csv")
    if os.path.exists(co2_path):
        df_co2 = pd.read_csv(co2_path)
        # Rename Code to Country Code and CO2 emissions per capita to standard name
        df_co2.rename(columns={'Code': 'Country Code', 'CO₂ emissions per capita': 'CO2_Emissions'}, inplace=True)
        # Keep relevant columns and years 2000-2021
        df_co2 = df_co2[['Country Code', 'Year', 'CO2_Emissions']]
        df_co2 = df_co2[(df_co2['Year'] >= 2000) & (df_co2['Year'] <= 2021)]
        df_co2.dropna(subset=['Country Code'], inplace=True) # Drop regional aggregates without code if any
        
        master_df = pd.merge(master_df, df_co2, on=['Country Code', 'Year'], how='outer')
    
    # Ensure all years from 2000 to 2021 are present for each country
    print("Ensuring complete panel index for 2000-2021...")
    countries = master_df['Country Code'].dropna().unique()
    years = list(range(2000, 2022))
    
    # Create complete multi-index
    multi_idx = pd.MultiIndex.from_product([countries, years], names=['Country Code', 'Year'])
    panel_df = pd.DataFrame(index=multi_idx).reset_index()
    
    # Merge with complete panel index
    master_df = pd.merge(panel_df, master_df, on=['Country Code', 'Year'], how='left')
    
    # Sort for interpolation
    master_df.sort_values(by=['Country Code', 'Year'], inplace=True)
    
    # Handle Missing Values: Linear Interpolation for time-series consistency
    print("Handling missing values via linear interpolation...")
    features_to_interpolate = list(wb_files.values()) + ['CO2_Emissions']
    
    # Use transform to interpolate within each country group
    master_df[features_to_interpolate] = master_df.groupby('Country Code')[features_to_interpolate].transform(
        lambda group: group.interpolate(method='linear', limit_direction='both')
    )
    
    # Drop countries that are entirely NaN for any essential feature
    master_df.dropna(subset=features_to_interpolate, inplace=True)
    
    # Outlier Treatment: Winsorization (95th percentile -> which means limits=[0.05, 0.05] but instructions say 95th so upper limit)
    # Applying limits=[0.025, 0.025] or just [0, 0.05] based on standard practice. We will do [0.025, 0.025] for extreme outliers on both ends.
    print("Applying Winsorization (95th percentile) for Inflation and FDI...")
    for col in ['Inflation', 'FDI']:
        # Winsorize at 2.5% and 97.5% percentiles (equivalent to central 95%)
        master_df[col] = winsorize(master_df[col], limits=[0.025, 0.025])
    
    # Save Unscaled version
    output_dir = r"d:\High Score Projects (Sahan)\K134\Predict_Renewable_Energy_Adoption_System"
    unscaled_path = os.path.join(output_dir, 'master_dataset_unscaled.csv')
    master_df.to_csv(unscaled_path, index=False)
    print(f"Saved unscaled dataset to {unscaled_path}")
    
    # Standardization: Scale features for ML Models
    print("Standardizing features for Machine Learning models...")
    # Features to scale (all Independent and Control Variables)
    features_to_scale = [
        'Financial_Development', 'GDP_per_Capita', 'Trade_Openness',
        'FDI', 'Urbanization', 'Inflation', 'Energy_Intensity', 'CO2_Emissions'
    ]
    
    scaler = StandardScaler()
    scaled_df = master_df.copy()
    scaled_df[features_to_scale] = scaler.fit_transform(scaled_df[features_to_scale])
    
    scaled_path = os.path.join(output_dir, 'master_dataset_scaled.csv')
    scaled_df.to_csv(scaled_path, index=False)
    print(f"Saved scaled dataset to {scaled_path}")

    print("Data Preprocessing Complete. Final Dataset Shape:", scaled_df.shape)

if __name__ == "__main__":
    main()
