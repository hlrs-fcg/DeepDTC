"""
This contains utility functions used in other scripts.
"""
import os
import pandas as pd
import re

def extract_domain_number(image_filename):
    """Extract the domain number from the image filename."""
    parts = image_filename.split('_')
    domain_number = parts[5]  # Assuming domain number is the third part
    return domain_number

def extract_domain_from_filename(filename):
    # Use a regular expression to find the number after "VE-"
    match = re.search(r'VE-(\d+)', filename)
    
    if match:
        # Extract the matched number and convert it to an integer to remove leading zeros
        number = int(match.group(1))
        return str(number)  # Convert back to string if needed
    else:
        return None  # Return None if no match is found

def load_and_filter_csv(csv_file, selected_columns):
    """Load CSV using pandas and select specific columns."""
    df = pd.read_csv(csv_file)
    
    # Filter to keep only the required columns (domain number and the selected columns)
    df_filtered = df[['DomainNumber'] + selected_columns]
    
    return df_filtered

def sort_and_pair_data(image_folder, csv_file, selected_columns):
    """Sort the images and CSV data based on the domain number and select specific columns."""
    # List all image files in the image folder
    image_files = [f for f in os.listdir(image_folder) if f.endswith('.npz')]
    
    # Sort image files based on domain number extracted from filename
    image_files.sort(key=lambda x: extract_domain_number(x))
    
    # Load and filter the CSV data by selected columns
    df_filtered = load_and_filter_csv(csv_file, selected_columns)
    
    # Sort the dataframe by domain number
    df_filtered.sort_values(by='DomainNumber', inplace=True)
    
    # Check that both the sorted image filenames and CSV rows have the same length
    if len(image_files) != len(df_filtered):
        raise ValueError("The number of images does not match the number of CSV rows.")
    
    # Pair the sorted image files with their corresponding CSV rows
    paired_data = [(image_files[i], df_filtered.iloc[i, 1:].values) for i in range(len(image_files))]

    return paired_data
