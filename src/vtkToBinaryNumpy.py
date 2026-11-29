"""
author: FPelzer
This Scripts provide functions to load vtk greyscale images, 
perform binary segmentation and save them to numpy arrays.
It also provides a function to display slices of the result 3D numpy array images in matplotlib.
"""
import zipfile
import tempfile
import os
import vtk
import utils as u
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from vtk.util.numpy_support import vtk_to_numpy

def vtk_image_to_numpy(file_path):
    """ Reads a .vtk file containing grayscale 3D image data and converts it to a NumPy array. 
    Input:
    file_path: str, path to the .vtk file
    Output:
    np_array: 3D numpy array representing the image, axis order (x,y,z)
    careful! NOT (z,y,x) which sometimes used in medical imaging.
    this can be altered in the code!
    """
    # Read the .vtk file
    reader = vtk.vtkStructuredPointsReader()  
    reader.SetFileName(file_path)
    reader.Update()

    # Extract image data
    image_data = reader.GetOutput()
    #return dimX,eimY,dimZ
    dims = image_data.GetDimensions()

    # Convert VTK array to NumPy
    vtk_array = image_data.GetPointData().GetScalars()
    #docu is here: https://docs.vtk.org/en/latest/api/python/vtkmodules/vtkmodules.util.numpy_support.html#vtkmodules.util.numpy_support.vtk_to_numpy
    #orderin is x fastest, then y, then z see: https://book.vtk.org/en/latest/VTKBook/05Chapter5.html
    np_array = vtk_to_numpy(vtk_array)

    # Reshape to 3D volume 
    #disclaimer: check again if this is correct!
    #depending on how vtk is created dims might have to be reversed.
    #this will result in axis order (z,y,x) which is common for 3D images.
    #np_array = np_array.reshape(dims[::-1])  

    #I believe this will result in axis order (x,y,z), which is mathematically intuitive for coordinates.
    #Medical piplines often use (z,y,x) though!
    #np_array = np_array.reshape(dims)  

    
    #the code above produced wrong axis ordering!
    #I will use Fortran order to reshape, which should preserve the original Axis ordering of the VTK file, resulting in (x,y,z).
    np_array = np_array.reshape(dims, order="F")

    return np_array

def read_vtk_zip_to_numpy(zip_path, num_files):
    """Extracts and reads a specific number of .vtk files from a ZIP, converting them to NumPy arrays."""
    vtk_arrays = []

    with zipfile.ZipFile(zip_path, 'r') as z:
        vtk_file_iter = (f for f in z.namelist() if f.endswith('.vtk'))  # Generator to avoid full list

        for vtk_file in zip(vtk_file_iter, range(num_files)):  # Process only num_files
            with tempfile.NamedTemporaryFile(delete=False, suffix=".vtk") as temp_vtk:
                temp_vtk.write(z.read(vtk_file[0]))  # Extract single file
                temp_vtk_path = temp_vtk.name
            
            try:
                np_array = vtk_image_to_numpy(temp_vtk_path) 
                vtk_arrays.append(np_array)
            finally:
                os.remove(temp_vtk_path)  # Clean up temp file

    return vtk_arrays

def read_vtk_zip_with_domains(zip_path, csv_path, num_files, ground_truth_cols):
    """
    Reads VTK files from a ZIP, extracts Domain numbers, cleans the CSV's 'Domain' column,
    and matches each file with the selected ground truth columns (assumed to be floats).
    """
    # Load CSV ground truth data
    df = pd.read_csv(csv_path)
    
    # Clean up the column names (remove leading/trailing spaces)
    df.columns = df.columns.str.strip()
    
    # Convert the 'domain' column to string (in case it is numeric) and remove spaces
    if "Domain" not in df.columns:
        raise ValueError("CSV must contain a 'Domain' column.")
    df["Domain"] = df["Domain"].astype(str).str.strip()
    
    # Check that all required ground truth columns are present
    for col in ground_truth_cols:
        if col not in df.columns:
            raise ValueError(f"Ground truth column '{col}' is missing in CSV.")
    
    # Create a lookup: domain -> ground truth values (only selected columns)
    # Ground truth values are floats, so no string stripping is necessary here.
    ground_truth_dict = dict(zip(df["Domain"], df[ground_truth_cols].values))
    
    vtk_data_list = []
    labels_list = []

    with zipfile.ZipFile(zip_path, 'r') as z:
        vtk_files = sorted([f for f in z.namelist() if f.endswith('.vtk')])

        for vtk_file in vtk_files[:num_files]:
            # Clean the filename if necessary and extract domain number
            vtk_file_clean = vtk_file.strip()
            domain_number = u.extract_domain_from_filename(vtk_file_clean).strip()

            if domain_number not in ground_truth_dict:
                print(f" Warning: No ground truth for domain {domain_number}, skipping {vtk_file}.")
                continue

            # Extract file to a temporary file, read it, then delete the temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".vtk") as temp_vtk:
                temp_vtk.write(z.read(vtk_file))
                temp_vtk_path = temp_vtk.name

            try:
                np_array = vtk_image_to_numpy(temp_vtk_path)  # Your existing function
                vtk_data_list.append(np_array)
                labels_list.append(ground_truth_dict[domain_number])
            finally:
                os.remove(temp_vtk_path)

    return np.array(vtk_data_list), np.array(labels_list)

def save_numpy_compressed(array, file_path):
    np.savez_compressed(file_path, array=array)
    print(f"Compressed array saved to {file_path}.npz")

def load_numpy_compressed(file_path):
    data = np.load(file_path + ".npz")
    return data["array"]

def apply_threshold(image_array, threshold=25500):
    """ Converts grayscale image to binary segmentation using a threshold. """
    binary_image = (image_array > threshold).astype(np.uint8)  # Convert to 0 or 1
    return binary_image

def convert_all_vtk_in_folder_and_save_there(vtk_folder_path, binary_segmentation):
    """Converts all .vtk files in a folder to NumPy arrays and saves them as .npz files."""
    # Default output folder
    output_folder_name = 'dataNumpy'
    output_folder = os.path.join(vtk_folder_path, output_folder_name)

    
    # Ensure the output directory exists
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Get all .vtk files in the folder
    vtk_files = [f for f in os.listdir(vtk_folder_path) if f.endswith('.vtk')]

    # Process each .vtk file
    for vtk_file in vtk_files:
        vtk_file_path = os.path.join(vtk_folder_path, vtk_file)

        # Get the base filename (without the extension) of the .vtk file
        base_filename = os.path.basename(vtk_file).replace('.vtk', '')
        
        # Convert the VTK file to NumPy array
        np_array = vtk_image_to_numpy(vtk_file_path)
        
        # Apply binary segmentation if needed
        if binary_segmentation:
            np_array = apply_threshold(np_array)
            npz_file_path = os.path.join(output_folder, f"{base_filename}_binary")
        else:
            # Create the path for the .npz file in the output folder
            npz_file_path = os.path.join(output_folder, f"{base_filename}")
        
        # Save the NumPy array as a compressed .npz file
        save_numpy_compressed(np_array, npz_file_path)

def displaySliceOfBothImages(grayScaleImage,binaryImage,slice_idx=20):
    #display shape of original and binary image, should be the same.
    print(f"Grayscale shape: {grayScaleImage.shape}, Binary shape: {binaryImage.shape}")
    #display a slize of both images before and after segmentation.
    slice_idx = 20  # Middle slice
    # Plot binary image
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(binaryImage[slice_idx], cmap="gray")
    axes[0].set_title("Binary Slice")
    # Plot greyscale image
    axes[1].imshow(grayScaleImage[slice_idx], cmap="gray")
    axes[1].set_title("Grayscale Slice")
    plt.show()
    plt.tight_layout()

#test program
def main():
    # adapt these paths to your local data
    file_path = r"path/to/your/volume.vtk"
    #grayscaleImage = vtk_image_to_numpy(file_path)
    #binaryImage = apply_threshold(grayscaleImage, threshold=25500)
    #displaySliceOfBothImages(grayscaleImage,binaryImage,slice_idx=20)
    
    #testname = r"FH01-1_mu_Dev_CTIF_G11-Sig10_VE-067036.vtk"

    zip_path = r"path/to/your/vtk_volumes.zip"
    csv_path = r"path/to/your/ground_truth.csv"
    num_files_to_read = 5  # Adjust this number
    ground_truth_cols = ["S11", "S22"]  # Choose only relevant columns

    X, y = read_vtk_zip_with_domains(zip_path, csv_path, num_files_to_read, ground_truth_cols)

    print(f"Dataset shape: {X.shape}, Labels shape: {y.shape}")

#run testcase in main, normally this script just defines function for usage in other scripts.
if __name__ == "__main__":
    main() 
