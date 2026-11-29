"""
This Script reads a folder that contains 3D greyscale images in vtk format.
It then optionally performs binary segmentation and coverts to numpy arrays.
The Arrays are then saved in a subfolder of the folder that contains the vtk files.
The names are preserved but the data format is .npz which is a compressed numpy array.
Example usage in shell/terminal:
python preprocessVtkToNumpy.py /path/to/your/vtk_folder --binary_segmentation
If you dont want to perform binary segmentation:
python preprocessVtkToNumpy.py /path/to/your/vtk_folder
"""
import os
import vtkToBinaryNumpy as vtknp
import argparse

def main():
    """Main function to parse command-line arguments and call the conversion function."""
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Convert all .vtk files in a folder to compressed .npz files")

    # Add an argument for the folder containing the .vtk files (positional argument)
    parser.add_argument('vtk_folder', type=str, help="Path to the folder containing .vtk files")
    
    # Add an optional argument for binary segmentation (default is False)
    parser.add_argument('--binary_segmentation', action='store_true', 
                        help="Whether to apply binary segmentation (thresholding) on the image data")
    
    # Parse the arguments
    args = parser.parse_args()
    
    # Convert all .vtk files in the given folder and apply binary segmentation if specified
    vtknp.convert_all_vtk_in_folder_and_save_there(args.vtk_folder, args.binary_segmentation)

# If the script is being run directly, call the main function
if __name__ == '__main__':
    main()