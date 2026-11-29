# -----------------------------------------------------------------------------
# Script to extract VEs out of their original CT image.
# -----------------------------------------------------------------------------
import os
import sys
import numpy as np 
import math 
import time
import pandas as pd
start_time = time.time()


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# Define ANSI escape sequences for colors
RED = '\033[31m'
GREEN = '\033[32m'
YELLOW = '\033[33m'
RESET = '\033[0m'

GG = f"{GREEN}-- {RESET}"
WW = f"{YELLOW}WW {RESET}"
EE = f"{RED}EE {RESET}"

FMT_SEP = "-------------------------------------------------------------------------------"

def stop_script(exit):
    if exit:
        print(FMT_SEP)
        sys.exit()


def bin_seg(DATA,BINARY_THRESHOLD):
    DATA[DATA < BINARY_THRESHOLD] = 0
    DATA[DATA > BINARY_THRESHOLD] = 1

    return DATA


def voxels_per_VE(SIZE,spacing):
    VOX_VE = np.zeros(3, dtype=int)

    for ii in range(3):
        VOX_VE[ii] = round(SIZE[ii]/spacing[ii])

    return VOX_VE


def max_VEs_per_CT_image(dims,VOX_VE):
    VE_MAX = np.array([0.0,0.0,0.0])

    for ii in range(3):
        VE_MAX[ii] = math.floor(dims[ii]/VOX_VE[ii])

    return VE_MAX


def number_of_the_VE(SECTION,VE_MAX):
    return   int(SECTION[0]) + \
            (int(SECTION[1])*int(VE_MAX[0])) + \
             int(SECTION[2])*int(VE_MAX[0])*int(VE_MAX[1])


def ge_section_from_VE(VE_NO,VE_MAX):
    SECTION = np.zeros(3, dtype=int)

    SECTION[2] = math.floor(VE_NO/ (VE_MAX[0]*VE_MAX[1]))
    SECTION[1] = math.floor((VE_NO - VE_MAX[0]*VE_MAX[1]* SECTION[2]) / VE_MAX[0])
    SECTION[0] = VE_NO - VE_MAX[0]*VE_MAX[1]* SECTION[2] - VE_MAX[0]*SECTION[1]

    return SECTION

# Technically right, practically wrong by one increment
def output_dimensions(SIZE,spacing):
    return np.around(np.array([SIZE[2]/spacing[2], \
                               SIZE[1]/spacing[1], \
                               SIZE[0]/spacing[0] ]),0).astype(int)

def get_origin_section(SECTION,SIZE):
    return SECTION*SIZE

# It's more precise then the get_origin_section
def get_origin_spacing(SECTION,SIZE,spacing):
    
    # Initialize
    origin = np.zeros(3, dtype=float)

    # Position by size, round
    origin = SECTION*np.around(SIZE/spacing,0)*spacing

    # Bpoint (boundary point, see Fortran, DTC) + half voxel for position in space
    origin = origin + (spacing*(1+0.5)) 

    return origin

# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------


SIZES = [0.6, 1.2, 2.4, 4.8, 9.6]

print(FMT_SEP)
print(f"-- DTC VE Exporter")
print(f"-- gebert@hlrs.de")
# print(FMT_SEP)
# Still valid, but users should be trained well enough :-)
# print(f"{YELLOW}WW It is highly advised not to call this script in a loop.{RESET}")
print(FMT_SEP)

# -----------------------------------------------------------------------------
# Define an input image
# Hard coded, because we only work with one image for now.
# -----------------------------------------------------------------------------
BINARY_SEGMENTATION = True
# BINARY_SEGMENTATION = False
BINARY_THRESHOLD = 25500

SET_ORIGIN = True
# SET_ORIGIN = False

DRY_RUN=True
DRY_RUN=False


# Unfiltered dataset; requires commenting out the offsets!
# IN_FILE = 'FH01-1_mu_Prod_vtk_original.raw'
# dims = np.array([2940, 2940, 2141])

IN_FILE = 'FH01-1_mu_Dev_CTIF_G11-Sig10.raw'
spacing = np.array([0.01495, 0.01495, 0.01495])
dims = np.array([2930,2928,2130])
img_size = spacing*dims

data_directory = "vtk_data_06_segmented_25500/"


COVO_FILE = "FH01-1_mu_pro_dtc_gt-255k-06.covo"
 


if not SET_ORIGIN:
    print("-- VTK origin set to zero.")
    origin = np.zeros(3, dtype=int)


if not BINARY_SEGMENTATION:
    print("-- Binary segmentation is not requested.")

if not DRY_RUN:
    print("-- This is a production, NOT a dry run.")


if not os.path.exists(data_directory):
    os.makedirs(data_directory)  
    print("-- Creating the vtk data directory in: "+data_directory)

print(FMT_SEP)

# -----------------------------------------------------------------------------
# Housekeeping for input arguments
# -----------------------------------------------------------------------------
exit=False

if not os.path.exists(IN_FILE) and not DRY_RUN:
    print(f""+EE+" The input file {IN_FILE} does not exist.")
    exit=True

if not os.path.exists(COVO_FILE) and not DRY_RUN:
    print(f""+EE+" The input file {COVO_FILE} does not exist.")
    exit=True
else:
    with open(COVO_FILE, 'r') as file:
        line_count = len(file.readlines())



num_args = len(sys.argv) - 1  
if num_args != 1:
    print(EE+"Please provide the arguments for:")
    print(EE+"<Number of VEs from list>  - E.g.: 100")
    print(EE+"Any negative number: All VEs of the list")
    stop_script(True)

try:
    VE_count = int(sys.argv[1])

    if VE_count > line_count-1:
        print(WW + "" + str(VE_count) + " VEs are requested, but only " + str(line_count-1) + " VEs are available.")
        print(WW + "Setting the number of requested VEs to " + str(line_count-1))
        print(FMT_SEP)
        VE_count = line_count-1


except ValueError:
    print(EE+" VE size(argument 1 is not an integer number.")
    stop_script(True)


SIZE = 0.6
SIZE = np.array([SIZE,SIZE,SIZE])






# -----------------------------------------------------------------------------
# Reading the csv file
# -----------------------------------------------------------------------------
df = pd.read_csv(COVO_FILE)

print("-- Reading " + COVO_FILE)


# -----------------------------------------------------------------------------
# Read input and copy to output
# -----------------------------------------------------------------------------
if not DRY_RUN:
    print("-- Reading", IN_FILE)
    print("-- Please ensure the correct data type for binary import in this script.")
    if IN_FILE[-4:] == ".vtk":
        print("WW VTK import currently not properly implermented!")
        stop_script(True)

    elif IN_FILE[-4:] == ".raw":
        BINARY_DATA = np.fromfile(IN_FILE, dtype=np.int32)
        # BINARY_DATA.newbyteorder().byteswap(inplace=True)

    BINARY_DATA=BINARY_DATA.reshape((dims[2], dims[1], dims[0]))

print(FMT_SEP)
# Required, because this line with two dashes will be overwritten in the loop.
# print("--")

# -----------------------------------------------------------------------------
# Iterate VEs
# -----------------------------------------------------------------------------
zero_bin_counter = 0
non_cubic = 0
outside_fov = 0
for index, row in df.iterrows():

    # Do not write more vtks then requested.
    if index > VE_count:
        break

    VE_NO = row["Domain"]


    sec_x = row[" Section x"]
    sec_y = row[" Section y"]
    sec_z = row[" Section z"]

    SECTION = np.array([sec_x,sec_y,sec_z])

    # -----------------------------------------------------------------------------
    # Calculate like DTC
    # -----------------------------------------------------------------------------
    
    xa_n_phy = SIZE* SECTION
    x_D = np.around(SIZE/spacing,0).astype(int)

    xa_n = np.round(xa_n_phy/spacing ,0).astype(int)  + 1# + 1 # These boundary points are not required?

    # Image offset
    xa_n[0] = xa_n[0] - 5
    xa_n[1] = xa_n[1] - 5
    xa_n[2] = xa_n[2] - 5

    xe_n = xa_n+x_D

    if SET_ORIGIN:
        origin = get_origin_spacing(SECTION,SIZE,spacing)

    # -----------------------------------------------------------------------------
    # Manage file name, need VE_NO
    # -----------------------------------------------------------------------------
    OUT_FILE = data_directory + "/" + IN_FILE[:-4] + "_VE-" + str(VE_NO).zfill(6) + ".vtk"

    if os.path.exists(OUT_FILE):
        print(f""+EE+OUT_FILE)
        print(EE+"The file already exists. Stopping.")
        stop_script(True)

    if IN_FILE == OUT_FILE:
        print(EE+" The input file and the output file are identical,")
        print(EE+" which for the reason of securing original data is not supported.")
        print(EE + IN_FILE)
        stop_script(True)

    OUTPUT = BINARY_DATA[xa_n[2]:xe_n[2], xa_n[1]:xe_n[1], xa_n[0]:xe_n[0]] 

    # -----------------------------------------------------------------------------
    # Sanity checks
    # -----------------------------------------------------------------------------
    # VE outside FoV
    if  xe_n[0] > dims[0] or \
        xe_n[1] > dims[1] or \
        xe_n[2] > dims[2]:
        outside_fov += 1
        continue

    # VE not cubic
    if  x_D[0] != x_D[1] or x_D[1] != x_D[2]:
        non_cubic += 1
        continue

    # Binary data invalid
    if  np.size(OUTPUT) != np.prod(x_D):
        zero_bin_counter += 1 
        continue

    # -----------------------------------------------------------------------------
    # Binary Segmentation
    # -----------------------------------------------------------------------------
    if BINARY_SEGMENTATION and not DRY_RUN:
        OUTPUT = bin_seg(OUTPUT, BINARY_THRESHOLD)

    # -----------------------------------------------------------------------------
    # Create meta data of the *.vtk file
    # -----------------------------------------------------------------------------

    vtk_header = """\
# vtk DataFile Version 5.1
vtk output
BINARY
DATASET STRUCTURED_POINTS
DIMENSIONS """ + str(x_D[2]) + " " + str(x_D[1]) + " " + str(x_D[0]) + """
SPACING """ + str(spacing[2]) + " " + str(spacing[1]) + " " + str(spacing[0]) + """
ORIGIN """ + str(origin[0]) + " " + str(origin[1]) + " " + str(origin[2]) + """
POINT_DATA """ + str(np.prod(x_D)) + """
SCALARS img int
LOOKUP_TABLE default
"""
    # SCALARS img unsigned_short
    # SCALARS img short

    vtk_footer = """\
METADATA
INFORMATION 0
"""

    # -----------------------------------------------------------------------------
    # Specify the output characteristics
    # -----------------------------------------------------------------------------
    if not DRY_RUN:
        OUTPUT = np.array(OUTPUT, dtype=np.int32)
        OUTPUT.newbyteorder().byteswap(inplace=True)

    # -----------------------------------------------------------------------------
    # Write to file
    # -----------------------------------------------------------------------------
    with open(OUT_FILE, 'wb') as file:
        file.write(vtk_header.encode('utf-8'))
        if not DRY_RUN:
            file.write(OUTPUT)
        file.write(vtk_footer.encode('utf-8'))


print("-- Number of discarded domains:" + str(zero_bin_counter+non_cubic+outside_fov))
print("-- Empty binary:               " + str(zero_bin_counter))
print("-- Non-cubic VEs:              " + str(non_cubic))
print("-- VE outside FoV:             " + str(outside_fov))

print(FMT_SEP)
end_time = time.time()
duration = end_time - start_time
print("-- This script took " + str(np.around(duration,1)) + " seconds to complete.")
print(FMT_SEP)

