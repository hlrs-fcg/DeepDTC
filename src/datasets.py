import os
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import utils as u
import vtkToBinaryNumpy as vtknp

# Dataset for loading vtk images with on-the-fly augmentation for cube elasticity tensors
class LazyAugmentedVTKDataset(Dataset):
    def __init__(
            self, 
            vtk_folder_path,
            csv_path, 
            ground_truth_cols, 
            file_extension=".vtk",
            normalize_labels=False,
            augment_all=False,
            augmentor=None):
        #set vtk folder path
        self.folder_path = vtk_folder_path
        #define if all augmentations should be applied or just one.
        self.augment_all = augment_all
        self.augmentor = augmentor
        self.num_rots = 24 if augment_all else 1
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
        self.ground_truth_dict = ground_truth_dict
        self.ground_truth_cols = ground_truth_cols
        self.file_list = [
            os.path.join(self.folder_path, f.name)
            for f in os.scandir(self.folder_path)
            if f.is_file() and f.name.endswith(file_extension)
        ]

        # Compute normalization stats if normalization is used.
        self.normalize_labels = normalize_labels
        if normalize_labels:
            ground_truth_values = np.array(list(ground_truth_dict.values()))
            self.C_mean = ground_truth_values.mean(axis=0)
            self.C_std = ground_truth_values.std(axis=0)
        else:
            self.C_mean = None
            self.C_std = None
    #lenght is all files times all applied rotations for augmentaiton
    def __len__(self):
        return len(self.file_list)*self.num_rots

    def __getitem__(self, idx):
        #there are 24 possible rotations for cube symmetry (how many are applied depends on num_rots)
        #base idx is the index of the oririginal unrotated vtk volume
        #rot idx is which of the num_rots rotations is applied
        base_idx = idx // self.num_rots
        rot_idx = idx % self.num_rots

        vtk_file = self.file_list[base_idx]
        domain_number = u.extract_domain_from_filename(vtk_file).strip()
        np_array = vtknp.vtk_image_to_numpy(vtk_file)
        #thats the volume as torch tensor
        volume = torch.tensor(np_array, dtype=torch.float32).unsqueeze(0)
        #this is the corresponding elasticity tensor
        C = torch.tensor(self.ground_truth_dict[domain_number], dtype=torch.float32)

        if self.normalize_labels and self.C_mean is not None:
            C = (C - torch.tensor(self.C_mean, dtype=torch.float32)) / torch.tensor(self.C_std, dtype=torch.float32)
        
        #apply augmentation if specified (only activate for training dataset!)
        if self.augment_all and self.augmentor is not None:
            volume, C = self.augmentor.apply_by_index(volume, C, rot_idx)

        #return volume and corresponding elasticity tensor
        return volume, C

    def get_label_stats(self):
        return self.C_mean, self.C_std

        
#Dataset for loading vtk images without storing the whole folder in memory
#this is way more efficient for large datasets than the previous one below.
class LazyVTKDataset(Dataset):
    def __init__(self, vtk_folder_path, csv_path, ground_truth_cols, file_extension=".vtk",normalize_labels=False):
        self.folder_path = vtk_folder_path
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
        self.ground_truth_dict = ground_truth_dict
        self.ground_truth_cols = ground_truth_cols
        self.file_list = [
            os.path.join(self.folder_path, f.name)
            for f in os.scandir(self.folder_path)
            if f.is_file() and f.name.endswith(file_extension)
        ]

        # Compute normalization stats if normalization is used.
        self.normalize_labels = normalize_labels
        if normalize_labels:
            ground_truth_values = np.array(list(ground_truth_dict.values()))
            self.label_mean = ground_truth_values.mean(axis=0)
            self.label_std = ground_truth_values.std(axis=0)
        else:
            self.label_mean = None
            self.label_std = None

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        vtk_file = self.file_list[idx]
        domain_number = u.extract_domain_from_filename(vtk_file).strip()
        np_array = vtknp.vtk_image_to_numpy(vtk_file)
        sample = torch.tensor(np_array, dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(self.ground_truth_dict[domain_number], dtype=torch.float32)

        if self.normalize_labels and self.label_mean is not None:
            label = (label - torch.tensor(self.label_mean, dtype=torch.float32)) / torch.tensor(self.label_std, dtype=torch.float32)

        return sample, label

    def get_label_stats(self):
        return self.label_mean, self.label_std   
    
#simple dataset for vtk images, they need to be stored in X and y, 
# which makes this slow and memory inefficient for large Datasets
# usage of the above LazyVTKDataset is therefore preferred
class VTKDataset(Dataset):
    def __init__(self, X, y, transform=None):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1) #add chanel dimension here greyscale is asumed!
        self.y = torch.tensor(y, dtype=torch.float32)
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        sample = self.X[idx]
        label = self.y[idx]
        if self.transform:
            sample = self.transform(sample)
        return sample, label