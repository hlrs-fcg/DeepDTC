import torch
import numpy as np


# ============================================================
# 1) The 24 rotation matrices of the cube symmetry group O(3)
# ============================================================

def all_24_rotations():
    """
    Returns the 24 proper rotation matrices (det = +1)
    that map a cube onto itself.
    Each is an integer matrix with entries in {-1, 0, 1}.
    """
    R = []
    perms = [
        (0,1,2),
        (0,2,1),
        (1,0,2),
        (1,2,0),
        (2,0,1),
        (2,1,0)
    ]
    signs = [
        (1,1,1),
        (1,1,-1),
        (1,-1,1),
        (1,-1,-1),
        (-1,1,1),
        (-1,1,-1),
        (-1,-1,1),
        (-1,-1,-1)
    ]

    for p in perms:
        for s in signs:
            M = np.zeros((3,3), dtype=np.int32)
            for i in range(3):
                M[i, p[i]] = s[i]
            if np.linalg.det(M) == 1:
                R.append(M)
    #check if all 24 rotations were generated.
    assert len(R) == 24
    return R


# ============================================================
# 2) Voigt (6x6) rotation matrix for strain transformation
# ============================================================

def voigt_matrix(Q):
    """
    Build the 6×6 Voigt rotation matrix T corresponding to rotation Q.
    Engineering shear convention.
    CAFREFUL:
    Engineering shear convention is used in Voigt notation.
    """
    T = np.zeros((6, 6), dtype=np.float64)

    # Normal components
    T[0,0] = Q[0,0]**2
    T[0,1] = Q[0,1]**2
    T[0,2] = Q[0,2]**2
    #for the following 3 terms a factor 2 would have to be added if not using engineering shear.
    #same applies to the shear terms for the rows below.
    T[0,3] = Q[0,1]*Q[0,2]
    T[0,4] = Q[0,0]*Q[0,2]
    T[0,5] = Q[0,0]*Q[0,1]

    T[1,0] = Q[1,0]**2
    T[1,1] = Q[1,1]**2
    T[1,2] = Q[1,2]**2
    T[1,3] = Q[1,1]*Q[1,2]
    T[1,4] = Q[1,0]*Q[1,2]
    T[1,5] = Q[1,0]*Q[1,1]

    T[2,0] = Q[2,0]**2
    T[2,1] = Q[2,1]**2
    T[2,2] = Q[2,2]**2
    T[2,3] = Q[2,1]*Q[2,2]
    T[2,4] = Q[2,0]*Q[2,2]
    T[2,5] = Q[2,0]*Q[2,1]

    # Shear components
    T[3,0] = 2*Q[1,0]*Q[2,0]
    T[3,1] = 2*Q[1,1]*Q[2,1]
    T[3,2] = 2*Q[1,2]*Q[2,2]
    T[3,3] = Q[1,1]*Q[2,2] + Q[1,2]*Q[2,1]
    T[3,4] = Q[1,0]*Q[2,2] + Q[1,2]*Q[2,0]
    T[3,5] = Q[1,0]*Q[2,1] + Q[1,1]*Q[2,0]

    T[4,0] = 2*Q[0,0]*Q[2,0]
    T[4,1] = 2*Q[0,1]*Q[2,1]
    T[4,2] = 2*Q[0,2]*Q[2,2]
    T[4,3] = Q[0,1]*Q[2,2] + Q[0,2]*Q[2,1]
    T[4,4] = Q[0,0]*Q[2,2] + Q[0,2]*Q[2,0]
    T[4,5] = Q[0,0]*Q[2,1] + Q[0,1]*Q[2,0]

    T[5,0] = 2*Q[0,0]*Q[1,0]
    T[5,1] = 2*Q[0,1]*Q[1,1]
    T[5,2] = 2*Q[0,2]*Q[1,2]
    T[5,3] = Q[0,1]*Q[1,2] + Q[0,2]*Q[1,1]
    T[5,4] = Q[0,0]*Q[1,2] + Q[0,2]*Q[1,0]
    T[5,5] = Q[0,0]*Q[1,1] + Q[0,1]*Q[1,0]

    return T

# ============================================================
# 3) Apply rotation to the elasticity tensor (6×6 Voigt matrix)
# ============================================================

def rotate_stiffness(C, T):
    """
    Rotate a 6×6 elasticity tensor C (Voigt notation) using Voigt T matrix.
    C: torch.tensor 6×6
    T: numpy 6×6
    Derivation e.g. from Nye "phyiscal properties of chrystals".
    """
    Tt = torch.tensor(T, dtype=C.dtype, device=C.device)
    return Tt @ C @ Tt.T


# ============================================================
# 4) Rotate the voxel block
# ============================================================

def rotate_voxel(volume, Q):
    """
    Rotate a voxel volume using axis permutation & flips from Q.

    volume: torch.Tensor of shape [1, X, Y, Z]
            axis order is (x, y, z)
    Q: 3×3 integer rotation matrix with det(Q)=+1
       mapping: x'_i = ± x_j

    Returns:
    Rotated volume with the same shape.
    """
    #this function asumes the following:
    #its important that the asumption are met, otherwise the rotation will be wrong.
    # volume axes:
    # dim 0: channel
    # dim 1: x
    # dim 2: y
    # dim 3: z

    vol = volume

    out_axes = []
    signs = []

    for i in range(3):
        row = Q[i]
        j = int(np.argmax(np.abs(row)))   # source axis
        s = int(np.sign(row[j]))          # sign
        out_axes.append(j)
        signs.append(s)

    # Axis permutation
    # +1 because dim 0 is channel
    vol = vol.permute(
        0,
        1 + out_axes[0],  # x'
        1 + out_axes[1],  # y'
        1 + out_axes[2],  # z'
    )

    # Axis flips
    if signs[0] < 0:
        vol = torch.flip(vol, dims=(1,))
    if signs[1] < 0:
        vol = torch.flip(vol, dims=(2,))
    if signs[2] < 0:
        vol = torch.flip(vol, dims=(3,))

    return vol

#helper functions for orthotropic representation:
def vec9_to_C6(v):
    # v: torch tensor shape [9]
    S11,S22,S33,S44,S55,S66,S12,S23,S13 = v.tolist() if not torch.is_tensor(v) else v
    C = torch.zeros((6,6), dtype=v.dtype, device=v.device)
    C[0,0]=S11; C[1,1]=S22; C[2,2]=S33
    C[3,3]=S44; C[4,4]=S55; C[5,5]=S66
    C[0,1]=S12; C[1,0]=S12
    C[1,2]=S23; C[2,1]=S23
    C[0,2]=S13; C[2,0]=S13
    return C

def C6_to_vec9(C):
    # C: torch tensor shape [6,6]
    return torch.stack([
        C[0,0], C[1,1], C[2,2],
        C[3,3], C[4,4], C[5,5],
        C[0,1], C[1,2], C[0,2]
    ])


# ============================================================
# 5) Full augmentation class
# ============================================================

class CubeStiffnessAugmentor:
    """
    Apply cube symmetry rotations to BOTH:
    - 3D voxel block (no interpolation)
    - 6×6 elasticity tensor in Voigt notation (Voigt rotation)

    there are functions to apply a random rotation
    or a specific rotation by index (this is used in the LazyVTKAugmentedDataset)
    or to apply all 24 rotations

    """
    def __init__(self):
        self.R_list = all_24_rotations()
        assert len(self.R_list) == 24

        self.T_list = [voigt_matrix(Q) for Q in self.R_list]
        assert len(self.T_list) == 24

    def apply_by_index(self, volume, C, idx):
        Q = self.R_list[idx]
        T = self.T_list[idx]

        vol_rot = rotate_voxel(volume, Q)

        # --- rotate labels ---
        if C.ndim == 2 and C.shape == (6, 6):
            C_rot = rotate_stiffness(C, T)

        elif C.ndim == 1 and C.numel() == 9:
            C6 = vec9_to_C6(C)
            C6_rot = rotate_stiffness(C6, T)
            C_rot = C6_to_vec9(C6_rot)

        else:
            raise ValueError(f"Unsupported C shape for augmentation: {tuple(C.shape)}")

        return vol_rot, C_rot

    def random_augment(self, volume, C):
        """
        Apply ONE random cube rotation.
        """
        idx = np.random.randint(0, 24)
        return self.apply_by_index(volume, C, idx)

    def apply_all(self, volume, C):
        """
        Apply ALL 24 cube rotations.

        returns:
            volumes: list of 24 rotated volumes
            elasticity_tensors: list of 24 rotated elasticity tensors
        """
        volumes = []
        elasticity_tensors = []

        for i in range(24):
            v_rot, C_rot = self.apply_by_index(volume, C, i)
            volumes.append(v_rot)
            elasticity_tensors.append(C_rot)

        return volumes, elasticity_tensors