from bids.layout import BIDSLayout
import os.path as op
import os
import pandas as pd
from templateflow import api as tflow
import nibabel as nib
import numpy as np
from nilearn import datasets, masking, input_data, image, plotting, surface
import glob
import re
import itertools 
from itertools import chain
from nilearn.masking import apply_mask
import matplotlib.pyplot as plt
from nilearn.input_data import NiftiMasker
from nilearn.surface import load_surf_mesh

fmri_data_dir = '/u/kasi/Lightning_VAE/3D_Static/data/My_fMRI_study/data/ds001338'
save_path = '/raven/u/kasi/Lightning_VAE/3D_Static/data/Transformed_data_voxel/'

# --- Set up the BIDS layoutt and include the derivatives in it
layout = BIDSLayout(fmri_data_dir, derivatives = True, validate = False)

# Extract subject ids
sub_ids = layout.get_subjects()


# Run the whole pipeline to extract significant voxels with timeseries, labels and coordinates 

# Extract particular subject id
sub_int = int(os.getenv('SLURM_ARRAY_TASK_ID', '0'))

# extract the files of the subject for all runs
preproc_functional_files = layout.get(subject = sub_ids[sub_int], datatype = 'func', desc = 'preproc', 
                                      extension = '.nii.gz', return_type = 'filename',scope='all')
print('\nSubject''s', sub_ids[sub_int], 'preprocessed functional images:')

# Separate denoise and preprocessed files
denoise_files = [f for f in preproc_functional_files if 'denoise' in f]
preproc_files = [f for f in preproc_functional_files if 'denoise' not in f]

# Extract signifacant atals according to the data
atlas = tflow.get('MNI152NLin2009cAsym', resolution=2, atlas='Schaefer2018', desc='200Parcels17Networks')
atlas_map = nib.load(atlas)

# Extract Labels for the voxels
labels_data = tflow.get('MNI152NLin2009cAsym', atlas='Schaefer2018', desc='200Parcels17Networks', extension='.tsv')
labels_data = pd.read_csv(labels_data, sep='\t')
labels_dic = labels_data.set_index('index')['name'].to_dict()

# Extract brain mask
brain_mask = nib.load(tflow.get('MNI152NLin2009cAsym', resolution=2, desc="brain", suffix="mask"))

# Extract voxel indices and voxel world coordinates
voxel_indices = np.array(np.nonzero(atlas_map.get_fdata())).T
print(voxel_indices.shape)

voxel_world_coords = nib.affines.apply_affine(atlas_map.affine, voxel_indices)
print(voxel_world_coords.shape)

# Merge the all runs and craete 2d matrix of significant voxels
merged = image.concat_imgs(sorted(preproc_files))
merged = image.resample_img(merged, target_affine=atlas_map.affine, target_shape=atlas_map.shape, 
                            interpolation='continuous', copy=True, order='F', clip=True, fill_value=0, 
                            force_resample=False)

# Creating empty dataframe to save details of voxels and labels
img_timesteps = merged.shape[-1]
columns_name = list(itertools.chain(range(0, img_timesteps)))
data_info = pd.DataFrame(columns = columns_name)
    
coords_list = []
for i, (k, v) in enumerate(labels_dic.items()):
    idx = k
    # Select only the voxels of the map for which the value is equal to the this index.
    map_idx = image.math_img('img == %s' % idx,img=atlas)
    #saving coordinates of the voxels
    coords_list.append(np.argwhere(atlas_map.get_fdata() == int(idx)))
    #plotting.plot_roi(map_idx, title=i)
    #plotting.show()
    # saving the atlas for specific region
    save_atlas = nib.Nifti1Image(map_idx.get_fdata(), affine = map_idx.affine)
    # apply mask on the image and converting 4D image into 2D matrix for specific region
    masked_data = apply_mask(merged, save_atlas)
        
    temp = masked_data.transpose()
    data_temp = pd.DataFrame(masked_data.transpose())
    data_temp['0'] =i
    data_temp = data_temp.set_index('0')
    # Adding the specific brain region data into the main dataframe
    data_info = pd.concat([data_info, data_temp], axis=0)
    # plotting voxel activity across time steps
    #plt.figure(figsize=(7, 5))
    #plt.plot(np.array(temp[:temp.shape[0], :temp.shape[1]]).transpose())
    #plt.xlabel("Time [TRs]", fontsize=16)
    #plt.ylabel("Intensity", fontsize=16)
    #plt.xlim(0,temp.shape[1])
    #plt.show()
    
# saving dataframe and list of coordinates
coords_list = list(chain.from_iterable(coords_list))
coords_list = [el.tolist() for el in coords_list]
coords_list = np.array(coords_list)
np.savez(save_path +"coordinates_list", coords_list)
data_info.to_csv(save_path +'%s_2D_info.csv'%sub_ids[sub_int]) 

