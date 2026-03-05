#!/usr/bin/env python
# coding: utf-8

# In[1]:


from scipy.linalg import orthogonal_procrustes
from plotly.subplots import make_subplots

import VAE_Lig2
import os
import hashlib

import ast
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import ipywidgets as widgets
import re
import os, shutil 
import glob
import sys
import torch
import csv
import itertools
import umap
import lightning 
import random
import statistics

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from templateflow import api as tflow
from numpy import unique
from numpy import where
from itertools import chain
from nilearn import datasets, image, plotting, surface, masking
from nilearn.masking import apply_mask
from torch.utils.data import Dataset, DataLoader, random_split
from torch import optim, nn, utils, Tensor
from sklearn.preprocessing import MinMaxScaler
from sklearn.manifold import TSNE, MDS
from sklearn.decomposition import PCA, FastICA
from sklearn.datasets import make_classification
from sklearn.mixture import GaussianMixture
from pytorch_model_summary import summary
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from scipy.spatial.distance import pdist, squareform
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler
import warnings
from nilearn.plotting import plot_img_on_surf, show
from itertools import cycle, islice
from bids.layout import BIDSLayout
from pathlib import Path
import seaborn as sns
from scipy.stats import norm

from sklearn.metrics import pairwise_distances
import seaborn as sns


# In[2]:


result_path  = '/raven/u/kasi/Lightning_VAE/3D_Static/results/1D_temporal_cnn_smooth_voxel/'

def read_original_decode_data(sub_id = '',L = int, result_path  = ''):
    
    transformedfile_path ='/raven/u/kasi/Lightning_VAE/3D_Static/data/Transformed_data_voxel/'
    data_info = pd.read_csv(transformedfile_path +'%s_2D_info.csv'%sub_id,index_col=0)
    data_info.index.name='Labels'
    sub = data_info.to_numpy()
    sub = torch.tensor(sub, dtype=torch.float32)
    scaler = MinMaxScaler()
    sub = scaler.fit_transform(sub)
    sub = torch.tensor(sub, dtype=torch.float32)

    decode= torch.load(result_path + 'outputs/%s/decoding_data/%s_decoding_data_%d.pt'%(sub_id,sub_id, L))
    decode_data = torch.tensor(decode.values)
    
    return(data_info, sub, decode_data, data_info.index)

def get_coordlist():
    
    atlas = tflow.get('MNI152NLin2009cAsym', resolution=2, atlas='Schaefer2018', desc='200Parcels17Networks')
    map_idx = image.math_img('img' , img = atlas)
    
    coord_list = np.load("/raven/u/kasi/Lightning_VAE/3D_Static/data/Transformed_data_voxel/coordinates_list.npz")
    coord_list = coord_list['arr_0']
    
    return (map_idx, coord_list)

def plot_data_epi(map_idx, coord_list, time_point, sub, dim, cmap, title):
    
    if time_point == 'latent':
        
        n = 0
        
        for coord in range(0, len(coord_list)):
            map_idx.get_fdata()[coord_list[coord][0], coord_list[coord][1], coord_list[coord][2]] = sub[coord][dim]
        
        vmin = -max(sub[:,dim])
        vmax = max(sub[:,dim])
    
    elif time_point == 'mse':
        
        n = 0
        for coord in range(0, len(coord_list)):
            map_idx.get_fdata()[coord_list[coord][0], coord_list[coord][1], coord_list[coord][2]] = sub[coord]

        vmin = min(sub)
        vmax = -min(sub)

    else:
        
        n = 0
        for coord in range(0, len(coord_list)):
            map_idx.get_fdata()[coord_list[coord][0], coord_list[coord][1], coord_list[coord][2]] = sub[:,time_point][coord]

        vmin = 0
        vmax = 1
    
    modified_atlas_img = nib.Nifti1Image(map_idx.get_fdata(), map_idx.affine)
    #dis = plotting.plot_epi(modified_atlas_img,cut_coords = (0, 0, 0), cmap =cmap, colorbar = True,vmin=vmin, vmax=vmax, black_bg=False)
    #dis =plotting.plot_roi(modified_atlas_img,cut_coords = (0, 0, 0), cmap = cmap,vmin=vmin, vmax=vmax, colorbar = True,black_bg=False)
    plot_img_on_surf(modified_atlas_img, surf_mesh= 'fsaverage5', views=["lateral", "medial"], hemispheres=["left", "right"],
                     colorbar=True, cmap=cmap, symmetric_cbar='auto', title=title,bg_on_data=True, vmin =vmin, vmax =vmax)
    show()
    #return (modified_atlas_img)

def visualize_latent_space(latent_vectors):
    import umap
    #latent_vectors = latent_vectors[~np.isnan(latent_vectors).any(axis=1)]    
    print(latent_vectors.shape)
    # Apply TSNE to reduce dimensionality to 2
    
    tsne = TSNE(n_components=2, random_state=52)
    tsne_result = tsne.fit_transform(latent_vectors)
    print('tsne_done')
    
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(latent_vectors)
    print('pca_done')
    
    ica = FastICA(random_state=1)
    ica_result = ica.fit(latent_vectors).transform(latent_vectors)
    
    if latent_vectors.shape[1]< 1:
        fit = umap.UMAP()
        umap_result = fit.fit_transform(latent_vectors)
        print('umap_done')
    else:
        umap_result =''
    
    #embedding = MDS(n_components=2)
    #mds_result = embedding.fit_transform(latent_vectors)
    #print('mds_done')
    
    return tsne_result, pca_result, umap_result, ica_result


# In[3]:


def correlation_plot(aligned_a, vectors_b_centered,L):
    
    correlation_matrix = np.corrcoef(aligned_a.T, vectors_b_centered.T)[:L, L:]
    
    fig = px.imshow(correlation_matrix,labels=dict(x="Vectors B", y="Vectors A"),
                    x=[f"B{i+1}" for i in range(correlation_matrix.shape[1])],
                    y=[f"A{i+1}" for i in range(correlation_matrix.shape[0])],
                    zmin=-1, zmax=1,
                    color_continuous_scale='RdBu_r', title="Correlation Matrix")
    return(fig)

def compute_matrix_correlations(matrices):
    num_matrices = len(matrices)
    
    # Ensure all matrices have the same shape
    shape = matrices[0].shape
    for matrix in matrices:
        if matrix.shape != shape:
            raise ValueError("All matrices must have the same dimensions")

    # Flatten matrices
    flattened_matrices = [matrix.flatten() for matrix in matrices]

    # Compute pairwise correlations
    correlation_matrix = np.corrcoef(flattened_matrices)
    
    return correlation_matrix

def sort_matrix_var(matrix):
    
    variances = np.var(matrix, axis=0)
    sorted_indices = np.argsort(variances)[::-1]
    sorted_matrix = matrix[:, sorted_indices]
    
    return(sorted_matrix )
    

def align_vectors(sub_id_ref, sub_list):
    print(sub_id_ref)
    aligned_vectors = []
    original_vectors = []
    
    for sub_id in sub_list:
        
        sub_id1 = sub_id
        sub_id2 = sub_id_ref

        vectors_a = torch.load(result_path + 'outputs/%s/latent_vectors/%s_lv_%d.pt'%(sub_id1,sub_id1, lat_sp.value)).cpu().numpy()
        vectors_b = torch.load(result_path + 'outputs/%s/latent_vectors/%s_lv_%d.pt'%(sub_id2,sub_id2, lat_sp.value)).cpu().numpy()
        
        # Sample matrix (replace with your actual data)
        vectors_a = sort_matrix_var(vectors_a)  # 10 rows and 5 columns
        vectors_b = sort_matrix_var(vectors_b)
        original_vectors.append(vectors_a)
        
        # Center the vectors (mean subtraction)
        vectors_a_centered = vectors_a - np.mean(vectors_a, axis=0)
        vectors_b_centered = vectors_b - np.mean(vectors_b, axis=0)
        
        # Perform Orthogonal Procrustes
        R, sca  = orthogonal_procrustes(vectors_a_centered, vectors_b_centered)
        aligned_a = vectors_a_centered @ R
        print(sca)
        
        aligned_vectors.append(aligned_a)
        
    return(original_vectors, aligned_vectors, vectors_b)  


def extract_multi_input_data(sub_list):
    
    result_path  = '/raven/u/kasi/Lightning_VAE/3D_Static/results/1D_temporal_cnn_smooth_voxel/'
    corr_ori_list = []
    corr_decode_list = []
    
    for subid in sub_list:
        print(subid)
        data_info, sub, decode_data, data_index = read_original_decode_data(subid,lat_sp.value, result_path)
        corr_ori_list.append(np.array(sub))
        corr_decode_list.append(np.array(decode_data))
    
    return(corr_ori_list, corr_decode_list)


# In[4]:


fmri_data_dir = '/u/kasi/Lightning_VAE/3D_Static/data/My_fMRI_study/data/ds001338'

# --- Set up the BIDS layout and include the derivatives in it
layout = BIDSLayout(fmri_data_dir, derivatives = True, validate = False)

# Extract subject ids
subid_list = layout.get_subjects()


# In[5]:


subid = widgets.Dropdown(options=subid_list,description='Subject ID:', disabled=False)

display(subid)

lat_sp =widgets.IntSlider(value=9, min=2, max=16, step=1, description='Latent Dim:', disabled=False, 
                  orientation='horizontal', readout=True, readout_format='d')

display(lat_sp)

time_point =widgets.IntSlider(value=900, min=0, max=1309, step=1, description='Timepoint:', disabled=False, 
                  continuous_update=True, orientation='horizontal', readout=True, readout_format='d')
display(time_point)


# In[6]:


data_info, sub, decode_data, data_index = read_original_decode_data(subid.value,lat_sp.value, result_path)


# In[7]:


labels_data = tflow.get('MNI152NLin6Asym',atlas='HOCPA',suffix='dseg',extension='.tsv')
labels_data = pd.read_csv(labels_data, sep='\t')
labels_dic = labels_data.set_index('index')['name'].to_dict()
labels_dic
atlas = tflow.get('MNI152NLin2009cAsym', resolution=2,  atlas='HOCPA', desc = 'th0', suffix='dseg')
atlas = nib.load(atlas).get_fdata()

coord_list = np.load("/raven/u/kasi/Lightning_VAE/3D_Static/data/Transformed_data_voxel/coordinates_list.npz")
coord_list = coord_list['arr_0']

save_atlas1 = []
for i in range(0, len(coord_list)):
    save_atlas1.append(atlas[coord_list[i][0], coord_list[i][1], coord_list[i][2]]-1)

labels1 = [labels_dic.get(num, "Unknown") for num in save_atlas1]
np.unique(labels1)


# In[8]:


labels_data = tflow.get('MNI152NLin6Asym',atlas='HOSPA',suffix='dseg',extension='.tsv')
labels_data = pd.read_csv(labels_data, sep='\t')
labels_dic = labels_data.set_index('index')['name'].to_dict()
labels_dic
atlas = tflow.get('MNI152NLin2009cAsym', resolution=2,  atlas='HOSPA', desc = 'th0', suffix='dseg')
atlas = nib.load(atlas).get_fdata()

coord_list = np.load("/raven/u/kasi/Lightning_VAE/3D_Static/data/Transformed_data_voxel/coordinates_list.npz")
coord_list = coord_list['arr_0']

save_atlas2 = []
for i in range(0, len(coord_list)):
    save_atlas2.append(atlas[coord_list[i][0], coord_list[i][1], coord_list[i][2]])

labels2 = [labels_dic.get(num, "Unknown") for num in save_atlas2]
np.unique(labels2)


# In[9]:


labels_data = tflow.get('MNI152NLin2009cAsym', atlas='Schaefer2018', desc='200Parcels17Networks', extension='.tsv')
labels_data = pd.read_csv(labels_data, sep='\t')
labels_dic = labels_data.set_index('index')['name'].to_dict()

df = pd.DataFrame({'numbers': data_index+1})
df['Region_label'] = df['numbers'].map(labels_dic)
labels_dic = labels_data.set_index('name')['color'].to_dict()
df['color'] = df['Region_label'].map(labels_dic)
def split_and_map(value):
    parts = value.split('_')
    
    # Create a dictionary with None as default for missing parts
    result = {
        #'Network': parts[0] if len(parts) > 0 else None,
        'Hemisphere': parts[1] if len(parts) > 1 else None,
        'Yeo17': parts[2] if len(parts) > 2 else None,
        #'SubRegion': parts[3] if len(parts) > 4 else None,
        #'ID': parts[-1] if len(parts) > 3 else None
    }
    return result

# Apply the split_and_map function to each row and convert it into a DataFrame
split_df = df['Region_label'].apply(split_and_map).apply(pd.Series)

# Combine the original DataFrame with the split columns
labels_df = pd.concat([df, split_df], axis=1)
labels_df['Cortex_labels'] = labels1
labels_df['SubCortex_labels'] = labels2

labels = widgets.Dropdown(
    
    options= labels_df.columns,
    value='Region_label',continuous_update=True,
    description='Labels:',
    disabled=False,
)
display(labels)


# In[10]:


lat_sp =widgets.IntSlider(value=9, min=2, max=16, step=1, description='Latent Dim:', disabled=False, 
                  continuous_update=True, orientation='horizontal' )
display(lat_sp)


# In[11]:


subs_lv_var = []
for subid in subid_list:

    latent_space_tensor = torch.load(result_path + 'outputs/%s/latent_vectors/%s_lv_%d.pt'%
                                     (subid, subid,lat_sp.value))
    latent_space_tensor = latent_space_tensor.cpu().numpy()        
    
    variances = np.var(latent_space_tensor, axis=0)
    sorted_indices = np.argsort(variances)[::-1]
    latent_space_tensor = latent_space_tensor[:,sorted_indices]
    variances = np.var(latent_space_tensor, axis=0)
    
    subs_lv_var.append(variances)

subs_lv_var = np.matrix(subs_lv_var)
max_index = np.unravel_index(np.argmax(subs_lv_var), subs_lv_var.shape)

sub_id_ref = subid_list[max_index[0]] 
sub_id_ref


# labels = widgets.Dropdown(
#     
#     options= labels_df.columns,
#     value='Region_label',continuous_update=True,
#     description='Labels:',
#     disabled=False,
# )
# display(labels)
# 
# paranoia_threshold = widgets.IntSlider(value=18.5, min=16, max=40, step=0.5, description='≤Paranoia_threshold:', 
#                                        disabled=False, continuous_update=True, orientation='horizontal' )
# display(paranoia_threshold)

# sub_details = pd.read_csv('/u/kasi/Lightning_VAE/3D_Static/data/My_fMRI_study/data/ds001338/participants.tsv', 
#                           sep ='\t')
# 
# 
# selected_list = sub_details[sub_details['gptsa_score'] <= paranoia_threshold.value]  # Values above or equal to threshold
# selected_list = [subid_list[i] for i in selected_list.index]
# sub_id_ref = selected_list[max_index[0]] 
# sub_id_ref

# # ALIGN ALL THE VECTORS OF ALL THE SUBJECTS BY TAKING HIGHEST VARIANCE SUBJECT AS REFERENCE

# In[12]:


original_vectors, aligned_vectors, ref_vector = align_vectors(sub_id_ref, subid_list)
print(np.shape(original_vectors), np.shape(aligned_vectors), ref_vector.shape)


# In[13]:


for dim in range (0, 9):
    map_idx, coord_list = get_coordlist()
    plot_data_epi(map_idx, coord_list, 'latent', ref_vector, dim, 'RdBu', 'LD %d'%(dim+1))


# In[14]:


for dim in range (0, 9):
    map_idx, coord_list = get_coordlist()
    plot_data_epi(map_idx, coord_list, 'latent', original_vectors[0], dim, 'RdBu', 'LD %d'%(dim+1))


# In[15]:


for dim in range (0, 9):
    map_idx, coord_list = get_coordlist()
    plot_data_epi(map_idx, coord_list, 'latent', aligned_vectors[0], dim, 'RdBu', 'LD %d'%(dim+1))
    


# # Plot COORELATION HEATMAPS BETWEEEN SUBJECTS

# In[16]:


fig = make_subplots(rows=5, cols=5)

row_all = 1
col_all = 0

    
fig1 = make_subplots(rows=5, cols=5, )
fig2 = make_subplots(rows=5, cols=5, )
row = 1
col = 0
col_all = col_all +1

vectors_b = ref_vector
    
for align_vector in range(0,len(aligned_vectors)):
    
    vectors_a = original_vectors[align_vector]
    col = col+1
    
    imshow_fig = correlation_plot(vectors_a, vectors_b,lat_sp.value)
    
    # Extract the image data trace
    trace = imshow_fig.data[0]
        
    if align_vector == 0:
        fig1.update_yaxes(title_text = str(max_index[0]+1), row=row, col=col)
    fig1.update_xaxes(title_text= align_vector+1, row=row, col=col)

    # Add the trace to the appropriate subplot
    fig1.add_trace(trace, row=row, col=col)
    
    aligned_a = aligned_vectors[align_vector]
        
    imshow_fig = correlation_plot(aligned_a, vectors_b,lat_sp.value)
        
    trace = imshow_fig.data[0]
    
    if align_vector == 0:
        fig2.update_yaxes(title_text = str(max_index[0]+1), row=row, col=col)
    fig2.update_xaxes(title_text= align_vector+1, row=row, col=col)
        
    fig2.add_trace(trace, row=row, col=col)
        
    if col == 5:
        col = 0
    if (align_vector+1)%5 ==0:
        row = row+1
    # Update layout (optional)
fig1.update_layout(height=900, width=900, title_text="Original Latent vectors",
                       coloraxis=dict(colorscale='RdBu_r',cmin=-1, cmax=1,
                                      colorbar=dict(title="Correlation",titleside="right",titlefont=dict(size=14))))
    
 # Show the plot
fig1.show()

# Update layout (optional)
fig2.update_layout(height=900, width=900, title_text="Transformed Latent vectors", font=dict(size=14, color = 'black'),
                   coloraxis=dict(colorscale='RdBu_r',cmin=-1, cmax=1,
                                  colorbar=dict(title="Correlation",titleside="right",titlefont=dict(size=20))))

# Show the plot
fig2.show()


# #For raw data

# In[17]:


corr_ori_list, corr_decode_list = extract_multi_input_data(subid_list)


# In[27]:


mean_decode_high = np.mean(corr_ori_list, axis=0)
df = pd.DataFrame(mean_decode_high, index = labels_df[labels.value].astype(str))
averaged_high_decode = df.groupby(df.index).mean()
cleaned_strings = [s.split("_", 1)[1] if "_" in s else s for s in averaged_high_decode.index]
averaged_high_decode.index = cleaned_strings

corr1 = np.corrcoef(averaged_high_decode.values)
corr1 = pd.DataFrame(corr1,columns = averaged_high_decode.index, index = averaged_high_decode.index)

plt.figure(figsize=(100, 50))
sns.set(font_scale=8)

sns.heatmap(corr1,  cmap='RdBu', cbar=True, cbar_kws={'label': 'PairwiInput Data', 
                                                      'shrink': 0.8})
plt.xticks(fontsize=45)
plt.yticks(fontsize=45)
plt.show()


# In[28]:


mean_decode_high = np.mean(corr_decode_list, axis=0)
df = pd.DataFrame(mean_decode_high, index = labels_df[labels.value].astype(str))
averaged_high_decode2 = df.groupby(df.index).mean()
cleaned_strings = [s.split("_", 1)[1] if "_" in s else s for s in averaged_high_decode2.index]
averaged_high_decode2.index = cleaned_strings

corr2 = np.corrcoef(averaged_high_decode2.values)
corr2 = pd.DataFrame(corr2,columns = averaged_high_decode2.index, index = averaged_high_decode2.index)

plt.figure(figsize=(100, 50))
sns.set(font_scale=8)

sns.heatmap(corr2,  cmap='RdBu', cbar=True, cbar_kws={'label': 'Reconstructed Data', 
                                                      'shrink': 0.8})
plt.xticks(fontsize=45)
plt.yticks(fontsize=45)
plt.show()


# In[20]:


def top_10_percent_mean_correlation(correlation_matrix_before, correlation_matrix_after):
    def extract_top_10_percent_mean(corr_matrix):
        # Extract upper triangle of the correlation matrix, excluding diagonal
        upper_triangle_values = corr_matrix[np.triu_indices_from(corr_matrix, k=1)]
        
        # Get the 90th percentile threshold
        threshold = np.percentile(upper_triangle_values, 10)
        
        # Extract values above the threshold
        top_10_percent_values = upper_triangle_values[upper_triangle_values >= threshold]
        print(len(top_10_percent_values))
        
        # Compute mean of top 10% values
        return (top_10_percent_values, np.mean(top_10_percent_values))
    
    values_before, mean_before = extract_top_10_percent_mean(correlation_matrix_before)
    values_after, mean_after = extract_top_10_percent_mean(correlation_matrix_after)
    
    return mean_before, mean_after, (mean_after - mean_before) / mean_before * 100, values_before,values_after


# In[21]:


mean_before, mean_after, percent_change, values_before, values_after = top_10_percent_mean_correlation(corr1.values, corr2.values)
print(f"Mean of top 10% correlations before: {mean_before:.4f}")
print(f"Mean of top 10% correlations after: {mean_after:.4f}")
print(f"Percentage change: {percent_change:.2f}%")


# In[22]:


from scipy import stats

t_stat, p_value = stats.ttest_ind(values_before, values_after)

print("t-statistic:", t_stat)
print("p-value:", p_value)


# In[29]:


plt.figure(figsize=(100, 50))  # Adjust the width and height as needed

mask_upper = np.triu(np.ones_like(corr1, dtype=bool))  # Upper triangle mask
mask_lower = np.tril(np.ones_like(corr2, dtype=bool))  # Lower triangle mask

sns.set(font_scale=8)
# Plot the lower triangle of the first correlation matrix
sns.heatmap(corr1, mask=mask_upper,  cmap='RdBu', cbar=True, vmin=corr1.min().min(), vmax=1, cbar_kws={'label': 'Pairwise Correlation - Input', 
                                                                                         'shrink': 0.8, 'location':"left"})

# Overlay the upper triangle of the second correlation matrix
sns.heatmap(corr2, mask=mask_lower, cmap='RdBu', cbar=True, cbar_kws={'label': 'Pairwise Correlation - Reconstruction', 'shrink': 0.8, 
                                                                      'location' :'right'}, vmin=corr2.min().min(), vmax=1)


plt.xticks(fontsize=45)
plt.yticks(fontsize=45)
#ax.set(xlabel="", ylabel="")

#plt.title("Comparing Functional Connectivity between Latent Dimensionality and Input data", fontsize = 18)
plt.show()


# In[32]:


def frobenius_norm(matrix1, matrix2):
    return np.linalg.norm(matrix1 - matrix2, 'fro')

distance = frobenius_norm(corr1.values, corr11.values)
print("Frobenius Norm Difference:", distance)


# In[33]:


from scipy.spatial import procrustes

def procrustes_similarity(matrix1, matrix2):
    _, _, disparity = procrustes(matrix1, matrix2)
    return disparity

procrustes_score = procrustes_similarity(corr1.values, corr11.values)
print("Procrustes Disparity Score:", procrustes_score)


# In[40]:


mean_decode_high = np.mean(list(aligned_vectors), axis=0)
df = pd.DataFrame(mean_decode_high, index = labels_df[labels.value].astype(str))
averaged_high_decode = df.groupby(df.index).mean()
cleaned_strings = [s.split("_", 1)[1] if "_" in s else s for s in averaged_high_decode.index]
averaged_high_decode.index = cleaned_strings

corr11 = np.corrcoef(averaged_high_decode.values)
corr11 = pd.DataFrame(corr11,columns = averaged_high_decode.index, index = averaged_high_decode.index)

plt.figure(figsize=(100, 50))
sns.set(font_scale=8)

sns.heatmap(corr11,  cmap='RdBu', cbar=True, cbar_kws={'label': 'Latent Dimesionality', 
                                                      'shrink': 0.8})
plt.xticks(fontsize=45)
plt.yticks(fontsize=45)
plt.show()


# In[41]:


from sklearn.metrics.pairwise import euclidean_distances
mean_decode_high = np.mean(list(aligned_vectors), axis=0)
df = pd.DataFrame(mean_decode_high, index = labels_df[labels.value].astype(str))
averaged_high_decode = df.groupby(df.index).mean()
cleaned_strings = [s.split("_", 1)[1] if "_" in s else s for s in averaged_high_decode.index]
averaged_high_decode.index = cleaned_strings

corr22 = euclidean_distances(averaged_high_decode.values, averaged_high_decode.values)
corr22 = pd.DataFrame(corr22,columns = averaged_high_decode.index, index = averaged_high_decode.index)

plt.figure(figsize=(100, 50))
sns.set(font_scale=8)

sns.heatmap(corr22,  cmap='RdBu', cbar=True, cbar_kws={'label': 'Latent Dimesionality', 
                                                      'shrink': 0.8})
plt.xticks(fontsize=45)
plt.yticks(fontsize=45)
plt.show()


# In[44]:


plt.figure(figsize=(100, 50))  # Adjust the width and height as needed

def normalize_min_max(matrix):
    min_val = np.min(matrix)
    max_val = np.max(matrix)
    return (matrix - min_val) / (max_val - min_val)

corr22 = normalize_min_max(corr22)




mask_upper = np.triu(np.ones_like(corr11, dtype=bool))  # Upper triangle mask
mask_lower = np.tril(np.ones_like(corr22, dtype=bool))  # Lower triangle mask

sns.set(font_scale=8)
# Plot the lower triangle of the first correlation matrix
sns.heatmap(corr11, mask=mask_upper,  cmap='RdBu', cbar=True, vmin=corr11.min().min(), vmax=1, cbar_kws={'label': 'Pairwise Correlation - Latent Coords', 
                                                                                         'shrink': 0.8, 'location':"left"})

# Overlay the upper triangle of the second correlation matrix
sns.heatmap(corr22, mask=mask_lower, cmap='RdBu_r', cbar=True, cbar_kws={'label': 'Pairwise Euclidean Distance - Latent Coords', 'shrink': 0.8, 
                                                                      'location' :'right'}, vmin=corr22.min().min(), vmax=corr22.max().max())


plt.xticks(fontsize=45)
plt.yticks(fontsize=45)
#ax.set(xlabel="", ylabel="")

#plt.title("Comparing Functional Connectivity between Latent Dimensionality and Input data", fontsize = 18)
plt.show()


# In[45]:


import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import fdrcorrection
regions =cleaned_strings
N = 200
R1 = corr1.to_numpy() # original input
R2 = corr11.to_numpy() # latent dimensions
R1 = np.clip(R1, -0.999999, 0.999999)
R2 = np.clip(R2, -0.999999, 0.999999)

# sample sizes
n1, n2 = 1310, 1310

# Fisher z-transform
z1 = np.arctanh(R1)
z2 = np.arctanh(R2)

# z-difference
z_diff = (z1 - z2) / np.sqrt(1/(n1 - 3) + 1/(n2 - 3))
p_values = 2 * (1 - stats.norm.cdf(np.abs(z_diff)))

# FDR correction
_, p_fdr = fdrcorrection(p_values.flatten())
p_fdr = p_fdr.reshape(N, N)

# Difference matrix
delta_R = R1 - R2

# Plot: correlation difference
plt.figure(figsize=(80, 50))

plt.subplot(1, 2, 1)
plt.title("Δ Correlation (R1 - R2)")
plt.imshow(delta_R, cmap="Blues", vmin=-1, vmax=1)
plt.colorbar(label="Correlation Difference")
plt.xlabel("Region")
plt.ylabel("Region")

plt.subplot(1, 2, 2)
plt.title("Significant Changes (FDR < 0.05)")
sig_mask = (p_fdr < 0.05)
plt.imshow(sig_mask, cmap="Blues_r")
plt.xlabel("Region")
plt.ylabel("Region")

plt.tight_layout()
plt.show()


# In[ ]:


regions =cleaned_strings
len(regions)


# In[46]:


# --- Extract list of significantly changed connections ---
significant_pairs = []
for i in range(N):
    for j in range(i, N):
        if sig_mask[i, j]:
            significant_pairs.append({
                "Region 1": regions[i],
                "Region 2": regions[j],
                "R1": R1[i, j],
                "R2": R2[i, j],
                "ΔR": R1[i, j] - R2[i, j],
                "p_fdr": p_fdr[i, j]
            })

# Convert to a readable table
import pandas as pd
sig_df = pd.DataFrame(significant_pairs).sort_values("p_fdr", ascending=True)

print("Significantly changed connections (FDR < 0.05):")
display(sig_df)


# In[47]:


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import procrustes
from scipy.spatial.distance import euclidean
from scipy.stats import pearsonr

def compute_correlation_matrix(data):
    """Computes the correlation matrix."""
    return np.corrcoef(data)

# Extract upper triangle (without diagonal) for correlation comparison
def upper_triangle(matrix):
    triu_indices = np.triu_indices_from(matrix, k=1)
    return matrix[triu_indices]

correlation_input = upper_triangle(corr1.values)
correlation_latent = upper_triangle(corr11.values)


# --- PLOTTING ---
fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=correlation_input,
    y=correlation_latent,
    mode='markers',
    marker=dict(size=8, color='green', opacity=0.05),
    name="Correlation"
))

fig1.update_layout(yaxis_title= 'Correlation - Latent',width = 900, height = 500, font=dict(size=20, color = 'black'),
                  xaxis_title='Correlation - Input',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
fig1.update_xaxes(showline=True,linewidth=5,linecolor='black',mirror=True)
fig1.update_yaxes(showline=True,linewidth=5,linecolor='black',mirror=True)
fig1.update_layout(
    xaxis=dict(range=[-1, 1]),
    yaxis=dict(range=[-1, 1]),
)

fig1.show()


# In[49]:


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import procrustes
from scipy.spatial.distance import euclidean
from scipy.stats import pearsonr

def compute_correlation_matrix(data):
    """Computes the correlation matrix."""
    return np.corrcoef(data)

# Extract upper triangle (without diagonal) for correlation comparison
def upper_triangle(matrix):
    triu_indices = np.triu_indices_from(matrix, k=1)
    return matrix[triu_indices]

correlation_input = upper_triangle(corr1.values)
correlation_latent = upper_triangle(corr22.values)


# --- PLOTTING ---
fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=correlation_input,
    y=correlation_latent,
    mode='markers',
    marker=dict(size=8, color='green', opacity=0.05),
    name="Correlation"
))

fig1.update_layout(yaxis_title= 'Euclidean - Latent',width = 900, height = 500, font=dict(size=20, color = 'black'),
                  xaxis_title='Correlation - Input',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
fig1.update_xaxes(showline=True,linewidth=5,linecolor='black',mirror=True)
fig1.update_yaxes(showline=True,linewidth=5,linecolor='black',mirror=True)
fig1.update_layout(
    xaxis=dict(range=[-1, 1]),
)


fig1.show()


# # Daniel vector for all subjects

# In[50]:


import os
import numpy as np
import nibabel as nib
import requests
from nilearn.image import resample_to_img
from nilearn import datasets

gradient_map_img = nib.load('/u/kasi/CMD/volume.cort.0.nii')
mni_template_img = datasets.load_mni152_gm_template(resolution=2.18)
vol_img =resample_to_img(gradient_map_img, mni_template_img, interpolation='linear')

schaefer = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=17)
schaefer_img = image.load_img(schaefer.maps)
schaefer_resampled = image.resample_to_img(vol_img , schaefer_img,  interpolation='nearest')


# In[51]:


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

merged = image.resample_img(vol_img, target_affine=atlas_map.affine, target_shape=atlas_map.shape, 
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
    


# In[55]:


fig =()
plt =()


# In[59]:


get_ipython().run_line_magic('matplotlib', 'inline')
plt.rcdefaults()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr

daniel_vector = data_info.iloc[:,0].tolist()          # shape (N,)

# Store correlation results
results = []

for align_vector in range(0,len(aligned_vectors)):
    
    latent_space = aligned_vectors[align_vector]
    
    for dim in range(latent_space.shape[1]):
        r, p = pearsonr(latent_space[:, dim], daniel_vector)
        results.append({
                "Subject": align_vector +1,
                "Latent_Dimensions": dim + 1,
                "Pearson_r": r,
                "p_value": p
            })

results_df = pd.DataFrame(results)

# Average correlation per latent dimension across subjects
mean_corr = results_df.groupby("Latent_Dimensions")["Pearson_r"].mean().reset_index()

# --- Visualization ---
plt.figure(figsize=(10, 5))
heatmap_data = results_df.pivot(index="Subject", columns="Latent_Dimensions", values="Pearson_r")
sns.heatmap(heatmap_data, annot=True, cmap="coolwarm", center=0)
plt.title("Pearson Correlation with Principal Gradient")
plt.show()


# In[60]:


# 2️⃣ Mean correlation bar plot
plt.figure(figsize=(8, 4))
sns.barplot(data=mean_corr, x="Latent_Dimensions", y="Pearson_r", palette="viridis")
plt.title("Average Correlation per Latent Dimension")
plt.xlabel("Latent Dimension")
plt.ylabel("Mean Pearson r")
plt.show()


# In[61]:


from plotly.subplots import make_subplots

fig = make_subplots(rows=5, cols=5)

row_all = 1
col_all = 0

    
fig1 = make_subplots(rows=5, cols=5, )
fig2 = make_subplots(rows=5, cols=5, )
row = 1
col = 0
col_all = col_all +1

vectors_b = ref_vector

dia_list =[]
    
for align_vector in range(0,len(aligned_vectors)):
    
    vectors_a = original_vectors[align_vector]
    col = col+1
    
    imshow_fig = correlation_plot(vectors_a, vectors_b,lat_sp.value)
    
    # Extract the image data trace
    trace = imshow_fig.data[0]
        
    if align_vector == 0:
        fig1.update_yaxes(title_text = str(max_index[0]+1), row=row, col=col)
    fig1.update_xaxes(title_text= align_vector+1, row=row, col=col)

    # Add the trace to the appropriate subplot
    fig1.add_trace(trace, row=row, col=col)
    
    aligned_a = aligned_vectors[align_vector]
        
    imshow_fig = correlation_plot(aligned_a, vectors_b,lat_sp.value)
        
    trace = imshow_fig.data[0]

    diagonal_list = np.diag(np.array(trace.z)).tolist()
    dia_list.append(diagonal_list)
    if align_vector == 0:
        fig2.update_yaxes(title_text = str(max_index[0]+1), row=row, col=col)
    fig2.update_xaxes(title_text= align_vector+1, row=row, col=col)
        
    fig2.add_trace(trace, row=row, col=col)
        
    if col == 5:
        col = 0
    if (align_vector+1)%5 ==0:
        row = row+1
    # Update layout (optional)
fig1.update_layout(height=900, width=900, title_text="Original Latent vectors",
                       coloraxis=dict(colorscale='RdBu_r',cmin=-1, cmax=1,
                                      colorbar=dict(title="Correlation",titleside="right",titlefont=dict(size=14))))
    
 # Show the plot
fig1.show()

# Update layout (optional)
fig2.update_layout(height=900, width=900, title_text="Transformed Latent vectors", font=dict(size=14, color = 'black'),
                   coloraxis=dict(colorscale='RdBu_r',cmin=-1, cmax=1,
                                  colorbar=dict(title="Correlation",titleside="right",titlefont=dict(size=20))))

# Show the plot
fig2.show()


# In[62]:


x = np.arange(1, 10)
plt.figure(figsize=(10,6))
for row in dia_list:
    plt.plot(x, row, marker='o', alpha=0.7)

plt.xlabel("Latent Dimensions")
plt.ylabel("Correlation between Aligned Vectors")
plt.grid(True, linestyle="--", alpha=0.5)
plt.show()


# In[ ]:




