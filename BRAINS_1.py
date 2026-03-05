#!/usr/bin/env python
# coding: utf-8

# # IMPORT MODULES

# In[ ]:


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
import phate
import scprep
from sklearn.metrics import mean_squared_error 


# In[ ]:


transformedfile_path ='/raven/u/kasi/Lightning_VAE/3D_Static/data/Transformed_data_voxel/'
data_info = pd.read_csv(transformedfile_path +'tb3757_2D_info.csv',index_col=0)
data_info.index.name='Labels'


# # HEATMAP SHOWS TEST LOSS 

# In[ ]:


result_path  = '/raven/u/kasi/Lightning_VAE/3D_Static/results/1D_temporal_cnn_smooth_voxel/'

df = pd.read_csv(result_path + 'outputs/test_epoch_error.csv', index_col= 0 )


# In[ ]:


result_path  = '/raven/u/kasi/Lightning_VAE/3D_Static/results/1D_temporal_cnn_smooth_voxel/'

df = pd.read_csv(result_path + 'outputs/test_epoch_error.csv', index_col= 0 )
#df = df.drop(['125'], axis=1)
cols = df.columns
extract_first_element = lambda x: ast.literal_eval(x)[0][0]
heatmap_data = df.applymap(extract_first_element)
heatmap_data = heatmap_data.div(heatmap_data.sum(axis=1), axis=0)
extract_second_element = lambda x: ast.literal_eval(x)[0][1]
heatmap_labels = df.applymap(extract_second_element)
fig = ()
fig = go.Figure(data=go.Heatmap(z=heatmap_data, y=list(range(1, len(df.index)+1,1)), x=df.columns,colorscale='OrRd',
                                #text=heatmap_labels, texttemplate="%{text}", textfont={"size":12},
                               colorbar=dict(title="Test Loss", titleside="top", tickmode="array",
                                             tickvals=[np.max(heatmap_data.values), np.median(heatmap_data.values), 
                                                       np.min(heatmap_data.values)],
                                             ticktext=["Max", "Median", "Min"],ticks="outside")))
fig.update_layout(title=f'Test Dataset Loss at different Latent Dimensionality', 
                  yaxis_title= 'Subjects',width = 800, height = 500, font=dict(size=20, color = 'black'),
                  xaxis_title='Latent Dimensionality',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
    yaxis_tickvals = list(range(1, len(df.index)+1,3)))
fig.update_xaxes(showline=True,linewidth=5,linecolor='black',mirror=True)
fig.update_yaxes(showline=True,linewidth=5,linecolor='black',mirror=True)


fig.show()
#deep
#fig.write_image("/raven/u/k

fig = ()
column_averages = heatmap_data.mean()

# Convert to DataFrame for Plotly
mean_df = pd.DataFrame({'Column': column_averages.index, 'Mean': column_averages.values})

# Plot line graph using Plotly
fig = px.line(mean_df, x='Column', y='Mean', markers=True, title="Mean of Each Column")
fig.update_layout(title=f'Loss of Test Dataset in Different Latent Space', yaxis_title= 'Mean Values', width = 800, height = 300,
                      xaxis_title='LATENT DIMENSIONALITY',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font=dict(size=20, color = 'black'))
fig.update_traces(line=dict(width=4), marker=dict(size =10))
fig.update_xaxes(showline=True,linewidth=5,linecolor='black',mirror=True)
fig.update_yaxes(showline=True,linewidth=5,linecolor='black',mirror=True)

# Show plot
fig.show()


# # READ SUBJECT IDS 

# In[ ]:


fmri_data_dir = '/u/kasi/Lightning_VAE/3D_Static/data/My_fMRI_study/data/ds001338'

# --- Set up the BIDS layout and include the derivatives in it
layout = BIDSLayout(fmri_data_dir, derivatives = True, validate = False)

# Extract subject ids
subid_list = layout.get_subjects()


# # DEFINING FUNCTIONS

# In[ ]:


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
    
    tsne = TSNE(n_components=2, random_state=42)
    tsne_result = tsne.fit_transform(latent_vectors)
    print('tsne_done')
    
    pca = PCA(n_components=2, random_state =42)
    pca_result = pca.fit_transform(latent_vectors)
    print('pca_done')
    
    ica = FastICA(random_state=42)
    ica_result = ica.fit(latent_vectors).transform(latent_vectors)
    
    if latent_vectors.shape[1]< 10:
        fit = umap.UMAP()
        umap_result = fit.fit_transform(latent_vectors)
        print('umap_done')
    else:
        umap_result =''
    
    #embedding = MDS(n_components=2)
    #mds_result = embedding.fit_transform(latent_vectors)
    #print('mds_done')
    
    return tsne_result, pca_result, umap_result, ica_result


def Extract_model(subid, L):
    
    file = glob.glob(f"{result_path +'outputs/%s/test_train_time/'%(subid)}/*{'%s_%d_'%(subid, L)}*")
    trial = re.findall('\d+', file[0])[-1]
    
    best_model_path = result_path +'checkpoints/'+ "model_%s_%d_%d"%(subid,L,int(trial))+'.ckpt'
    print(best_model_path)
    best_model = VAE_Lig2.VAE(encoder_net=encoder, decoder_net=decoder)
    checkpoint = torch.load(best_model_path)
    best_model.load_state_dict(checkpoint['state_dict'])
    return (best_model)

def Extract_data(subid):

    encoder_data = pd.read_csv(transformedfile_path +'%s_2D_info.csv'%subid,index_col=0)
    encoder_data.index.name='Index1'
    encoder_data = encoder_data.to_numpy()
    encoder_data = torch.tensor(encoder_data, dtype=torch.float32)
    scaler = MinMaxScaler()
    encoder_data = scaler.fit_transform(encoder_data)
    encoder_data = torch.tensor(encoder_data, dtype=torch.float32)
    
    return (encoder_data)

def Extract_latent_space(encoder_data, sub_model, L):

    sub_model.eval()
    sub_encoder = sub_model.encoder
    
    latent_space = []
    with torch.no_grad():
        for x in encoder_data:
            x = torch.reshape(x,(1,1, 1310))
            z = sub_encoder(x)
            latent_space.append(z[0][0:L].detach().numpy())
    return(latent_space)

def Extract_decode_data(latent_space, sub_model, L):

    sub_model.eval()
    sub_decoder = sub_model.decoder
    
    decoded_data = []
    with torch.no_grad():
        for z in latent_space:
            z = torch.from_numpy(z)
            z = torch.reshape(z,(1,L)).to(torch.get_default_dtype())
            x = sub_decoder(z)
            decoded_data.append(x[0][0].detach().numpy())
    
    return(decoded_data)
    


# # SAMPLE OF DECODED DATA FOR PARTICULAR TIMEPOINT
# # SELECT SUBJECT, LATENT DIMENSIONALITY AND TIMEPOINT

# In[ ]:


subid = widgets.Dropdown(options=subid_list,description='Subject ID:', disabled=False)

display(subid)

lat_sp =widgets.IntSlider(value=9, min=2, max=16, step=1, description='Latent Dim:', disabled=False, 
                  orientation='horizontal', readout=True, readout_format='d')

display(lat_sp)

time_point =widgets.IntSlider(value=900, min=0, max=1309, step=1, description='Timepoint:', disabled=False, 
                  continuous_update=True, orientation='horizontal', readout=True, readout_format='d')
display(time_point)


# In[ ]:


# Hyperparams
D = 1310   # input dimension
L = lat_sp.value
encoder = nn.Sequential(nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1),
                        nn.ReLU(),nn.MaxPool1d(2, stride=2),
                        nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
                        nn.ReLU(),nn.MaxPool1d(2, stride=2),
                        nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
                        nn.ReLU(),nn.MaxPool1d(2, stride=2),
                        nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
                        nn.ReLU(),nn.MaxPool1d(2, stride=2),
                        nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1),
                        nn.ReLU(),nn.MaxPool1d(2, stride=2),
                        nn.Conv1d(in_channels=256, out_channels=512, kernel_size=3, stride=1, padding=1),
                        nn.ReLU(),nn.MaxPool1d(2, stride=2),
                        nn.Flatten(),
                        nn.LazyLinear(500),
                        nn.ReLU(),
                        nn.Linear(500, L * 2)  # Output mean and log-variance for each dimension of latent space
                       )
    
decoder = nn.Sequential(
                        nn.Linear(L, 500),
                        nn.ReLU(),
                        nn.Linear(500,512*20),
                        nn.Unflatten(dim=1,unflattened_size=(512,20)),
                        nn.ReLU(),nn.Upsample(scale_factor=2.025),
                        nn.ConvTranspose1d(in_channels=256*2, out_channels=256, kernel_size=3, stride=1, padding=1),
                        nn.ReLU(),nn.Upsample(scale_factor=2.025),
                        nn.ConvTranspose1d(in_channels=256, out_channels=128, kernel_size=3, stride=1, padding=1),
                        nn.ReLU(),nn.Upsample(scale_factor=2.0125),
                        nn.ConvTranspose1d(in_channels=128, out_channels=64, kernel_size=3, stride=1, padding=1),
                        nn.ReLU(),nn.Upsample(scale_factor=2.0065),
                        nn.ConvTranspose1d(in_channels=64, out_channels=32, kernel_size=3, stride=1, padding=1),
                        nn.ReLU(),nn.Upsample(scale_factor=2.00375),
                        nn.ConvTranspose1d(in_channels=32, out_channels=16, kernel_size=3, stride=1, padding=1),
                        nn.ReLU(),nn.Upsample(scale_factor=2.0015),
                        nn.ConvTranspose1d(in_channels=16, out_channels=1, kernel_size=3, stride=1, padding=1),
                        nn.Linear(D, D))


# In[ ]:


data_info, sub, decode_data, data_index = read_original_decode_data(subid.value,lat_sp.value, result_path)
mean_squared_error(sub, decode_data)


# # CROSS VALIDATION 

# In[ ]:


subid = widgets.Dropdown(options=subid_list,description='Subject ID:', disabled=False)

display(subid)

subid2 = widgets.Dropdown(value=subid_list[1], options=subid_list,description='Subject ID Decoder:', disabled=False)

display(subid2)


# In[ ]:


sub1_model = Extract_model(subid.value,lat_sp.value)


# In[ ]:


transformedfile_path ='/raven/u/kasi/Lightning_VAE/3D_Static/data/Transformed_data_voxel/'

encoder_data2 = Extract_data(subid2.value)

latent_space2 = Extract_latent_space(encoder_data2, sub1_model, L)

decoded_data2 = Extract_decode_data(latent_space2, sub1_model, L)


# In[ ]:


mean_squared_error(encoder_data2, decoded_data2)


# # Permute on Random data

# In[ ]:


from scipy.ndimage import gaussian_filter

df = pd.DataFrame(sub)

# Calculate the average of each column
column_means = df.mean()

std_dev = 2

# Generate Gaussian noise for each mean value
noise = np.random.normal(loc=0, scale=std_dev, size=column_means.shape)

# Add the noise to the mean values
mean_with_noise = column_means + noise


sigma = 1.0
mean_with_noise = gaussian_filter(mean_with_noise, sigma=sigma)
mean_with_noise = torch.tensor(mean_with_noise).to(torch.float32)

latent_space2 = Extract_latent_space([mean_with_noise], sub1_model, L)

decoded_data2 = Extract_decode_data(latent_space2, sub1_model, L)

from sklearn.metrics import mean_squared_error 

mean_squared_error(np.array(mean_with_noise), decoded_data2 [0])


# # Reconstruction across the whole brain

# In[ ]:


map_idx, coord_list = get_coordlist()
plot_data_epi(map_idx, coord_list, time_point.value, sub,0, 'RdBu', 'Original brain activity at %dth timepoint '%time_point.value)

map_idx, coord_list  = get_coordlist()
plot_data_epi(map_idx, coord_list, time_point.value, decode_data,0, 'RdBu', 'Decode brain activity at %dth timepoint '%time_point.value)


# In[ ]:


# Compute MSE
mse = np.mean(np.array(sub[:,time_point.value] - decode_data[:,time_point.value]) ** 2)

# Compute RMSE% relative to mean of true values
rmse_percentage = (np.sqrt(mse) / np.mean(np.array(sub[:,time_point.value]))) * 100
print(f"MSE: {mse}")
print(f"RMSE%: {rmse_percentage:.2f}%")

nmse_percentage = (mse / np.var(np.array(sub[:,time_point.value]))) * 100
print(f"NMSE%: {nmse_percentage:.2f}%")

emse_percentage = (mse / np.max(np.abs(np.array(sub[:,time_point.value])))) * 100
print(f"EMSE%: {emse_percentage:.2f}%")


# # Reconstruction across the time series

# In[ ]:


random_indices = np.random.choice(decode_data.shape[0], 2000, replace=False)
ex_data = sub[random_indices]

fig = ()
fig = go.Figure(data=go.Heatmap(z = ex_data, y=list(range(1, len(ex_data)+1,1)), 
                                x=list(range(1, len(ex_data.T)+1,1)),
                                colorscale='RdBu',
                                #text=heatmap_labels, texttemplate="%{text}", textfont={"size":12},
                               colorbar=dict(title="Values", titleside="top", tickmode="array",ticks="outside")))
fig.update_layout(#title=f'Test Dataset Loss at different Latent Dimensionality', 
                  yaxis_title= 'Voxels',width = 500, height = 400, font=dict(size=23, color = 'black'),
                  xaxis_title='Time',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
    )
#fig.update_xaxes(showline=True,linewidth=5,linecolor='black',mirror=True)
#fig.update_yaxes(showline=True,linewidth=5,linecolor='black',mirror=True)


fig.show()


# In[ ]:


ex_data = decode_data[random_indices]

fig = ()
fig = go.Figure(data=go.Heatmap(z = ex_data, y=list(range(1, len(ex_data)+1,1)), 
                                x=list(range(1, len(ex_data.T)+1,1)),
                                colorscale='RdBu',
                                #text=heatmap_labels, texttemplate="%{text}", textfont={"size":12},
                               colorbar=dict(title="Values", titleside="top", tickmode="array",ticks="outside")))
fig.update_layout(#title=f'Test Dataset Loss at different Latent Dimensionality', 
                  yaxis_title= 'Voxels',width = 500, height = 400, font=dict(size=23, color = 'black'),
                  xaxis_title='Time',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
    )
#fig.update_xaxes(showline=True,linewidth=5,linecolor='black',mirror=True)
#fig.update_yaxes(showline=True,linewidth=5,linecolor='black',mirror=True)


fig.show()


# In[ ]:


mean_squared_error(sub[random_indices], decode_data[random_indices])


# # tSNR of input and reconstructed data

# In[ ]:


from scipy.stats import wilcoxon
from scipy import stats
import matplotlib.pyplot as plt

plt.figure(figsize=(18, 5))
sub_index = 1
for subid in subid_list[0:5]:
    data_info, sub, decode_data, data_index = read_original_decode_data(subid,lat_sp.value, result_path)
    
    df1 = pd.DataFrame(sub, columns=[f'Col_{i}' for i in range(1, 1311)])
    df2 = pd.DataFrame(decode_data, columns=[f'Col_{i}' for i in range(1, 1311)])
    
    snr_decode = df2.mean(axis=1) / df2.std(axis=1, ddof=1)  # ddof=1 for sample standard deviation
    snr_sub = df1.mean(axis=1) / df1.std(axis=1, ddof=1)  # ddof=1 for sample standard deviation

    improvements = (snr_decode - snr_sub) / snr_sub * 100

    # Calculate the average improvement
    average_improvement = np.mean(improvements)
    
    print(f"Average tSNR improvement: {average_improvement:.2f}%")
    
    voilin_plot = pd.DataFrame({f'Input_{sub_index}':snr_sub.tolist(), f'Decode_{sub_index}':snr_decode.tolist()})
    df_melted = voilin_plot.melt(var_name="Variable", value_name="Value")
    
    ax = sns.violinplot(data= df_melted, x= 'Variable', y="Value", hue="Variable",split=True, gap=.1, inner="quart", 
                   palette="husl")
    #plt.xlabel(subid)
    sub_index = 1 + sub_index
    
for spine in ax.spines.values():
    spine.set_edgecolor('black')  # Dark border
    spine.set_linewidth(4)       # Thicker border

# Increase font size of x and y axis labels
plt.xlabel("Subjects", fontsize=25)
plt.ylabel("tSNR Values", fontsize=25)

# Increase tick label font size
ax.tick_params(axis='both', labelsize=18)
    
#plt.xticks(rotation=45)
plt.show() 


# # SAMPLE OF DECODED DATA BETWEEN TWO VOXELS 

# In[ ]:


voxel1 =widgets.IntSlider(value=120000, min=0, max=len(sub)-1, step=1, description='Voxel 1:', disabled=False, 
                  continuous_update=True, orientation='horizontal', readout=True, readout_format='d')
display(voxel1)

voxel2 =widgets.IntSlider(value=2500, min=0, max=len(sub)-1, step=1, description='Voxel 2:', disabled=False, 
                  continuous_update=True, orientation='horizontal', readout=True, readout_format='d')
display(voxel2)

time_range = widgets.IntRangeSlider(value
                                    =[200, 301],min=0,max=len(decode_data[voxel1.value]),step=1,
                                    description='Time Range:',disabled=False,continuous_update=True,
                                    orientation='horizontal',readout=True,readout_format='d',)
display(time_range)


# In[ ]:


# Define the time range and voxel values based on user input
time_start, time_end = time_range.value[0], time_range.value[1]
timepoints = list(range(time_start, time_end))

# Extract data for each trace
decode_voxel1 = decode_data[voxel1.value][time_start:time_end]
encode_voxel1 = sub[voxel1.value][time_start:time_end]
decode_voxel2 = decode_data[voxel2.value][time_start:time_end]
encode_voxel2 = sub[voxel2.value][time_start:time_end]

# Initialize figure
fig = go.Figure()

# Plot decode data for voxel1 with solid green line

# Plot encode data for voxel1 with dashed green line
fig.add_trace(go.Scatter(x=timepoints, y=encode_voxel1, mode='lines', line=dict(color='green', dash='dash'),
                        #name=f'Voxel {voxel1.value}'
                       ))

fig.add_trace(go.Scatter(x=timepoints,y=decode_voxel1,mode='lines',line=dict(color='green', dash='solid'),
                        #name=f'Decode {voxel1.value}'
                       ))

# Plot encode data for voxel2 with dashed blue line
fig.add_trace(go.Scatter(x=timepoints, y=encode_voxel2, mode='lines', line=dict(color='blue', dash='dash'),
       #name=f'Voxel {voxel2.value}'
                       ))

# Plot decode data for voxel2 with solid blue line
fig.add_trace(go.Scatter(x=timepoints, y=decode_voxel2, mode='lines', line=dict(color='blue', dash='solid'),
                        #name=f'Decode {voxel2.value}'
                       ))



# Update layout with titles and labels
fig.update_layout(title="Two voxels timeseries of original and decoding data", plot_bgcolor='rgba(0, 0, 0, 0)',
   paper_bgcolor='rgba(0, 0, 0, 0)',font_size=25, font_color="black", xaxis_title="Timepoints",showlegend=False,
   yaxis_title="Range",font=dict(size=25),legend=dict(font_size=25), width = 1200, height = 300)

fig.update_xaxes(showline=True,linewidth=3,linecolor='black',mirror=True)
fig.update_yaxes(showline=True,linewidth=3,linecolor='black',mirror=True, range = [0,1])
fig.update_layout(legend=dict(
   yanchor="bottom",
   y=0.01,
   xanchor="left",
   x=0.01
))


# Show the figure
fig.show()


# # LATENT DIMESIONS PLOTTING WITH EACH OTHER

# In[ ]:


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


# In[ ]:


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


# In[ ]:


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
    value='Yeo17',continuous_update=True,
    description='Labels:',
    disabled=False,
)
display(labels)


# In[ ]:


subs_lv_var = []
subs_lv_mean = []
for subid in subid_list:

    latent_space_tensor = torch.load(result_path + 'outputs/%s/latent_vectors/%s_lv_%d.pt'%
                                     (subid, subid,lat_sp.value))
    latent_space_tensor = latent_space_tensor.cpu().numpy()        
    
    variances = np.var(latent_space_tensor, axis=0)
    sorted_indices = np.argsort(variances)[::-1]
    latent_space_tensor = latent_space_tensor[:,sorted_indices]
    variances = np.var(latent_space_tensor, axis=0)
    mean = np.mean(latent_space_tensor, axis=0)
    
    subs_lv_var.append(variances/np.sum(variances))
    subs_lv_mean.append(mean)
    
subs_lv_var = np.matrix(subs_lv_var)


# In[ ]:


fig = go.Figure()

# Add traces for each row in the matrix
for i in range(subs_lv_var.shape[0]):  # Loop through rows
    fig.add_trace(go.Scatter(
        x=list(range(1, subs_lv_var.shape[1]+1)),  # X-axis (columns)
        y=subs_lv_var[i, :].tolist()[0],  # Y-axis (values from row)
        mode='lines+markers',  # Line graph with markers
        name=f"Line {i+1}",  # Legend name
        line=dict(color="grey" if i != 0 else "red", width=2),  # Color all grey except one
        marker=dict(size=6) 
    ))
    

fig.update_layout(yaxis_title= '% of total Variance',width = 900, height = 500, font=dict(size=30, color = 'black'),
                  xaxis_title='Latent Dimensionality',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
fig.update_xaxes(showline=True,linewidth=5,linecolor='black',mirror=True)
fig.update_yaxes(showline=True,linewidth=5,linecolor='black',mirror=True)

# Show plot
fig.show()


# In[ ]:


import matplotlib.pyplot as plt
import numpy as np

# Data for months and mean temperature (°F)
months = list(range(1, len(subs_lv_mean[0].tolist())+1,1))
mean_temp = subs_lv_mean[0].tolist()
error = subs_lv_var[0].tolist()[0]

# Convert months to x-axis positions
x_pos = np.arange(len(months))

# Create figure
fig, ax = plt.subplots(figsize=(8, 5))

# Plot error bars and points
ax.errorbar(x_pos, mean_temp, yerr=error, fmt='o', color='black', ecolor='black', capsize=3)

# Formatting
ax.set_xticks(x_pos)
ax.set_xticklabels(months, fontdict = {'fontsize': 25, }, color = 'black')
ax.set_xlabel("Latent Dimensions", fontdict = {'fontsize': 25}, color = 'black')
ax.set_ylabel("Values", fontdict = {'fontsize': 25}, color = 'black')
plt.tick_params(axis='y', labelsize=25, color = 'black')
# Remove top and right border for cleaner design
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)



plt.show()


# In[ ]:


subid = widgets.Dropdown(options=subid_list,description='Subject ID:', disabled=False)

display(subid)

lat_sp =widgets.IntSlider(value=9, min=2, max=16, step=1, description='Latent Dim:', disabled=False, 
                  orientation='horizontal', readout=True, readout_format='d')

display(lat_sp)

time_point =widgets.IntSlider(value=900, min=0, max=1309, step=1, description='Timepoint:', disabled=False, 
                  continuous_update=True, orientation='horizontal', readout=True, readout_format='d')
display(time_point)


# In[ ]:


latent_space_tensor = torch.load(result_path + 'outputs/%s/latent_vectors/%s_lv_%d.pt'%(subid.value, subid.value,lat_sp.value))
latent_space_tensor = latent_space_tensor.cpu().numpy()        

variances = np.var(latent_space_tensor, axis=0)

# Sort rows based on variance (ascending order)
sorted_indices = np.argsort(variances)[::-1]
latent_space_tensor = latent_space_tensor[:,sorted_indices]


# In[ ]:


df = pd.DataFrame(latent_space_tensor).corr()

fig = ()
fig = go.Figure(data=go.Heatmap(z=df, y=df.columns+1, x=df.columns+1,colorscale= 'RdBu',zmin =-1, zmax = 1,
                                #text=heatmap_labels, texttemplate="%{text}", textfont={"size":12},
                               colorbar=dict(title="Corr", titleside="top", tickmode="array",
                                             tickvals= [1, 0, -1],
                                             ticktext=["Positive 1", "No 0", "Negative -1"],ticks="outside")))
fig.update_layout(#title=f'Correlation between Latent Dimensionalities', 
                  yaxis_title= 'Latent Dimensions',width = 700, height = 500, font=dict(size=25, color = 'black'),
                  xaxis_title='Latent Dimensions',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                 yaxis_tickvals = list(range(1, len(df.columns)+1,1)), xaxis_tickvals = list(range(1, len(df.columns)+1,1)))
fig.update_xaxes(showline=True,linewidth=5,linecolor='black',mirror=True)
fig.update_yaxes(showline=True,linewidth=5,linecolor='black',mirror=True)


fig.show()


# In[ ]:


for dim in range (0, lat_sp.value):
    
    map_idx, coord_list = get_coordlist()
    
    plot_data_epi(map_idx, coord_list, 'latent', latent_space_tensor, dim, 'RdBu', 'Latent Dimensionality %d'%(dim+1))
    #dis = plotting.plot_epi(modified_atlas_img,cut_coords = (0, 0, 0), cmap = cmap,vmin=1, colorbar = True,black_bg=False)


# # VISUALISE LATENT DIMENSIONS :- tSNE, PCA, Umap

# In[ ]:


labels = widgets.Dropdown(
    
    options= labels_df.columns,
    value='Yeo17',continuous_update=True,
    description='Labels:',
    disabled=False,
)
display(labels)


# In[ ]:


tsne_result_sub, pca_result_sub, umap_result_sub, ica_result_sub = visualize_latent_space(sub)


# In[ ]:


config = {
  'toImageButtonOptions': {
    'format': 'png', # one of png, svg, jpeg, webp
    'filename': 'custom_image',
    'height': 500,
    'width': 700,
    'scale':6 # Multiply title/legend/axis/canvas sizes by this factor
  }
}


# In[ ]:


df = pd.DataFrame(latent_space_tensor)
col = df.columns

if labels.value == 'Hemisphere':
    color_range = {'LH':'red', 'RH':'green'}

else :
    dict_df = labels_df.set_index(labels.value)['color'].to_dict()
    color_range = dict_df


df = pd.DataFrame({'x': tsne_result_sub[:, 0], 'y': tsne_result_sub[:, 1], "Label":labels_df[labels.value].astype(str)})

fig = px.scatter(df, x='x', y='y', color='Label', color_discrete_map=color_range,
                 title='t-SNE', size_max=18)
fig.update_layout(plot_bgcolor='rgba(0, 0, 0, 0)',paper_bgcolor='rgba(0, 0, 0, 0)',font_size = 22,font_color = 'Black',
                  xaxis_title="t-SNE C1", yaxis_title="t-SNE C2",coloraxis_colorbar=dict(title="Brain Label"), width=800, height=600)
#fig.write_image("latentspace_%d_2d_tsne.png"%L)
fig.update_xaxes(showline=True,linewidth=3,linecolor='black',mirror=True)
fig.update_yaxes(showline=True,linewidth=3,linecolor='black',mirror=True)
    
fig.show(config=config)
        
fig = ()
df = pd.DataFrame({'x': pca_result_sub[:, 0], 'y': pca_result_sub[:, 1], 'Label': labels_df[labels.value].astype(str)})
fig = px.scatter(df, x='x', y='y', color='Label', hover_data=['Label'], color_discrete_map=color_range, 
                 title='PCA', width=700, height=700)
fig.update_traces(marker=dict(size=8, opacity = 0.8))
fig.update_layout(plot_bgcolor='rgba(0, 0, 0, 0)',paper_bgcolor='rgba(0, 0, 0, 0)',font_size = 22,font_color = 'Black',
                 xaxis_title="PCA C1", yaxis_title="PCA C2",coloraxis_colorbar=dict(title="Brain Label"), width=800, height=600)
#fig.write_image("latentspace_%d_2d_pca.png"%L)
fig.update_xaxes(showline=True,linewidth=3,linecolor='black',mirror=True)
fig.update_yaxes(showline=True,linewidth=3,linecolor='black',mirror=True)
    
fig.show(config=config)

fig = ()
df = pd.DataFrame({'x': ica_result_sub[:, 0], 'y': ica_result_sub[:, 1], 'Label': labels_df[labels.value].astype(str)})
fig = px.scatter(df, x='x', y='y', color='Label', hover_data=['Label'], color_discrete_map=color_range, 
                 title='ICA', width=700, height=700)
fig.update_traces(marker=dict(size=8, opacity = 0.8))
fig.update_layout(plot_bgcolor='rgba(0, 0, 0, 0)',paper_bgcolor='rgba(0, 0, 0, 0)',font_size = 22,font_color = 'Black',
                 xaxis_title="ICA C1", yaxis_title="ICA C2",coloraxis_colorbar=dict(title="Brain Label"), width=800, height=600)
#fig.write_image("latentspace_%d_2d_pca.png"%L)
fig.update_xaxes(showline=True,linewidth=3,linecolor='black',mirror=True)
fig.update_yaxes(showline=True,linewidth=3,linecolor='black',mirror=True)
    
fig.show(config=config)


# In[ ]:


tsne_result, pca_result, umap_result, ica_result = visualize_latent_space(latent_space_tensor)


# In[ ]:


if labels.value == 'Hemisphere':
    color_range = {'LH':'red', 'RH':'green'}

else :
    dict_df = labels_df.set_index(labels.value)['color'].to_dict()
    color_range = dict_df
df = pd.DataFrame({'x': tsne_result[:, 0], 'y': tsne_result[:, 1], "Label":labels_df[labels.value].astype(str)})

fig = px.scatter(df, x='x', y='y', color='Label', color_discrete_map=color_range,
                 title='t-SNE', size_max=18)
fig.update_layout(plot_bgcolor='rgba(0, 0, 0, 0)',paper_bgcolor='rgba(0, 0, 0, 0)',font_size = 22,font_color = 'Black',
                  xaxis_title="t-SNE C1", yaxis_title="t-SNE C2",coloraxis_colorbar=dict(title="Brain Label"), width=800, height=600)
#fig.write_image("latentspace_%d_2d_tsne.png"%L)
fig.update_xaxes(showline=True,linewidth=3,linecolor='black',mirror=True)
fig.update_yaxes(showline=True,linewidth=3,linecolor='black',mirror=True)
    
fig.show(config=config)
        
fig = ()
df = pd.DataFrame({'x': pca_result[:, 0], 'y': pca_result[:, 1], 'Label': labels_df[labels.value].astype(str)})
fig = px.scatter(df, x='x', y='y', color='Label', hover_data=['Label'], color_discrete_map=color_range, 
                 title='PCA', width=700, height=700)
fig.update_traces(marker=dict(size=8, opacity = 0.8))
fig.update_layout(plot_bgcolor='rgba(0, 0, 0, 0)',paper_bgcolor='rgba(0, 0, 0, 0)',font_size = 22,font_color = 'Black',
                 xaxis_title="PCA C1", yaxis_title="PCA C2",coloraxis_colorbar=dict(title="Brain Label"), width=800, height=600)
#fig.write_image("latentspace_%d_2d_pca.png"%L), width=800, height=600
fig.update_xaxes(showline=True,linewidth=3,linecolor='black',mirror=True)
fig.update_yaxes(showline=True,linewidth=3,linecolor='black',mirror=True)
    
fig.show(config=config)
          

fig = ()
df = pd.DataFrame({'x': ica_result[:, 0], 'y': ica_result[:, 1], 'Label': labels_df[labels.value].astype(str)})
fig = px.scatter(df, x='x', y='y', color='Label', hover_data=['Label'], color_discrete_map=color_range, 
                 title='ICA', width=700, height=700)
fig.update_traces(marker=dict(size=8, opacity = 0.8))
fig.update_layout(plot_bgcolor='rgba(0, 0, 0, 0)',paper_bgcolor='rgba(0, 0, 0, 0)',font_size = 22,font_color = 'Black',
                 xaxis_title="ICA C1", yaxis_title="ICA C2",coloraxis_colorbar=dict(title="Brain Label"), width=800, height=600)
#fig.write_image("latentspace_%d_2d_pca.png"%L)
fig.update_xaxes(showline=True,linewidth=3,linecolor='black',mirror=True)
fig.update_yaxes(showline=True,linewidth=3,linecolor='black',mirror=True)
    
fig.show(config=config)


# In[ ]:


from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import silhouette_score

km_input = KMeans(n_clusters=17, random_state=42).fit(pca_result_sub)
km_latent = KMeans(n_clusters=17, random_state=42).fit(pca_result)

# Adjusted Purity = ARI
ari_input = adjusted_rand_score(labels_df[labels.value].astype(str), km_input.labels_)
ari_latent = adjusted_rand_score(labels_df[labels.value].astype(str), km_latent.labels_)

# Silhouette score
sil_input = silhouette_score(pca_result_sub, km_input.labels_)
sil_latent = silhouette_score(pca_result, km_latent.labels_)

print(ari_input, ari_latent)
print(sil_input, sil_latent)


# In[ ]:


pca_input = PCA(n_components=9).fit_transform(sub)
pca_latent = latent_space_tensor


km_input = KMeans(n_clusters=17, random_state=42).fit(pca_input)
km_latent = KMeans(n_clusters=17, random_state=42).fit(pca_latent)

# Adjusted Purity = ARI
ari_input = adjusted_rand_score(labels_df['Yeo17'].astype(str), km_input.labels_)
ari_latent = adjusted_rand_score(labels_df['Yeo17'].astype(str), km_latent.labels_)

# Silhouette score
sil_input = silhouette_score(pca_result_sub, km_input.labels_)
sil_latent = silhouette_score(pca_result, km_latent.labels_)

print(ari_input, ari_latent)
print(sil_input, sil_latent)

