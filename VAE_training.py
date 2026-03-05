#!/usr/bin/env python
# coding: utf-8

# In[1]:


import VAE_Lig2
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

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
import optuna

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from numpy import unique
from numpy import where
from itertools import chain
from nilearn import datasets, image, plotting, surface, masking
from nilearn.masking import apply_mask
from bids.layout import BIDSLayout
from torch.utils.data import Dataset, DataLoader, random_split
from torch import optim, nn, utils, Tensor
from sklearn.preprocessing import MinMaxScaler
from sklearn.manifold import TSNE, MDS
from sklearn.decomposition import PCA
from sklearn.datasets import make_classification
from sklearn.mixture import GaussianMixture
from pytorch_model_summary import summary
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from optuna.integration import PyTorchLightningPruningCallback


# In[2]:


fmri_data_dir = '/u/kasi/Lightning_VAE/3D_Static/data/My_fMRI_study/data/ds001338'
transformedfile_path ='/raven/u/kasi/Lightning_VAE/3D_Static/data/Transformed_data_voxel/'

# --- Set up the BIDS layoutt and include the derivatives in it
layout = BIDSLayout(fmri_data_dir, derivatives = True, validate = False)

# Extract subject ids
sub_ids = layout.get_subjects()

# Extract particular subject id
sub_int = int(os.getenv('SLURM_ARRAY_TASK_ID', '0'))
sub_id = sub_ids[sub_int]

# Extract Transformed data
data_info = pd.read_csv(transformedfile_path +'%s_2D_info.csv'%sub_id,index_col=0)
#all_zeros_mask = (data_info == 0).all(axis=1)
#data_info = data_info[~all_zeros_mask]
data_info.index.name='Index1'
    
# Normalise the input data between 0 and 1
sub = data_info.to_numpy()
sub = torch.tensor(sub, dtype=torch.float32)
scaler = MinMaxScaler()
sub = scaler.fit_transform(sub)
sub = torch.tensor(sub, dtype=torch.float32)


# Hyperparams
D = sub.shape[1]   # input dimension
num_vals =1
L =  int(os.getenv('VAR1', '9'))

# CHANGED HERE

result_path = '/raven/u/kasi/Lightning_VAE/3D_Static/results/1D_temporal_cnn_smooth_voxel_beta0.00001/'
    
last_checkpoint_path = result_path +'checkpoints/model_%s_%d_time.ckpt'%(sub_id,L)

if not (os.path.exists(result_path)):  
    os.mkdir(result_path)
    
if not(os.path.exists(result_path +'tb_logs/')):   
    os.mkdir(result_path +'tb_logs/') 
if not(os.path.exists(result_path +'checkpoints/')):   
    os.mkdir(result_path +'checkpoints/')
if not(os.path.exists(result_path +'outputs/')):   
    os.mkdir(result_path +'outputs/')
if not(os.path.exists(result_path + 'outputs/%s/'%sub_id)):   
    os.mkdir(result_path + 'outputs/%s/'%sub_id)   
if not(os.path.exists(result_path + 'outputs/%s/umap/'%sub_id)):   
    os.mkdir(result_path + 'outputs/%s/umap/'%sub_id)
if not(os.path.exists(result_path + 'outputs/%s/latent_vectors/'%sub_id)): 
    os.mkdir(result_path + 'outputs/%s/latent_vectors/'%sub_id)
if not(os.path.exists(result_path + 'outputs/%s/clustering/'%sub_id)):  
    os.mkdir(result_path + 'outputs/%s/clustering/'%sub_id)       
if not(os.path.exists(result_path + 'outputs/%s/test_train_time/'%sub_id)):  
    os.mkdir(result_path + 'outputs/%s/test_train_time/'%sub_id)
if not(os.path.exists(result_path + 'outputs/%s/mse_error/'%sub_id)):  
    os.mkdir(result_path + 'outputs/%s/mse_error/'%sub_id)
if not(os.path.exists(result_path + 'outputs/%s/test_plot/'%sub_id)):  
    os.mkdir(result_path + 'outputs/%s/test_plot/'%sub_id)
if not(os.path.exists(result_path + 'outputs/%s/decoding_data/'%sub_id)):  
    os.mkdir(result_path + 'outputs/%s/decoding_data/'%sub_id)
    
latent_space_list = []
latent_space_tensor = []
mse_error_list = []
decoding_data = []
    
print('Analysis in %d Dimensions in %s'%(L, sub_id))

transformedfile_path ='/raven/u/kasi/Lightning_VAE/3D_Static/data/Transformed_data_voxel/'

test_result_list = []
epoch_run_list = []
latent_space_list = []
latent_space_tensor = []
mse_error_list = []
decoding_data = []

# In[5]:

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
                        #nn.Linear(512*20, 1000),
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


def objective(trial):
    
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

     # Print the summary (like in Keras)
    print("ENCODER:\n", summary(encoder, torch.zeros(1,1,sub.shape[1]), show_input=False, show_hierarchical=False))
    print("\nDECODER:\n", summary(decoder, torch.zeros(1,L), show_input=False, show_hierarchical=False))
        
    # Prepare data
    
    sub_train, sub_val, sub_test = random_split(sub, [0.7, 0.1, 0.2], generator=torch.Generator().manual_seed(42))
    labels = data_info.index.tolist()
    sub_train = DataLoader(sub_train, batch_size= 280, shuffle=True, num_workers=11)
    sub_val = DataLoader(sub_val, batch_size=280,  num_workers= 11)
    sub_test = DataLoader(sub_test, batch_size=280,  num_workers= 11)

    # Define checkpoint callback to save best model based on validation loss
    checkpoint_callback = ModelCheckpoint(monitor='val_loss',  # Specify the metric to monitor for saving the best model
                                      mode='min',  # 'min' or 'max' depending on whether a lower or higher metric is better
                                      save_top_k=1,         # Save the top k models
                                      dirpath=result_path +'checkpoints/',  # Directory to save the checkpoints
                                      filename="model_%s_%d_%d"%(sub_id,L,trial.number),  # Checkpoint file naming pattern
                                      save_last =False)
    
    early_stop_callback = EarlyStopping(monitor='val_loss', min_delta=0.0000, patience=100, verbose=False, 
                                        mode="min")

    # Initialize trainer
    logger = TensorBoardLogger(result_path +'tb_logs/', name="mse_error_%s_%d_%d"%(sub_id, L,trial.number))
    
    # Run multiple training iterations
        
    model = VAE_Lig2.VAE(encoder_net=encoder, decoder_net=decoder, num_vals=num_vals, L=L,
                     path = result_path + 'outputs/%s/test_plot/trainplot_%s_%d_%d'%(sub_id,sub_id,L,trial.number), beta = 0.00001) # ChaNGE HERE
        
    trainer = lightning.Trainer(max_epochs=2000, callbacks=[checkpoint_callback, early_stop_callback, 
                                                        PyTorchLightningPruningCallback(trial, monitor="val_loss")], 
                            logger = logger, limit_train_batches= len(sub_train))        
        
    # Train the model
    trainer.fit(model=model, train_dataloaders=sub_train, val_dataloaders=sub_val)
    
    val_loss = trainer.callback_metrics["val_loss"].item()
    
    test_result = trainer.test(model= model, dataloaders=sub_test,  verbose=False)
    test_loss = test_result[0]['test_loss']

    #trainer.test(best_model, test_loader)
    
    trial.set_user_attr("best_model_path", checkpoint_callback.best_model_path)
    trial.set_user_attr("test_loss", test_loss)
    
    # Step 5: Save the best model with the least loss
    return  val_loss

study = optuna.create_study()  # We're minimizing the loss
study.optimize(objective, n_trials=20)  # Run 10 trials for example

trials_with_test_loss = [t for t in study.trials if 'test_loss' in t.user_attrs and t.state == optuna.trial.TrialState.COMPLETE]
if trials_with_test_loss:
    best_trial = min(trials_with_test_loss, key=lambda t: t.user_attrs['test_loss'])
    print(f"Best trial with test_loss: {best_trial.number}, test_loss: {best_trial.user_attrs['test_loss']}")
else:
    print("No completed trials with 'test_loss'")


# In[32]:


best_model_path = best_trial.user_attrs['best_model_path']
test_result_list.append(best_trial.user_attrs['test_loss'])
 
log_dir = result_path +'tb_logs/mse_error_%s_%d_%d/version_0'%(sub_id, L, best_trial.number)   # Path to the directory where TensorBoard log files are stored
data = VAE_Lig2.parse_tensorboard_log(log_dir)
epoch_run_list.append(len(data['train_loss']['steps']))
VAE_Lig2.plot_tensorboard_data(data,result_path + 'outputs/%s/test_train_time/%s_%d_%d.png'%(sub_id,sub_id, L, best_trial.number))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
sub_all = torch.reshape(sub,(len(data_info),1, 1310)).to(device)

best_model = VAE_Lig2.VAE(encoder_net=encoder, decoder_net=decoder)
checkpoint = torch.load(best_model_path)
best_model.load_state_dict(checkpoint['state_dict'])
best_model.eval()
best_model = best_model.to(device)

with torch.no_grad():
    for x in sub_all:
        x = torch.reshape(x,(1,1, 1310))
        z, mu_e, log_var_e,h_d, log_p = best_model.extract_mse_error(x)
        #print(latent_space.shape)
        latent_space_list.append(z)
        mse_error_list.append(log_p)
        decoding_data.append(h_d)
        
latent_space_tensor = torch.stack(latent_space_list)
latent_space_tensor  = torch.reshape(latent_space_tensor,(len(latent_space_tensor), L))
print("Latent Space Shape:", latent_space_tensor.shape)
torch.save(latent_space_tensor, result_path + 'outputs/%s/latent_vectors/%s_lv_%d.pt'%(sub_id,sub_id, L))
    
decoding_data_tensor = torch.stack(decoding_data)
decoding_data_tensor  = torch.reshape(decoding_data_tensor,(len(decoding_data_tensor), 1310))
decoding_data_df = pd.DataFrame(decoding_data_tensor.cpu().numpy())
torch.save(decoding_data_df, result_path + 'outputs/%s/decoding_data/%s_decoding_data_%d.pt'%(sub_id,sub_id, L))
    
mse_error_list  = torch.stack(mse_error_list)
with open(result_path + 'outputs/%s/mse_error/mse_error_%s_%d.csv'%(sub_id, sub_id,L), 'a', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(mse_error_list)
        
if os.path.exists(result_path + 'outputs/test_epoch_error.csv'):
    print(test_result_list, epoch_run_list)
    df = pd.read_csv(result_path + 'outputs/test_epoch_error.csv', index_col=0)
    df.at[sub_id, str(L)] = str(list(zip(test_result_list, epoch_run_list)))
    df.to_csv(result_path + 'outputs/test_epoch_error.csv', index=True)
else:
    print(test_result_list, epoch_run_list)
    df = pd.DataFrame(columns=range(2,17), index = sub_ids)
    df.at[sub_id, L] = list(zip(test_result_list, epoch_run_list))
    df.to_csv(result_path + 'outputs/test_epoch_error.csv', index=True)     


# In[45]:


decoding_data_tensor = decoding_data_tensor.cpu().detach().numpy()
#sub = torch.reshape(sub,(177743, 1310))
plt.plot(range(0,60),decoding_data_tensor[50000][0:60] - decoding_data_tensor[250][0:60], label='decode_diff')
plt.plot(range(0,60),sub[50000][0:60] - sub[250][0:60], label='encode_diff')
#fig.write_image("fig1.png")


# In[46]:


plt.plot(range(0,60),decoding_data_tensor[50000][0:60],'g',label ='decode[50000]')
plt.plot(range(0,60), sub[50000][0:60],'g--',label ='encode[50000]')
plt.plot(range(0,60), decoding_data_tensor[250][0:60],'b',label ='decode[250]')
plt.plot(range(0,60), sub[250][0:60],'b--',label ='encode[250]')
plt.legend()
#fig.write_image("fig2.png")

