
import lightning 
import os
from itertools import chain
import glob

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_digits
from sklearn import datasets
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
from pytorch_model_summary import summary

from nilearn import datasets, image, plotting
from nilearn.masking import apply_mask
import pandas as pd
import itertools
from sklearn.manifold import TSNE
import plotly.express as px
from sklearn.decomposition import PCA
import umap
from sklearn.manifold import MDS
import plotly.express as px
from sklearn.model_selection import train_test_split

from numpy import unique
from numpy import where
from matplotlib import pyplot
from sklearn.datasets import make_classification
from sklearn.mixture import GaussianMixture
import random
import plotly.graph_objects as go
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


PI = torch.from_numpy(np.asarray(np.pi))
EPS = 1.e-5

class VAE(lightning.LightningModule):
    def __init__(self, encoder_net, decoder_net, num_vals=256, L=16, path ='', beta = 0):
        super(VAE, self).__init__()
        self.save_hyperparameters(ignore=['encoder_net','decoder_net'])
        self.encoder = encoder_net
        self.decoder = decoder_net
        self.prior = Prior(L=L)
        self.num_vals = num_vals
        self.test_path = path
        self.training_losses = []
        self.validation_losses = []
        self.beta_value = beta
        
    def reparameterization(self, mu, log_var):
        
        std = torch.exp(0.5*log_var)
        eps = torch.randn_like(std)

        return mu + std  * eps
    
    def forward(self, x):
        
        h_e = self.encoder(x)
        h_e = torch.flatten(h_e, start_dim=1)
       
        mu_e, log_var_e = torch.chunk(h_e, 2, dim=-1)
        
        
        if (mu_e is None) and (log_var_e is None):
            mu_e, log_var_e = self.encoder(x)
        else:
            if (mu_e is None) or (log_var_e is None):
                raise ValueError('mu and log-var can`t be None!')
        
        z = self.reparameterization(mu_e, log_var_e)
        
        h_d = self.decoder(z)
        #h_d = h_d.reshape(h_d.shape[2])

        
        log_p = F.mse_loss(h_d,x, reduction ='mean')

        #z = z.reshape(z.shape[1])
        #mu_e = mu_e.reshape(mu_e.shape[1])
        #log_var_e =log_var_e.reshape(log_var_e.shape[1])
        
        return z,mu_e,log_var_e,h_d,log_p

    def training_step(self, batch, batch_idx, reduction='avg'):
        # encoder
        train_loss = 0
        
        x = batch
        x = x.view(x.size(0), 1, -1)

        z, mu_e, log_var_e,h_d, log_p = self.forward(x) 
            
        # ELBO
        RE = log_p

        # Kingma and Welling. Auto-Encoding Variational Bayes. ICLR, 2014
        # 0.5 * sum(1 + log(sigma^2)-mu^2 - sigma^2)
        #KL = -0.5 * torch.sum(1 + log_var_e - mu_e.pow(2) - log_var_e.exp(), dim=-1)

        # CHANGED HERE
        KL = -0.5 * torch.sum(1 + log_var_e - mu_e.pow(2) - log_var_e.exp(), dim= -1)
        beta = self.beta_value
        if reduction == 'sum':
            loss = RE + beta * KL.sum()
        else:
            loss = RE + beta * KL.mean()
            
        #print(loss)
        train_loss = train_loss + loss
        
        train_loss = train_loss/len(batch)
        self.training_losses.append(train_loss)
        
        self.generate_plots(batch, batch_idx)
        return train_loss
    
    def on_train_epoch_end(self):
        # Calculate average training loss
        avg_train_loss = torch.stack(self.training_losses).mean()
        # Log the average training loss for the epoch
        self.log('train_loss', avg_train_loss)
        # Clear the list for the next epoch
        self.training_losses.clear()
    
    def validation_step(self, batch, batch_idx, reduction='avg'):
        
        val_loss = 0
        
        x= batch
        x = x.view(x.size(0), 1, -1)
        
        z, mu_e, log_var_e,h_d, log_p = self.forward(x)
            
        # ELBO
        RE = log_p

        # CHANGED HERE
        KL = -0.5 * torch.sum(1 + log_var_e - mu_e.pow(2) - log_var_e.exp(), dim= -1)
        beta = self.beta_value
        if reduction == 'sum':
            loss = RE + beta * KL.sum()
        else:
            loss = RE + beta * KL.mean()
        
        val_loss = val_loss + loss
        val_loss = val_loss/len(batch)
        
        self.validation_losses.append(val_loss)
        
        return val_loss
    
    def on_validation_epoch_end(self):
        
        avg_val_loss = torch.stack(self.validation_losses).mean()
        # Log the average validation loss for the epoch
        self.log('val_loss', avg_val_loss)
        # Clear the list for the next epoch
        self.validation_losses.clear()
    
    def test_step(self, batch, batch_idx, reduction='avg'):
        
        test_loss = 0
        
        x = batch
        x = x.view(x.size(0), 1, -1)
        
        z, mu_e, log_var_e,h_d, log_p = self.forward(x)
            
        # ELBO
        RE = log_p
        
        # CHANGED HERE
        KL = 0
        beta = 0
        if reduction == 'sum':
            loss = RE + beta*KL
        else:
            loss = RE + beta*KL
        
        test_loss = test_loss + loss
            
        print(f'Epoch: {self.current_epoch}, Test Loss : {test_loss:.3g}')
        self.log("test_loss", test_loss)
        #self.generate_plots(batch)
        
        
        return test_loss
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        return optimizer

    
    def extract_mse_error(self, batch):
        
        x = batch
        
        z, mu_e, log_var_e,h_d, log_p = self.forward(x)
        
        return z, mu_e, log_var_e,h_d, log_p
    
    def generate_plots(self, batch, batch_idx):
        
        if (self.current_epoch % 100) == 0:
            x= batch
            batch = x.view(x.size(0), 1, -1)
            random_integer = random.randint(0, len(batch)-1)
            z, mu_e, log_var_e,h_d,log_p = self.forward(batch)
            #print(batch[random_integer].tolist()[0], h_d[random_integer].tolist()[0])
            my_range = list(range(len(batch[random_integer].tolist()[0][0:60])))
            f1 = go.Figure(
                data = [go.Scatter(y=batch[random_integer].tolist()[0][0:60], x=my_range, name="Encode"),
                        go.Scatter(y=h_d[random_integer].tolist()[0][0:60], x=my_range, name="Decode"),],
                layout = {"xaxis": {"title": "Time points"}, "yaxis": {"title": "Values"}, "title": "Random voxel"})
            f1.write_image(self.test_path + '_%s.png'%self.current_epoch) 
    
    
        
class Prior(lightning.LightningModule):
    def __init__(self, L):
        super(Prior, self).__init__()
        self.L = L

    def sample(self, batch_size):
        z = torch.randn((batch_size, self.L))
        return z

    def log_prob(self, z):
        return log_standard_normal(z)


def log_normal_diag(x, mu, log_var, reduction=None, dim=None):
    
    D = x.shape[0]
    log_p = -0.5 * D * torch.log(2. * PI) - 0.5 * log_var - 0.5 * torch.exp(-log_var) * (x - mu)**2.
    if reduction == 'avg':
        return torch.mean(log_p, dim)
    elif reduction == 'sum':
        return torch.sum(log_p, dim)
    else:
        return log_p

def log_standard_normal(x, reduction=None, dim=None):
    D = x.shape[0]
    log_p = -0.5 * D * torch.log(2. * PI) - 0.5 * x**2.
    if reduction == 'avg':
        return torch.mean(log_p, dim)
    elif reduction == 'sum':
        return torch.sum(log_p, dim)
    else:
        return log_p

def visualize_latent_space(model, labels, latent_vectors):

    labels = np.array(labels)
    
    #latent_vectors = latent_vectors[~np.isnan(latent_vectors).any(axis=1)]    
    print(latent_vectors.shape)
    # Apply TSNE to reduce dimensionality to 2
    
    tsne = TSNE(n_components=2, random_state=100)
    tsne_result = tsne.fit_transform(latent_vectors)
    print('tsne_done')
    
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(latent_vectors)
    print('pca_done')
    
    fit = umap.UMAP()
    umap_result = fit.fit_transform(latent_vectors)
    print('umap_done')
    
    #embedding = MDS(n_components=2)
    #mds_result = embedding.fit_transform(latent_vectors)
    #print('mds_done')
    
    return tsne_result, pca_result, umap_result, latent_vectors

def Gaussian_clustering_algo(latent_vectors, components, path):
    
    gaussian_model = GaussianMixture(n_components= components)
    # train the model
    gaussian_model.fit(latent_vectors)
    # assign each data point to a cluster
    gaussian_result = gaussian_model.predict(latent_vectors)
    # get all of the unique clusters
    gaussian_clusters = unique(gaussian_result)
    # plot Gaussian Mixture the cluster
    for gaussian_cluster in gaussian_clusters:
        # get data points that fall in this cluster
        index = where(gaussian_result == gaussian_cluster)
        # make the plot
        pyplot.scatter(latent_vectors[index, 0], latent_vectors[index, 1])
    # show the Gaussian Mixture plot
    pyplot.show()
    pyplot.savefig(path+'_gaussian.png')
    
    return(gaussian_result)

def parse_tensorboard_log(log_dir):
    event_acc = EventAccumulator(log_dir)
    event_acc.Reload()

    # Get list of all tags (metrics) in the log file
    tags = event_acc.Tags()['scalars']

    # Initialize lists to store steps and values for each tag
    data = {}
    for tag in tags:
        data[tag] = {'steps': [], 'values': []}

    # Iterate through each tag and extract steps and values
    for tag in tags:
        events = event_acc.Scalars(tag)
        for event in events:
            data[tag]['steps'].append(event.step)
            data[tag]['values'].append(event.value)
            
    data = dict((k, data[k]) for k in ('train_loss', 'val_loss'))
    return data

# Function to plot data
def plot_tensorboard_data(data, path):
    fig = go.Figure()

    for tag, values in data.items():
        
        fig.add_trace(go.Scatter(x=list(np.array(values['steps'])), y=values['values'],
                    mode='lines', name=tag))
        
        fig.update_layout(title='Loss during Train and Validation',
                      plot_bgcolor='rgba(0, 0, 0, 0)',paper_bgcolor='rgba(0, 0, 0, 0)',font_size =22,
                      xaxis_title='Epochs',
                      yaxis_title='Value')
        #fig.show() 
    fig.write_image(path)
    