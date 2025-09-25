import pandas as pd 
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from glob import glob
from tqdm.notebook import tqdm
from sklearn.decomposition import PCA
import h5py
from scipy import stats
from sklearn.decomposition import KernelPCA
scaler = StandardScaler()


def load_short_fc(ts,time_window=50):
    # ts -> time length,271, window -> 50
    fcs = []
    for i in range(0,ts.shape[0],time_window):
        select_ts = ts[i:i+time_window,:]
        fc = np.corrcoef(select_ts.T)
        fcs.append(fc[np.triu_indices(select_ts.shape[1],k=1)])
    return np.array(fcs)


with open('../train_subs.txt','r') as f:
    Train_subjects = f.read().split('\n')
with open('../test_subs.txt','r') as f:
    Val_subjects = f.read().split('\n')

trian_fcs = []
for subject in tqdm(Train_subjects):
    sub_glob_paths = glob(f'/data100/home/ghost/ghost_hcp/time_series/{subject}/ses-1/*run-1*_gs_nofilter.npy')
    for sub_path in sub_glob_paths:
        ts = np.load(sub_path)
        trian_fcs.append(load_short_fc(ts))
trian_fcs_array = np.vstack(trian_fcs)
trian_fcs_array_zscore = stats.zscore(trian_fcs_array,axis=1)
pca = KernelPCA(n_components=1000) 
train_fcs_array_scaled = scaler.fit_transform(trian_fcs_array_zscore)
train_fcs_array_pcs = pca.fit_transform(train_fcs_array_scaled)

kmeans = KMeans(n_clusters=4, random_state=42)
final_labels = final_kmeans.fit_predict(train_fcs_array_pcs_scaled)


### genenrate test data
test_fcs = []
for subject in tqdm(Val_subjects):
    sub_glob_paths = glob(f'/data100/home/ghost/ghost_hcp/time_series/{subject}/ses-[1-2]/*_gs_nofilter.npy')
    subject_runs_fc = []
    
    for sub_path in sub_glob_paths:
        ts = np.load(sub_path)
        subject_runs_fc.append(load_short_fc(ts))
    test_fcs.append(subject_runs_fc)


test_labels = {}
for sub,sub_fcs in zip(Val_subjects,test_fcs):
    sub_fc = np.vstack(sub_fcs)
    sub_fc = np.nan_to_num(sub_fc)
    sub_fc_z = stats.zscore(sub_fc,axis=1)
    sub_fc_scaled = scaler.transform(sub_fc_z)
    sub_fc_pcs = pca.transform(sub_fc_scaled)
    sub_labels = final_kmeans.predict(sub_fc_pcs)
    test_labels[sub] = sub_labels

ls = np.concatenate([v for v in test_labels.values()]).tolist()
from collections import Counter
test_fcs_nogs = []
for subject in tqdm(Val_subjects):
    sub_glob_paths = glob(f'/data100/home/ghost/ghost_hcp/time_series/{subject}/ses-[1-2]/*_nogs_nofilter.npy')
    subject_runs_fc = []
    for sub_path in sub_glob_paths:
        ts = np.load(sub_path)
        subject_runs_fc.append(load_short_fc(ts))
    test_fcs_nogs.append(subject_runs_fc)
os.makedirs('../data')
h5_file0 = h5py.File(f'../data/cluster0_nogs.h5','w')
h5_file1 = h5py.File(f'../data/cluster1_nogs.h5','w')
h5_file2 = h5py.File(f'../data/cluster2_nogs.h5','w')
h5_file3 = h5py.File(f'../data/cluster3_nogs.h5','w')
for sub,sub_fcsnogs,sub_fc in zip(Val_subjects,test_fcs_nogs,test_fcs):
    sub_fc_nogs = np.vstack(sub_fcsnogs)
    sub_fc = np.vstack(sub_fc)
    sub_fc = np.nan_to_num(sub_fc)
    sub_fc_z = stats.zscore(sub_fc,axis=1)
    sub_fc_scaled = scaler.transform(sub_fc_z)
    sub_fc_pcs = pca.transform(sub_fc_scaled)
    sub_labels = final_kmeans.predict(sub_fc_pcs)
    if (sub_labels==0).sum() != 0:
        sub_fc_0 = sub_fc_nogs[sub_labels==0].mean(axis=0)
        h5_file0[sub] = sub_fc_0
    if (sub_labels==1).sum() != 0:
        sub_fc_1 = sub_fc_nogs[sub_labels==1].mean(axis=0)
        h5_file1[sub] = sub_fc_1
    if (sub_labels==2).sum() != 0:
        sub_fc_2 = sub_fc_nogs[sub_labels==2].mean(axis=0)
        h5_file2[sub] = sub_fc_2
    if (sub_labels==3).sum() != 0:
        sub_fc_3 = sub_fc_nogs[sub_labels==3].mean(axis=0)
        h5_file3[sub] = sub_fc_3
h5_file0.close()
h5_file1.close()
h5_file2.close()
h5_file3.close()
