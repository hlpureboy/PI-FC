import h5py
import seaborn as sns
import pandas as pd 

import numpy as np
import pandas as pd
import json

hcp_df = pd.read_csv('/data100/home/ghost/HCP_result/Long/CrossTask/krr/hcp.csv')

cluster1subjects = []
cluster2subjects = []
cluster3subjects = []
cluster4subjects = []

with h5py.File('../data/cluster0.h5','r') as f:
    cluster1subjects = list(f.keys())
with h5py.File('../data/cluster1.h5','r') as f:
    cluster2subjects = list(f.keys())
with h5py.File('../data/cluster2.h5','r') as f:
    cluster3subjects = list(f.keys())
with h5py.File('../data/cluster3.h5','r') as f:
    cluster4subjects = list(f.keys())

summary_subjects = set(cluster1subjects) & set(cluster2subjects) & set(cluster3subjects) & set(cluster4subjects)



hcp_df = hcp_df[hcp_df.Subject.isin([int(i) for i in summary_subjects])]

def la_get_family_kfolds(group, n_splits, seed=1):
    
    family_id = 'Family_ID'
    data = pd.DataFrame({'index': range(len(group)), 'Family_ID': group})
    cvs = []
    unique_families = data[family_id].unique()
    np.random.seed(seed)
    np.random.shuffle(unique_families)
    
    folds = [[] for _ in range(n_splits)]
    for i, family in enumerate(unique_families):
        folds[i % n_splits].extend([data.index.tolist().index(s) for s in data[data[family_id] == family].index.tolist()])

    for i in range(n_splits):
        cvs.append([])  
        cvs[i].append(list(set(list(np.concatenate(folds))) - set(folds[i])))
        cvs[i].append(folds[i])
    return cvs

Family_ID = hcp_df['Family_ID'].values


n_splits = 5
for seed in range(100):
    cvs = la_get_family_kfolds(Family_ID, n_splits, seed=seed)
    d = {}
    for i in range(n_splits):
        dd = {}
        dd['train_subjects'] = hcp_df[hcp_df['Family_ID'].isin(Family_ID[cvs[i][0]])].Subject.values.astype('str').tolist()
        dd['test_subjects'] = hcp_df[hcp_df['Family_ID'].isin(Family_ID[cvs[i][1]])].Subject.values.astype('str').tolist()
        train_family_id = hcp_df['Family_ID'].values[cvs[i][0]]
        train_val_csvs = la_get_family_kfolds(train_family_id, 5, seed=seed)
        ddd = {}
        for index,(train_indexm, val_index) in enumerate(train_val_csvs):
            ddd['train_subjects_{}'.format(index)] = hcp_df[hcp_df['Family_ID'].isin(train_family_id[train_indexm])].Subject.values.astype('str').tolist()
            ddd['val_subjects_{}'.format(index)] = hcp_df[hcp_df['Family_ID'].isin(train_family_id[val_index])].Subject.values.astype('str').tolist()
            #print(set(d['train_subjects_{}_{}'.format(i,index)]) & set(d['val_subjects_{}_{}'.format(i,index)]))
        dd['inner_split'] = ddd
        d['outer_split_{}'.format(i)] = dd
    
    with open('../data/split_seed_{}.json'.format(seed), 'w') as f:
        json.dump(d, f)
        print('Save split_seed_{}.json'.format(seed))
