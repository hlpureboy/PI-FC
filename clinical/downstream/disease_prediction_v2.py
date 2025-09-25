import sys
sys.path.append("./")
from downstream import load_XY,run_downstream
from infer import Inferv2
import argparse
import os
import pandas as pd 
import numpy as np
args = argparse.ArgumentParser()
args.add_argument('--dataset', type=str, default='adni', help='dataset name')
args.add_argument('--inner_fold', type=int, default=5, help='inner fold number')
args.add_argument('--outer_fold', type=int, default=5, help='outer fold number')
args.add_argument('--save_path', type=str, default='/data100/home/ghost/Project/downstream_scripts/py_scripts/save_model', help='save path')
args.add_argument('--seeds', type=int, default=10, help='random seed')

parser = args.parse_args()

pretrian_dataset_names = ['hcp','hcpd','ukb','hbn','gsp','chcp','hcpep']

if __name__ == '__main__':
    # 1. load data
    dataset = parser.dataset
    inner_fold = parser.inner_fold
    outer_fold = parser.outer_fold
    save_path = parser.save_path
    seeds = parser.seeds

    # 2. load data
    X,Y,sites,covs_values,subjects,run_obj = load_XY(dataset,inner_fold,outer_fold)
    ######################################
    for pretrian_dataset_name in pretrian_dataset_names:
        infer_model = Inferv2(pretrian_dataset_name)
        features,age,gender,predy,rebuild = infer_model.infer(X)
        pretrain_save_path = os.path.join(save_path,pretrian_dataset_name)
        if not os.path.exists(pretrain_save_path):
            os.makedirs(pretrain_save_path)
        print(features[0])
        df = pd.DataFrame()
        df['Age'] = age.ravel()
        df['Gender'] = gender.ravel()
        df['subject'] = subjects.ravel()
        
        pretrain_save_path_pred = os.path.join(pretrain_save_path,'pred')
        if not os.path.exists(pretrain_save_path_pred):
            os.makedirs(pretrain_save_path_pred)
        
        df.to_csv(os.path.join(pretrain_save_path_pred,f'{dataset}_basic.csv'),index=False)
        np.save(os.path.join(pretrain_save_path_pred,f'{dataset}_rebuild.npy'),rebuild)
        np.save(os.path.join(pretrain_save_path_pred,f'{dataset}_predy.npy'),predy)
        run_downstream(dataset,features,Y,sites,covs_values,subjects,run_obj,seeds=seeds,save_path=pretrain_save_path)
    
