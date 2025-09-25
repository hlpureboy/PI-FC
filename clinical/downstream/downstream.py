import sys
sys.path.append('/share/user_data/ghost/Project/predictors_stable/predictors')
from predictor.base import outloop,inner_loop
from predictor.prepare import prepare_hcp_ep_X_y,prepare_abide_v1_X_y
from predictor.params import Parmas
from predictor.models import CorrRidge
from predictor.metrics import yeo_regress_metric,classification_metric
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
# LabelEncoder
from sklearn.preprocessing import LabelEncoder
import os
from glob import glob
import numpy as np
import h5py
from tqdm.auto import tqdm
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold,LeaveOneGroupOut 
import pandas as pd
from glob import glob

from nilearn.signal import clean
from sklearn.svm import SVC
import pickle
"""
通用任务的pipeline 
"""
def new_clean(ts):
    return clean(ts, detrend=True,standardize='zscore',confounds=np.mean(ts,axis=1))


class Downstream:
    def __init__(self,outer_fold,inner_fold,njobs = -1):
        self.outer_fold = outer_fold
        self.inner_fold = inner_fold
        self.njobs = njobs
        
    
    def create_class_model(self,model_name, params = None,random_state = None):
        if model_name is None:
            self.classifier = Pipeline([
                ('scaler',StandardScaler()),
                ('model',LogisticRegression(random_state=random_state))
            ])
        else:
            self.classifier = Pipeline([
                ('scaler',StandardScaler()),
                ('model',model_name())
            ])
        if params is None:
            self.classifier_params = Parmas['LogisticRegression']
        else:
            self.classifier_params = params

    def create_regression_model(self,model_name, params = None):
        if model_name is None:
            self.regressor = Pipeline([
                ('scaler',StandardScaler()),
                ('model',CorrRidge())
            ])
        else:
            self.regressor = Pipeline([
                ('scaler',StandardScaler()),
                ('model',model_name())
            ])
        if params is None:
            self.regressor_params = Parmas['CorrRidge']
        
    def fit(self,subjects,X,covX,regress_conv, Y, group,model,model_params,scoring,dependet_site,la_split=False,random_state = None):
        return outloop(subjects,X,covX,regress_conv,Y,group,self.outer_fold,self.inner_fold,model,model_params,scoring,random_state,self.njobs,dependet_site,la_split)
    def classification(self,subjects,X,covX,regress_conv, Y, group,scoring,dependet_site,la_split=False,model_name = None,model_params = None,random_state = None):
        self.create_class_model(model_name,model_params,random_state)
        result = self.fit(subjects,X,covX,regress_conv,Y,group,self.classifier,self.classifier_params,scoring,dependet_site,la_split,random_state)
        ress = []
        for res_result in result:
            res_dict = classification_metric(res_result['predict_test_y'],res_result['test_y'])
            if dependet_site:
                res_dict['site'] = np.unique(res_result['test_site'])[0]
            ress.append(res_dict)
        return pd.DataFrame(ress),result
            
    def regression(self,subjects,X,covX,regress_conv, Y, group,scoring,dependet_site,la_split=False,model_name = None,model_params = None,random_state = None):
        self.create_regression_model(model_name,model_params)
        result = self.fit(subjects,X,covX,regress_conv,Y,group,self.regressor,self.regressor_params,scoring,dependet_site,la_split,random_state)
        return result 



class ABIDE(Downstream):
    def __init__(self,outer_fold,inner_fold,njobs = -1):
        super().__init__(outer_fold,inner_fold,njobs)

    def init_h5_path(self,h5_path):
        ts_path = '/localdata/user_data/ghost/Project/lae/publish/timeseries/abide/roi271'
        files = glob(os.path.join(ts_path,'*.npy'))
        df = pd.read_csv("/localdata/user_data/ghost/Project/predictors/predictor/csv/abide_v1.csv")
        triu_index = np.triu_indices(271,k=1)
        h5_file = h5py.File(f"./{h5_path}",'w')
        for subject,file in tqdm(zip(df.Subject.values,df.FILE_ID.values)):
            ts = np.load(os.path.join(ts_path,file+'_func_preproc.npy'))
            fc = np.corrcoef(ts.T)
            h5_file[str(subject)] = fc[triu_index[0],triu_index[1]]
        h5_file.close()
    def prepare_data(self,h5_path,labels,covs=[],subjects=None,infer_func = None):
        if not os.path.exists(h5_path):
            self.init_h5_path(h5_path)
        X,Y,sites,covs_values,subjects = prepare_abide_v1_X_y(h5_path,labels,covs,subjects)
        if infer_func is not None:
            X = infer_func(X)[0]
        sites = np.hstack([site[0] for site in sites])
        Y = Y.ravel()
        return X,Y,sites,covs_values,subjects







class HCPEP(Downstream):
    def __init__(self,outer_fold,inner_fold,njobs = -1):
        super().__init__(outer_fold,inner_fold,njobs)
    def init_h5_path(self,h5_path):
        def load_ts(subject_id,run_idx):
            base_path ='/localdata/user_data/ghost/Project/hcp_ep_process/hcpep/timeseries/roi_271_gs'
            runs  = [   'ses-1/run-1.npy',
                        'ses-1/run-2.npy',
                        'ses-2/run-1.npy',
                        'ses-2/run-2.npy',
                    ]
                    
            subject_id = str(subject_id)
            ts = np.load(os.path.join(base_path,str(subject_id),runs[run_idx]))
            return ts
        subjects = os.listdir('/localdata/user_data/ghost/Project/hcp_ep_process/hcpep/timeseries/roi_271_gs')
        triu_index = np.triu_indices(271,k=1)
        h5_file = h5py.File(f"{h5_path}",'w')
        for subject in tqdm(subjects):
            fc = []
            for run_idx in range(4):
                ts = load_ts(subject,run_idx)
                fc.append(np.corrcoef(ts.T)[triu_index[0],triu_index[1]])
            fc = np.vstack(fc)
            h5_file[str(subject)] = fc
        h5_file.close()
        return subjects
    def prepare_data(self,h5_path,labels,covs=[],subjects=None,infer_func = None):
        if not os.path.exists(h5_path):
            self.init_h5_path(h5_path)
        X,Y,blood,covs_values,subjects = prepare_hcp_ep_X_y(h5_path,labels,covs)
        if infer_func is not None:
            X,_,__ = infer_func(X)
        Y = Y.ravel()
        subjects = np.hstack([subject[0] for subject in subjects])
        return X,Y,blood,covs_values,subjects


    
        
class SRPBS(Downstream):
    def prepare_data(self,h5_path,labels,covs=[],subjects=None,infer_func = None,site=None):
        df = pd.read_csv("/data100/home/ghost/Project/pifc_framework/downstream_pipeline/SRPBS/prepare/ghost_mdd.csv")
        if site is not None:
            if isinstance(site,str):
                site = [site]
            df = df[df['site'].isin(site)]
        if covs != []:
            df = df[['participant_id','site']+labels+covs]
        else:
            df = df[['participant_id','site']+labels]
        df = df.dropna()
        df = df.reset_index(drop=True)
        subjects = df['participant_id'].values.tolist()
        if not os.path.exists(h5_path):
            self.init_h5_path(h5_path,subjects,df)
        h5_file = h5py.File(h5_path,'r')
        X = []
        for subject in tqdm(subjects):
            X.append(h5_file[str(subject)][:])
        X = np.array(X)
        Y = df[labels].values.ravel()
        if covs != []:
            covs_values = df[covs].values
        else:
            covs_values = None
        if infer_func is not None:
            X,_,__ = infer_func(X)
        subjects = np.hstack([subject for subject in subjects])
        sites = np.hstack([site for site in df['site']])
        return X,Y,sites,covs_values,subjects
    def init_h5_path(self,h5_path,subjects,df):
        
        def load_fc(sub):
            save_path = '/share/data/dataset/ghost_SRPBS/MDD_timeseries'
            ts = np.load(os.path.join(save_path,sub+'.npy'))
            fc = np.corrcoef(ts[:,:].T)[np.triu_indices(271,1)]
            fc = np.nan_to_num(fc)
            # if all is zero or nan
            if np.sum(fc) == 0:
                print(sub)
            return fc
        h5_file = h5py.File(f"{h5_path}",'w')
        for subject in tqdm(subjects):
            h5_file[subject] = load_fc(subject)
        h5_file.close()
        return subjects
    
    
class GAD(Downstream):
    def init_h5_path(self,h5path1,h5path2):
        subs = os.listdir('/share/data/dataset/henan_new/timeseries/GAD/patients')
        h5file = h5py.File(h5path1, 'w')
        for sub in tqdm(subs):
            fcs = []
            for ts in glob(os.path.join('/share/data/dataset/henan_new/timeseries/GAD/patients',sub,'*_gs.npy')):
                ts = np.load(ts)
                fc = np.corrcoef(ts.T)[np.triu_indices(271, k=1)]
                fcs.append(fc)
            fcs = np.vstack(fcs)
            h5file[sub] = np.mean(fcs,axis=0)
        h5file.close()
        subs = os.listdir('/share/data/dataset/henan_new/timeseries/GAD/control')
        h5file = h5py.File(h5path2, 'w')
        for sub in tqdm(subs):
            fcs = []
            for ts in glob(os.path.join('/share/data/dataset/henan_new/timeseries/GAD/control',sub,'*_gs.npy')):
                ts = np.load(ts)
                fc = np.corrcoef(ts.T)[np.triu_indices(271, k=1)]
                fcs.append(fc)
            fcs = np.vstack(fcs)
            h5file[sub] = np.mean(fcs,axis=0)
        h5file.close()
    def prepare_data(self,h5_path1,h5_path2,labels=None,covs=None,subjects=None,infer_func = None,select_cases=[]):
        if not os.path.exists(h5_path1):
            self.init_h5_path(h5_path1,h5_path2)
        X = []
        Y = []
        subjects = []
        h5file = h5py.File(h5_path1, 'r')
        for sub in h5file.keys():
            X.append(h5file[sub][:])
            Y.append(1)
            subjects.append('p'+sub)
        h5file.close()
        h5file = h5py.File(h5_path2, 'r')
        for sub in h5file.keys():
            X.append(h5file[sub][:])
            Y.append(0)
            subjects.append('c'+sub)
        h5file.close()
        X = np.vstack(X)
        Y = np.array(Y)
        subjects = np.array(subjects)
        print(f'X:{X.shape} Y:{Y.shape}')
        return X,Y,None,None,subjects





svc_params =  {"model__kernel":["linear","rbf"],"model__C":[0.00001,0.0001,0.001,0.01,0.1,1,10,100,1000,10000],"model__gamma":["auto","scale"]}


def load_XY(dataset_name,inner_fold=1,out_fold=1,**kwargs):
    
    if dataset_name =='hcp_ep' and kwargs.get('run_index'):
        hcpep = HCPEP(inner_fold,out_fold,-1)
        X,Y,site_id,covs_values,subjects = hcpep.prepare_data(h5_path='./hcpep.h5',labels=['phenotype'],covs=['interview_age','sex'],infer_func=None)
        X = X.reshape(X.shape[0],4,-1)
        X = X[:,kwargs['run_index'],:]
        return X,Y,site_id,covs_values,subjects,hcpep
    
    if dataset_name =='abide':
        abide = ABIDE(inner_fold,out_fold,-1)
        X,Y,site_id,covs_values,subjects = abide.prepare_data(h5_path='./abide_v1.h5',labels=['label'],covs=['SEX','AGE_AT_SCAN'])
        return X,Y,site_id,covs_values,subjects,abide
    
    if dataset_name =='srpbs':
        srpbs = SRPBS(inner_fold,out_fold,-1)
        X,Y,site_id,covs_values,subjects = srpbs.prepare_data(h5_path='./srpbs_mdd.h5',labels=['diag'],covs=[],infer_func=None)
        return X,Y,site_id,covs_values,subjects,srpbs
    if dataset_name =='gad':
        gad = GAD(inner_fold,out_fold,-1)
        X,Y,sites,covs_values,subjects = gad.prepare_data('./GAD_patients.h5','./GAD_control.h5',['label'],[],None,None)
        return X,Y,sites,covs_values,subjects,gad
    
def run_downstream(dataset_name,X,Y,sites,covs_values,subjects,run_obj,seeds=10,save_path='./'):
    dataset_save_path = os.path.join(save_path,dataset_name)
    os.makedirs(dataset_save_path,exist_ok=True)
    
    for i in range(seeds):
        datset_seed_path = os.path.join(dataset_save_path,f'seed_{i}')
        if not os.path.exists(datset_seed_path):
            os.makedirs(datset_seed_path,exist_ok=True)
        else:
            print(f'{datset_seed_path} exist')
            continue
        if dataset_name in ['abide','srpbs']:
            log_result,log_result_dict = run_obj.classification(subjects,X,None,regress_conv=False,Y=Y,group=sites,scoring='accuracy'
                                                        ,dependet_site=True,la_split=False,model_name=None,model_params=None,random_state=i)
            svm_result,svm_result_dict = run_obj.classification(subjects,X,None,regress_conv=False,Y=Y,group=sites,scoring='accuracy'
                                                    ,dependet_site=True,la_split=False,model_name=SVC,model_params=svc_params,random_state=i)
            log_result['model'] = 'logistic_regression'
            svm_result['model'] = 'svm'
            log_result['seed'] = i
            svm_result['seed'] = i
            result = pd.concat([log_result,svm_result])
            result.to_csv(os.path.join(datset_seed_path,'result.csv'),index=False)
            with open(os.path.join(datset_seed_path,'log_result.pkl'),'wb') as f:
                pickle.dump(log_result_dict,f)
            with open(os.path.join(datset_seed_path,'svm_result.pkl'),'wb') as f:
                pickle.dump(svm_result_dict,f)
        else:
            log_result,log_result_dict = run_obj.classification(subjects,X,None,regress_conv=False,Y=Y,group=None,scoring='accuracy'
                                                     ,dependet_site=False,la_split=False,model_name=None,model_params=None,random_state=i)
            
            svm_result,svm_result_dict = run_obj.classification(subjects,X,None,regress_conv=False,Y=Y,group=None,scoring='accuracy'
                                                    ,dependet_site=False,la_split=False,model_name=SVC,model_params=svc_params,random_state=i)
            log_result['model'] = 'logistic_regression'
            svm_result['model'] = 'svm'
            log_result['seed'] = i
            svm_result['seed'] = i
            result = pd.concat([log_result,svm_result])
            result.to_csv(os.path.join(datset_seed_path,'result.csv'),index=False)
            with open(os.path.join(datset_seed_path,'log_result.pkl'),'wb') as f:
                pickle.dump(log_result_dict,f)
            with open(os.path.join(datset_seed_path,'svm_result.pkl'),'wb') as f:
                pickle.dump(svm_result_dict,f)

