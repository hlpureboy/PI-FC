import numpy as np
import pandas as pd 
import os
import h5py
from scipy.io import matlab
from nilearn.signal import clean as clean_signal

with open('test_495_random.txt','r') as f:
    Val_subjects = f.read().split('\n')
    
def random_short_fc(ts,time_window,clean=True):
    # 判断窗口和时间序列的长度的关系
    if ts.shape[0]-time_window<=0:
        start = 0
    else:
        start = np.random.randint(0,ts.shape[0]-time_window)
    end = start + time_window
    select_ts = ts[start:end]
    mean_gs = np.mean(select_ts,axis=1).reshape(-1,1)
    if clean:
        select_ts = clean_signal(select_ts,detrend=False,standardize="zscore",confounds=mean_gs)
    else:
        # 对信号进行标准化
        select_ts = (select_ts - select_ts.mean(axis=0))/select_ts.std(axis=0,ddof=1)
    
    fc = np.corrcoef(select_ts.T)
    return fc[np.triu_indices(fc.shape[0],k=1)]

def prepare_fc(ts_path,time_window,subjects,task_name,clean=True):
    use_subjects = []
    features = []
    for subject in subjects:
        if not os.path.exists(os.path.join(ts_path,subject,task_name+'.npy')):
            continue
        ts = np.load(os.path.join(ts_path,subject,task_name+'.npy'))
        fc = random_short_fc(ts,time_window,clean)
        features.append(fc)
        use_subjects.append(subject)
    return np.array(features),use_subjects

def prepare_csv(subjects):
    df = pd.read_csv('/data100/home/ghost/HCP_result/Short/FC/krr/hcp.csv')
    df['Subject'] = df['Subject'].astype(str)
    subject_df = pd.DataFrame({'Subject':subjects})
    df = pd.merge(subject_df,df,on='Subject',how='inner')
    df['Family_ID'] = df['Mother_ID_x']+df['Father_ID_x']
    return df

def prepare(time_window,task_name,output_path,rng,pred_name):
    task_save_path = os.path.join(output_path,task_name,'time_window_'+str(time_window))
    if not os.path.exists(task_save_path):
        os.makedirs(task_save_path)
    #if not os.path.exists(os.path.join(task_save_path,'features.mat')):
    ts_path = '/data100/home/ghost/ghost_hcp/time_series/'
    features,subjects = prepare_fc(ts_path,time_window,Val_subjects,task_name)
    df = prepare_csv(subjects)
    matlab.savemat(os.path.join(task_save_path,'features.mat'),{'feature_mat':features})
    df.to_csv(os.path.join(task_save_path,'hcp.csv'),index=False)
    with open(os.path.join(task_save_path,'subjects.txt'),'w') as f:
        f.write('\n'.join(subjects))

    yeo_path = '/localdata/user_data/ghost/CBIG'
    cmd = 'matlab -nodisplay -nodesktop -r "addpath(\'/data100/home/ghost/HCP_result/Short/FC/krr\'); '
    fun_str = 'hcp_krr_gender(\'{CBIG_CODE_DIR}\', \'{subject_list}\', \'{phe_csv}\', \'{feature_file}\', \'{rngs}\', \'{phe}\', \'{output_dir}\')'.format(
        CBIG_CODE_DIR=yeo_path,
        subject_list=os.path.join(task_save_path,'subjects.txt'),
        phe_csv=os.path.join(task_save_path,'hcp.csv'),
        feature_file=os.path.join(task_save_path,'features.mat'),
        rngs=rng,
        phe=pred_name,
        output_dir=task_save_path
    )
    cmd = cmd + fun_str + '; exit;"'
    os.system(cmd)

if __name__ == '__main__':
    prepare(
        50,
        'ses-1/task-Rest_run-1_preprocess-icafix_gs_nofilter',
        '/data100/home/ghost/HCP_result/Short/FC/result',
        1,
        'Age_in_Yrs'
    )