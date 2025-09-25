import numpy as np 
from glob import glob
import os
from tqdm import tqdm
from nilearn.signal import clean
import random
import h5py
import warnings
import pandas as pd

warnings.filterwarnings("ignore")

def corr2_coeff(A, B):
    A = A.T
    B = B.T
    # Rowwise mean of input arrays & subtract from input arrays themeselves
    A_mA = A - A.mean(1)[:, None]
    B_mB = B - B.mean(1)[:, None]

    # Sum of squares across rows
    ssA = (A_mA ** 2).sum(1)
    ssB = (B_mB ** 2).sum(1)

    # Finally get corr coeff
    return np.dot(A_mA, B_mB.T) / np.sqrt(np.dot(ssA[:, None], ssB[None]))


def select_time_window_fc(time_serie_path, time_windows):
    time_series = np.load(time_serie_path)
    select_time_window = random.choice(time_windows)
    time_length = time_series.shape[0]
    if time_length < select_time_window:
        start_point = 0
        end_point = time_length
    else:
        start_point = random.randint(0, time_length - select_time_window)
        end_point = start_point + select_time_window
    #print(start_point,end_point,time_length)
    select_time_series = time_series[start_point:end_point]
    select_time_series_clean = clean(select_time_series, detrend=True,standardize='zscore',confounds=np.mean(select_time_series,axis=1))
    return corr2_coeff(select_time_series_clean, select_time_series_clean)[np.triu_indices(select_time_series_clean.shape[1], k=1)]



class HCP:
    def __init__(self,static_fc_path,time_series_path,subjects,short_time_windows,long_time_windows,task_filter=None):
        self.static_fc_path = static_fc_path
        self.time_series_path = time_series_path
        self.subjects = subjects
        self.subject_index = list(range(len(subjects)))
        self.short_time_windows = short_time_windows
        self.long_time_windows = long_time_windows
        self.task_filter = task_filter
        self.init_map()
    def init_map(self):
        print("finding HCP GS files")
        self.static_fc_df = []
        for i in tqdm(self.subject_index, desc='HCP loading static fcs'):
            sub_files = glob(os.path.join(self.static_fc_path, self.subjects[i], '*/*_gs_nofilter.npy'))
            for sub_file in sub_files:
                ses = sub_file.split('/')[-2]
                task = os.path.basename(sub_file).split('_')[0]
                run = os.path.basename(sub_file).split('_')[1]
                
                if self.task_filter is not None and task not in self.task_filter:
                    continue
                    
                time_series = np.load(sub_file)
                sub_fc = corr2_coeff(time_series, time_series)[np.triu_indices(271,1)]
                self.static_fc_df.append({
                    'subject': self.subjects[i],
                    'session': ses,
                    'task': task,
                    'run': run,
                    'fc': sub_fc
                })
        self.static_fc_df = pd.DataFrame(self.static_fc_df)
        self.static_fcs = []
        for i in tqdm(self.subject_index, desc='HCP loading static fcs'):
            static_fc = self.static_fc_df[self.static_fc_df['subject'] == self.subjects[i]]['fc'].values
            static_fc = np.vstack(static_fc).mean(axis=0)
            self.static_fcs.append(static_fc)
        self.static_fcs = np.vstack(self.static_fcs)
        #self.static_map = corr2_coeff(self.static_fcs.T, self.static_fcs.T)
        
    def get_static_fc(self,subjects):
        select_index = [self.subjects.index(subject) for subject in subjects]
        select_static_fcs = self.static_fcs[select_index]
        return select_static_fcs
    def get_static_map(self,subjects):
        select_index = [self.subjects.index(subject) for subject in subjects]
        select_static_map = self.static_map[select_index][:,select_index]
        return select_static_map
    
    def get_select_runs(self,subjects,same_run=False):
        view1_runs = []
        view2_runs = []
        for subject in subjects:
            sub_df = self.static_fc_df[self.static_fc_df['subject'] == subject]
            
            if self.task_filter is not None:
                sub_df = sub_df[sub_df['task'].isin(self.task_filter)]
                
            task_ses_run = (sub_df['session'] +'/'+ sub_df['task'] +'_'+ sub_df['run']).tolist()
            new_task_ses_run = []
            for i in task_ses_run:
                if 'task-Rest' in i or 'task-Movie' in i:
                    new_task_ses_run.append(i+'_preprocess-icafix_nogs_nofilter.npy')
                else:
                    new_task_ses_run.append(i+'_preprocess-hcpbrant_gs_nofilter.npy')
            task_ses_run = new_task_ses_run
            random.shuffle(task_ses_run)
            if same_run:
                view1_runs.append(task_ses_run[0])
                view2_runs.append(task_ses_run[0])
            else:
                view1_runs.append(task_ses_run[0])
                if len(task_ses_run) == 1:
                    print('subject {} has only one run'.format(subject))
                    view2_runs.append(task_ses_run[0])
                else:
                    view2_runs.append(task_ses_run[1])
        return view1_runs, view2_runs
    def get_short_fc(self,subjects,runs):
        short_fcs = []
        if self.short_time_windows == [1200]:
            for i in range(len(subjects)):
                ses = runs[i].split('/')[0]
                task = runs[i].split('/')[1].split('_')[0]
                run = runs[i].split('/')[1].split('_')[1]
                short_fc = self.static_fc_df[(self.static_fc_df['subject'] == subjects[i]) & (self.static_fc_df['session'] == ses) & (self.static_fc_df['task'] == task) & (self.static_fc_df['run'] == run)]['fc'].values[0]
                short_fcs.append(short_fc)
            return short_fcs
        else:
            for i in range(len(subjects)):
                short_fc = select_time_window_fc(os.path.join(self.static_fc_path, subjects[i], runs[i]), self.short_time_windows)
                short_fcs.append(short_fc)
            return short_fcs
    def get_long_fc(self,subjects,runs):
        long_fcs = []
        if self.short_time_windows == [1200]:
            for i in range(len(subjects)):
                ses = runs[i].split('/')[0]
                task = runs[i].split('/')[1].split('_')[0]
                run = runs[i].split('/')[1].split('_')[1]
                long_fc = self.static_fc_df[(self.static_fc_df['subject'] == subjects[i]) & (self.static_fc_df['session'] == ses) & (self.static_fc_df['task'] == task) & (self.static_fc_df['run'] == run)]['fc'].values[0]
                long_fcs.append(long_fc)
            return long_fcs
        else:
            for i in range(len(subjects)):
                long_fc = select_time_window_fc(os.path.join(self.static_fc_path, subjects[i], runs[i]), self.long_time_windows)
                long_fcs.append(long_fc)
            return long_fcs
    
if __name__ == '__main__':
    hcpd_path = '/data100/home/ghost/ghost_hcp/time_series'
    subjects = os.listdir(hcpd_path)
    short_time_windows = [120, 180, 240]
    long_time_windows = [300, 360, 420]
    task_filter = ['task-Rest', 'task-Movie']
    hcpd = HCP(hcpd_path, hcpd_path, subjects, short_time_windows, long_time_windows, task_filter=task_filter)
    hcpd.init_map()
    subjects = random.sample(subjects, 500)
    print(hcpd.get_static_fc(subjects).shape)
    #print(hcpd.get_static_map(subjects).shape)
    view1_runs, view2_runs = hcpd.get_select_runs(subjects)
    print(hcpd.get_short_fc(subjects,view1_runs))
    print(hcpd.get_long_fc(subjects,view2_runs))