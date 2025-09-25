import numpy as np 
from glob import glob
import os
from tqdm import tqdm
from nilearn.signal import clean
import random
import h5py
import warnings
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
    select_time_series = time_series[start_point:end_point]
    select_time_series_clean = clean(select_time_series, detrend=True,standardize='zscore',confounds=np.mean(select_time_series,axis=1))
    return corr2_coeff(select_time_series_clean, select_time_series_clean)[np.triu_indices(select_time_series_clean.shape[1], k=1)]



class UKB:
    def __init__(self,static_fc_path,time_series_path,subjects,short_time_windows,long_time_windows,task_filter=None):
        self.static_fc_path = static_fc_path
        self.time_series_path = time_series_path
        self.subjects = subjects
        self.subject_index = list(range(len(subjects)))
        self.short_time_windows = short_time_windows
        self.long_time_windows = long_time_windows
        self.init_map()
    def init_map(self):
        self.static_fcs = []
        h5f = h5py.File(os.path.join(self.static_fc_path), 'r')
        for i in tqdm(self.subject_index, desc='UKB loading static fcs'):
            static_fc = h5f[self.subjects[i]+'.npy'][:]
            self.static_fcs.append(static_fc)
        h5f.close()
        self.static_fcs = np.vstack(self.static_fcs)
        self.static_fcs = np.nan_to_num(self.static_fcs)
        #self.static_map = corr2_coeff(self.static_fcs.T, self.static_fcs.T)
    def get_static_fc(self,subjects):
        select_index = [self.subjects.index(subject) for subject in subjects]
        select_static_fcs = self.static_fcs[select_index]
        return select_static_fcs
    def get_static_map(self,subjects):
        select_index = [self.subjects.index(subject) for subject in subjects]
        select_static_map = self.static_map[select_index][:,select_index]
        return select_static_map
    def get_short_fc(self,subjects,views):
        select_index = [self.subjects.index(subject) for subject in subjects]
        short_fcs = []
        for i in select_index:
            short_fc = select_time_window_fc(os.path.join(self.time_series_path, self.subjects[i] + '.npy'), self.short_time_windows)
            short_fcs.append(short_fc)
        short_fcs = np.vstack(short_fcs)
        return short_fcs
    def get_long_fc(self,subjects,views):
        select_index = [self.subjects.index(subject) for subject in subjects]
        long_fcs = []
        for i in select_index:
            long_fc = select_time_window_fc(os.path.join(self.time_series_path, self.subjects[i] + '.npy'), self.long_time_windows)
            long_fcs.append(long_fc)
        long_fcs = np.vstack(long_fcs)
        return long_fcs
    def get_select_runs(self,subjects,same_run=False):
        return None,None

if __name__ == '__main__':
    static_fc_path = '/data100/home/ghost/Project/UKbiobank/UKB_FC/UKB_FC_gs.h5'
    time_seies_path = '/localdata/data/dataset/UKBDataSet/timeseries/ica_2.0'
    subjects = [ os.path.basename(x).split('.')[0] for x in glob(os.path.join(time_seies_path, '*.npy'))][:1000]
    short_time_windows = [100,200]
    long_time_windows = [400,500]
    ukb = UKB(static_fc_path,time_seies_path,subjects,short_time_windows,long_time_windows)
    print(ukb.get_static_fc(subjects).shape)
    print(ukb.get_static_map(subjects).shape)
    print(ukb.get_short_fc(subjects).shape)
    print(ukb.get_long_fc(subjects).shape)
    