import sys
sys.path.append('/data100/home/ghost/HCP_result/Short/FC/krr')
from hcp_krr_cov_prepare import prepare

time_windows = [50,100,200,300,400,600,800,1200] # 
rng = 100

with open('/data100/home/ghost/HCP_result/Short/FC/krr/predy') as f:
    predy = f.read().split('\n')

tasks = [
    'ses-1/task-Rest_run-1_preprocess-icafix_nogs_nofilter',
    'ses-1/task-Rest_run-2_preprocess-icafix_nogs_nofilter',
    'ses-2/task-Rest_run-1_preprocess-icafix_nogs_nofilter',
    'ses-2/task-Rest_run-2_preprocess-icafix_nogs_nofilter',
]

save_path = '/data100/home/ghost/HCP_result/Short/FC/result_v1'
for task in tasks:
    for time_window in time_windows:
       for pred in predy:
           prepare(time_window,task,save_path,rng,pred)