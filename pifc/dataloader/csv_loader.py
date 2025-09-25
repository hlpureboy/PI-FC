import pandas as pd 
import numpy as np
import os
from functools import wraps

def merge_with_subjects(func):
    @wraps(func)
    def wrapper(*args, subjects=None, **kwargs):
        df = func(*args, **kwargs)
        if subjects is not None:
            subjects_df = pd.DataFrame({'subject': subjects})
            df = subjects_df.merge(df)
        return df
    return wrapper

@merge_with_subjects
def camcan_csv_loader():
    camcan_path = "/localdata/user_data/ghost/Project/contrastive_models/benchmark/CAMCAN/participant.csv"
    camcan_df = pd.read_csv(camcan_path)
    camcan_df.rename(columns={'Subject':'subject'},inplace=True)
    select_df = camcan_df[['subject','Gender','age']]
    select_df.rename(columns={'age':'Age'},inplace=True)
    # drop nan 
    select_df.dropna(inplace=True)
    return select_df


@merge_with_subjects
def hbn_csv_loader():
    # AL let me add new behavioral data, fuck!
    new_cols = ["WIAT,WIAT_LC_Stnd", "WIAT,WIAT_MP_Stnd", "WIAT,WIAT_Num_Stnd", "WIAT,WIAT_Pseudo_Stnd", 
        "WIAT,WIAT_RC_Stnd", "WIAT,WIAT_Spell_Stnd", "WIAT,WIAT_Word_Stnd", "SCARED_SR,SCARED_SR_Total", 
        "SWAN,SWAN_Total", "ASSQ,ASSQ_Total", "SCQ,SCQ_Total", "SRS,SRS_Total", 
        "RBS,RBS_Total", "ARI_S,ARI_S_Total_Score", "CBCL,CBCL_Total", "CIS_SR,CIS_SR_Total", 
        "MFQ_SR,MFQ_SR_Total", "WHODAS_SR,WHODAS_SR_Score", "ICU_SR,ICU_SR_Total"]
    
    df = pd.read_csv("/data100/home/ghost/Project/pretrain_mode2/dataloader/csv/hbn.csv")
    df = df.drop_duplicates(subset='EID', keep='first')
    new_df = pd.DataFrame()
    new_df['subject'] = df['EID']
    new_df['Age'] = df['Age']
    sex = np.ones(df.shape[0])
    sex[df['Sex']==1] = 0
    new_df['Gender'] = sex
    new_df['EHQ_Total'] = df['EHQ_Total']
    new_df[new_cols] = df[new_cols]
    print(new_df.shape)
    return new_df
@merge_with_subjects
def gsp_csv_loader():
    return pd.read_csv("/data100/home/ghost/Project/pretrain_mode2/dataloader/csv/GSP_selected.csv")

@merge_with_subjects
def hcp_csv_loader():
    df = pd.read_csv("/data100/home/ghost/Project/pretrain_mode2/dataloader/csv/hcp_selected.csv")
    df['subject'] = df['subject'].astype(str)
    return df
@merge_with_subjects
def hcpd_csv_loader():
    return pd.read_csv("/data100/home/ghost/Project/pretrain_mode2/dataloader/csv/hcpd_selected.csv")

@merge_with_subjects
def ukb_csv_loader():
    eid = pd.read_csv('/data100/home/ghost/Project/pretrain_mode2/ukb_csvs/eid.csv')
    phe = pd.read_csv('/data100/home/ghost/Project/pretrain_mode2/ukb_csvs/Individual phenotypes.csv')
    
    
    labels = [
    "Happiness-0.0",
    "Body mass index (BMI)-0.0",
    "Sleep duration-0.0",
    "Sleeplessness / insomnia-0.0",
    "Current tobacco smoking-0.0",
    "Alcohol intake frequency.-0.0",
    "PHQ9_Total_score",
    "GAD7_Total_score", 
    "PHQ4_Total-0.0"
    ]
    
    df = pd.concat([eid,phe],axis=1)
    df.rename(columns={'eid':'subject','age-2.0':'Age','31-0.0':"Gender"},inplace=True)
    df['subject'] = df['subject'].astype(str)
    select_cols = df.columns.tolist()
    df1 = pd.read_csv('/data100/home/ghost/Project/pretrain_mode2/dataloader/csv/ukbb_bk_add.csv')
    df1['eid'] = df1['eid'].astype(int).astype(str)
    df = df.merge(df1, left_on='subject', right_on='eid', how='inner')
    df = df[select_cols+labels]
    
    return df

@merge_with_subjects
def chcp_csv_loader():
    df = pd.read_csv("/data100/home/ghost/Project/pretrain_mode2/dataloader/csv/CHCP.csv")
    new_df = pd.DataFrame()
    new_df['subject'] = df['Subject'].astype(str).map(lambda x: 'sub-'+x)
    new_gender = []
    for gender in df['Gender'].tolist():
        if gender=='Female':
            new_gender.append(0)
        else:
            new_gender.append(1)
    new_df['Gender'] = new_gender
    new_df['Age'] = [ int(i)  for i in df['Age_in_Yrs'].tolist()]
    
    select_cols = [
    "Emotion_Task_Face_Acc",
    "Emotion_Task_Face_RT",
    "Emotion_Task_Shape_Acc",
    "Emotion_Task_Shape_RT",
    "Language_Task_Math_Acc",
    "Language_Task_Story_Acc",
    "WM_Task_0bk_Acc",
    "WM_Task_0bk_RT",
    "WM_Task_2bk_Acc",
    "WM_Task_2bk_RT",
    "Relational_Task_Match_Acc",
    "Relational_Task_Match_RT",
    "Relational_Task_Rel_Acc",
    "Relational_Task_Rel_RT",
    "Social_Task_TOM_Perc_TOM",
    "Social_Task_TOM_RT_TOM",
    "Social_Task_Random_Perc_Random",
    "Social_Task_Random_RT_Random",
    "Gambling_Task_Reward_RT",
    "Gambling_Task_Punish_RT"
    ]
    new_df[select_cols] = df[select_cols]
    return new_df
    
    
@merge_with_subjects
def hcpep_csv_loader():
    df = pd.read_csv('/localdata/user_data/ghost/share_ghost/Project/predictors_stable/predictors/predictor/csv/hcp_ep.csv')
    subjects = df['Subject'].tolist()
    df2 = pd.read_csv('/localdata/data/dataset/HCPEP11AllData/behavior/cogcomp01.txt',sep='\t').iloc[1:,:]
    df2 = pd.DataFrame({"src_subject_id":[i.split('_')[0] for i in subjects]}).merge(df2,how='left',on='src_subject_id')
    df['src_subject_id'] = df['src_subject_id'].astype(str)
    df = df[['src_subject_id','label','Subject']].merge(df2)
    # drop src_subject_id 
    df.drop(columns=['src_subject_id','interview_language','comments1','comments2','comments3','comments4','collection_title','subjectkey','interview_date',
                 'collection_id','cogcomp01_id','dataset_id'])
    new_gender = []
    for gender in df['sex'].tolist():
        if gender =='F':
            new_gender.append(0)
        else:
            new_gender.append(1)
    def convert_age(x):
        if pd.isna(x):
            return np.nan
        else:
            return int(x) / 12
    new_age =  df['interview_age'].apply(convert_age)
    new_df = pd.DataFrame()
    new_df['subject'] = df['Subject'].astype(str)
    new_df['Gender'] = new_gender
    new_df['Age'] = new_age
    select_cols = [
        'label',
        'nih_fluidcogcomp_unadjusted',
        'nih_fluidcogcomp_np',
        'nih_crycogcomp_unadjusted',
        'nih_crystalcogcomp_np',
        'nih_eccogcomp_unadjusted',
        'nih_earlychildcogcomp_np',
        'nih_totalcogcomp_unadjusted',
        'nih_totalcogcomp_np'
    ]
    new_df[select_cols] = df[select_cols]
    
    for column in select_cols:
        new_df[column] = pd.to_numeric(new_df[column], errors='coerce')
    # drop nan in Age 
    new_df.dropna(subset=['Age'], inplace=True)
    return new_df

