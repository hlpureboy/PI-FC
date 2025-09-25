function hcp_krr(CBIG_CODE_DIR, subject_list, phe_csv, feature_file, rngs, phe, output_dir)
    % copy from https://github.com/ThomasYeoLab/CBIG/blob/master/stable_projects/predict_phenotypes/He2022_MM/data_processing/step2_krr_filter/CBIG_MM_KRR_filter.m
    % ONLY for 2025 OHBM poster
    % Inputs:
    %   - CBIG_CODE_DIR
    %     Full path of the ThomasYeoLab/CBIG repository in your local place
    %     (https://github.com/ThomasYeoLab/CBIG).
    % 
    %   - subject_list
    %     Full path of subject list of UK Biobank dataset. It should be a txt
    %     file that contains #subject of line, while each line is the subject
    %     id of 1 subject.
    % 
    %   - phe_csv
    %     Full path of the phenotypes csv for UK Biobank dataset. It should contains the
    %     phenotypes of each subjects.
    %  
    %   - feature_file
    %     GMV files of UK Biobank dataset. It should be a mat file that contains
    % 
    %   - rngs
    %     Number (integer) of random number generator repeats of kernel ridge
    %     regression training, validation and testing split. It can be number or
    %     string.
    % 
    %   - phe
    %     phe (non-brain-imaging phenotypes) in UK Biobank dataset to perform the
    %     kernel ridge regression.
    % 
    %   - output_dir
    %     Full path of the output directory.
    % add kernel regression code to path
    addpath(genpath(fullfile(CBIG_CODE_DIR, 'utilities', 'matlab',...
        'predictive_models', 'KernelRidgeRegression')));
    addpath(genpath(fullfile(CBIG_CODE_DIR, 'utilities')));
    % generate setup file
    param = load(fullfile(CBIG_CODE_DIR, 'stable_projects', 'preprocessing',...
        'Li2019_GSR', 'examples', 'ref_output', 'KernelRidgeRegression',...
        'setup_file.mat'));
    
     % get output directory
     data_output_dir = fullfile(output_dir, ['output_phe_' phe]);
     if ~exist(data_output_dir, 'dir')
         mkdir(data_output_dir)
     end
    
    % get matrix of phenotype
    csv_files = {phe_csv};
    subject_header = 'Subject';
    y_names = {phe};
    y_types = cell(1, size(y_names, 2));
    y_types(:) = {'continuous'};
    outname = fullfile(data_output_dir, 'phe_measures.mat');
    delimiter = ',';
    y = CBIG_read_y_from_csv(csv_files, subject_header, y_names, y_types, ...
        subject_list, outname, delimiter);
    param.y = y;
    
    % add gender and age as covariates
    %cov_names = {'Gender', 'Age_in_Yrs'}; 
    %cov_types = {'categorical','continuous', };
    %param.covariates = CBIG_generate_covariates_from_csv(csv_files, 'Subject', cov_names, cov_types, subject_list,'NONE', 'NONE',fullfile(data_output_dir,'covariates.mat'), ',' );
    param.covariates = []; % 'none';
    % load FC matrix
    temp = load(feature_file);
    %temp.feature_mat进行转置
    param.feature_mat = temp.feature_mat';
    
    % number of inner folds
    param.num_inner_folds = 5;

    % do not save out kernel
    param.save_kernel = 0;

    % range of lambda for kernel regression
    param.lambda_set = [0 0.00001 0.0001 0.001 0.004 0.007 0.01 0.04 0.07 0.1 ...
    0.4 0.7 1 1.5 2 2.5 3 3.5 4 5 10 15 20];

    % metric for tune net
    param.metric = 'none';

    if ischar(rngs)
        rngs = str2num(rngs);
    end
     % main loop
     for rng_num = 1:rngs

        % get the output directory for this rng
        data_dir = fullfile(data_output_dir, ['hcp_' phe '_rng_num_' num2str(rng_num)]);
        if ~exist(data_dir, 'dir')
           mkdir(data_dir)
        end

        % check result file, if already have, pass this rng
        if isfile(fullfile(data_dir, 'final_result.mat'))
            disp([phe ' rng ' num2str(rng_num) ' already have final_result.mat'])
            continue
        end
        
        subject_header = 'Subject';
        family_header ='Family_ID';
        num_folds=5;
        delimiter = ',';
        param.sub_fold = CBIG_cross_validation_data_split(subject_list, phe_csv, subject_header, family_header, num_folds, rng_num, data_dir, delimiter );

        % output directory
        param.outdir = data_dir;
        mkdir(param.outdir)

        %% run kernel regression
        CBIG_KRR_workflow_LITE(param, 0);

    end
    %% remove kernel regression code to path
    rmpath(genpath(fullfile(CBIG_CODE_DIR, 'utilities', 'matlab',...
        'predictive_models', 'KernelRidgeRegression')));
    
end

    