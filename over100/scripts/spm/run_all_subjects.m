function run_all_subjects(subject_list)
% RUN_ALL_SUBJECTS  Run the pipeline validated on sub-01
% (preprocess_subject -> firstlevel_subject -> build_contrasts) for a list
% of subjects. Run it after checking the sub-01 outputs of
% run_sub01_benchmark.m (see docs/preprocessing.md).
%
% Does NOT change any preprocessing parameter across subjects -- this is
% the same code path used for sub-01. Each subject's raw data must already
% be decompressed to data/interim/spm_work/<sub>/{anat,func}/*.nii (see
% scripts/spm_helpers/prepare_work_copy.py) and condition files must exist
% in data/interim/spm_conditions/<sub>/ (see
% scripts/spm_helpers/make_condition_files.py, already run for all 6
% subjects).
%
% Failures are tracked per-subject and do not halt the remaining subjects
% (a single subject's data issue should not block the others), but are
% loudly reported at the end.

if nargin < 1
    subject_list = {'sub-02', 'sub-03', 'sub-04', 'sub-05', 'sub-06'};
end

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root, 'scripts', 'spm'));

results_dir = fullfile(root, 'results');
if exist(results_dir, 'dir') ~= 7
    mkdir(results_dir);
end
summary_path = fullfile(results_dir, 'PREPROCESSING_SUMMARY.tsv');
fid = fopen(summary_path, 'w');
fprintf(fid, 'subject\tstatus\tpreprocess_s\tfirstlevel_s\tcontrasts_s\ttotal_s\terror\n');

for i = 1:numel(subject_list)
    sub = subject_list{i};
    fprintf('\n########## %s (%d/%d) ##########\n', sub, i, numel(subject_list));
    t_all = tic;
    status = 'OK';
    err_msg = '';
    t_pre = 0; t_fl = 0; t_con = 0;
    try
        t0 = tic;
        preprocess_subject(sub);
        t_pre = toc(t0);

        t0 = tic;
        firstlevel_subject(sub);
        t_fl = toc(t0);

        t0 = tic;
        build_contrasts(sub);
        t_con = toc(t0);
    catch ME
        status = 'FAILED';
        err_msg = strrep(ME.message, sprintf('\n'), ' | ');
        fprintf(2, '  %s FAILED: %s\n', sub, err_msg);
    end
    total_s = toc(t_all);
    fprintf(fid, '%s\t%s\t%.1f\t%.1f\t%.1f\t%.1f\t%s\n', sub, status, t_pre, t_fl, t_con, total_s, err_msg);
    fclose(fid); fid = fopen(summary_path, 'a');  % flush after each subject
end
fclose(fid);
fprintf('\nAll requested subjects processed. Summary: %s\n', summary_path);
end
