function firstlevel_subject(subject_id)
% FIRSTLEVEL_SUBJECT  Native-space first-level GLM, one session per run
% (18 sessions), conditions taken from that run's own events.tsv (via the
% pre-built SPM "multiple conditions" .mat files in
% data/interim/spm_conditions/), 6 realignment parameters as nuisance
% regressors, canonical HRF, AR(1), 128s high-pass filter. Primary output:
% beta_*.nii per condition per run (not averaged across repeats).
%
% Prerequisite: preprocess_subject(subject_id) already run (ar*.nii +
% rp_*.txt must exist).

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
run(fullfile(root, 'scripts', 'spm', 'setup_spm.m'));
addpath(fullfile(root, 'scripts', 'spm'));

func_dir = fullfile(root, 'data', 'interim', 'spm_work', subject_id, 'func');
cond_dir = fullfile(root, 'data', 'interim', 'spm_conditions', subject_id);
out_dir = fullfile(root, 'data', 'derivatives', 'spm25', subject_id, 'firstlevel', 'native');
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

files = dir(fullfile(func_dir, sprintf('%s_task-*_bold.nii', subject_id)));
files = sort({files.name});  % must match the order used in preprocess_subject.m
n_runs = numel(files);
fprintf('firstlevel_subject: %d sessions for %s\n', n_runs, subject_id);

spm_mat = fullfile(out_dir, 'SPM.mat');
if exist(spm_mat, 'file') == 2
    fprintf('  [skip] SPM.mat already exists at %s -- delete it to rerun\n', spm_mat);
    return
end

sess = struct('scans', {}, 'cond', {}, 'multi', {}, 'regress', {}, ...
              'multi_reg', {}, 'hpf', {});
for i = 1:n_runs
    ar_file = fullfile(func_dir, ['ar' files{i}]);
    assert(exist(ar_file, 'file') == 2, 'missing STC output: %s', ar_file);

    % condition mat file: replace '_bold.nii' with '_conditions.mat'
    [~, base, ~] = fileparts(files{i});          % strip .nii
    base = strrep(base, '_bold', '');
    cond_file = fullfile(cond_dir, [base '_conditions.mat']);
    assert(exist(cond_file, 'file') == 2, 'missing condition file: %s', cond_file);

    % rp_*.txt: SPM names it rp_<original raw filename base>.txt
    rp_file = fullfile(func_dir, ['rp_' base '_bold.txt']);
    assert(exist(rp_file, 'file') == 2, 'missing motion regressor file: %s', rp_file);

    sess(i).scans = expand_4d(ar_file);
    sess(i).cond = struct([]);
    sess(i).multi = {cond_file};
    sess(i).regress = struct([]);
    sess(i).multi_reg = {rp_file};
    sess(i).hpf = 128;
end

% microtime resolution: 16 bins/TR, reference bin = bin corresponding to
% the STC reference slice (TR/2 -> bin 8 of 16), matching stage1's STC
% reference so GLM onset timing is consistent with the STC'd data.
clear matlabbatch
matlabbatch{1}.spm.stats.fmri_spec.dir = {out_dir};
matlabbatch{1}.spm.stats.fmri_spec.timing.units = 'secs';
matlabbatch{1}.spm.stats.fmri_spec.timing.RT = 2.0;
matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t = 16;
matlabbatch{1}.spm.stats.fmri_spec.timing.fmri_t0 = 8;
matlabbatch{1}.spm.stats.fmri_spec.sess = sess;
matlabbatch{1}.spm.stats.fmri_spec.fact = struct([]);
matlabbatch{1}.spm.stats.fmri_spec.bases.hrf.derivs = [0 0];
matlabbatch{1}.spm.stats.fmri_spec.volt = 1;
matlabbatch{1}.spm.stats.fmri_spec.global = 'None';
matlabbatch{1}.spm.stats.fmri_spec.mthresh = 0.8;
matlabbatch{1}.spm.stats.fmri_spec.mask = {''};
matlabbatch{1}.spm.stats.fmri_spec.cvi = 'AR(1)';

matlabbatch{2}.spm.stats.fmri_est.spmmat = {spm_mat};
matlabbatch{2}.spm.stats.fmri_est.write_residuals = 0;
matlabbatch{2}.spm.stats.fmri_est.method.Classical = 1;

t0 = tic;
spm_jobman('run', matlabbatch);
fprintf('firstlevel_subject: spec+est done in %.1f s for %s\n', toc(t0), subject_id);
end
