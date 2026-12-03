function stage_times = preprocess_subject(subject_id)
% PREPROCESS_SUBJECT  Realign (estimate & reslice, multi-session) ->
% per-run slice-timing correction -> coregister mean EPI to T1
% (header-only, propagated to all STC'd runs) -> segment T1 (native
% tissue classes + forward deformation field for later one-shot beta
% normalization).
%
% Input: decompressed working copy at
%   data/interim/spm_work/<sub>/{anat,func}/*.nii
% (created by scripts/spm_helpers/prepare_work_copy.py)
%
% Returns stage_times struct with wall-clock seconds per stage. Idempotent:
% skips a stage if its expected output files already exist.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
run(fullfile(root, 'scripts', 'spm', 'setup_spm.m'));
addpath(fullfile(root, 'scripts', 'spm'));

func_dir = fullfile(root, 'data', 'interim', 'spm_work', subject_id, 'func');
anat_dir = fullfile(root, 'data', 'interim', 'spm_work', subject_id, 'anat');
raw_func_dir = fullfile(root, 'data', 'raw', 'ds002306', subject_id, 'func');

files = dir(fullfile(func_dir, sprintf('%s_task-*_bold.nii', subject_id)));
files = sort({files.name});
assert(~isempty(files), 'no functional files found in %s', func_dir);
n_runs = numel(files);
fprintf('preprocess_subject: %d functional runs for %s\n', n_runs, subject_id);

stage_times = struct();

%% ---- Stage: Realign: Estimate & Reslice, multi-session ----
mean_existing = dir(fullfile(func_dir, 'mean*.nii'));
r_existing = dir(fullfile(func_dir, sprintf('r%s_task-*_bold.nii', subject_id)));
if numel(r_existing) == n_runs && numel(mean_existing) == 1
    fprintf('  [skip] realign already done (%d r*.nii + mean found)\n', n_runs);
    stage_times.realign = 0;
else
    data = cell(n_runs, 1);
    for i = 1:n_runs
        data{i} = expand_4d(fullfile(func_dir, files{i}));
    end

    clear matlabbatch
    matlabbatch{1}.spm.spatial.realign.estwrite.data = data;
    matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.quality = 0.9;
    matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.sep = 4;
    matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.fwhm = 5;
    matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.rtm = 1;
    matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.interp = 2;
    matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.wrap = [0 0 0];
    matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.weight = '';
    matlabbatch{1}.spm.spatial.realign.estwrite.roptions.which = [2 1];
    matlabbatch{1}.spm.spatial.realign.estwrite.roptions.interp = 4;
    matlabbatch{1}.spm.spatial.realign.estwrite.roptions.wrap = [0 0 0];
    matlabbatch{1}.spm.spatial.realign.estwrite.roptions.mask = 1;
    matlabbatch{1}.spm.spatial.realign.estwrite.roptions.prefix = 'r';

    t0 = tic;
    spm_jobman('run', matlabbatch);
    stage_times.realign = toc(t0);
    fprintf('  realign done in %.1f s\n', stage_times.realign);
end

%% ---- Stage: Slice-timing correction (per-run SliceTiming, custom ms) ----
a_existing = dir(fullfile(func_dir, sprintf('ar%s_task-*_bold.nii', subject_id)));
if numel(a_existing) == n_runs
    fprintf('  [skip] slice-timing already done (%d ar*.nii found)\n', n_runs);
    stage_times.slicetiming = 0;
else
    t0 = tic;
    for i = 1:n_runs
        % Each run keeps its OWN SliceTiming (values differ by up to ~2.5ms
        % across runs; see docs/preprocessing.md) -- do not
        % reuse one run's values for all runs.
        raw_json = fullfile(raw_func_dir, strrep(files{i}, '_bold.nii', '_bold.json'));
        fid = fopen(raw_json, 'r');
        raw = fread(fid, inf, '*char')';
        fclose(fid);
        j = jsondecode(raw);
        slice_times_ms = j.SliceTiming * 1000;
        nslices = numel(slice_times_ms);
        TR = j.RepetitionTime;
        refslice_ms = (TR / 2) * 1000;

        r_file = fullfile(func_dir, ['r' files{i}]);
        clear matlabbatch
        matlabbatch{1}.spm.temporal.st.scans = {expand_4d(r_file)};
        matlabbatch{1}.spm.temporal.st.nslices = nslices;
        matlabbatch{1}.spm.temporal.st.tr = TR;
        matlabbatch{1}.spm.temporal.st.ta = 0;  % custom timing mode (ms)
        matlabbatch{1}.spm.temporal.st.so = slice_times_ms(:)';
        matlabbatch{1}.spm.temporal.st.refslice = refslice_ms;
        matlabbatch{1}.spm.temporal.st.prefix = 'a';
        spm_jobman('run', matlabbatch);
    end
    stage_times.slicetiming = toc(t0);
    fprintf('  slice-timing done in %.1f s\n', stage_times.slicetiming);
end

%% ---- Stage: Coregister mean EPI -> T1 (estimate only, header update) ----
t1_file = fullfile(anat_dir, sprintf('%s_T1w.nii', subject_id));
assert(exist(t1_file, 'file') == 2, 'T1w not found: %s', t1_file);
mean_candidates = dir(fullfile(func_dir, 'mean*.nii'));
assert(numel(mean_candidates) == 1, 'expected exactly 1 mean functional image, found %d', numel(mean_candidates));
mean_file = fullfile(func_dir, mean_candidates(1).name);

coreg_done_flag = fullfile(func_dir, '.coreg_done');
if exist(coreg_done_flag, 'file') == 2
    fprintf('  [skip] coregistration already done (flag found)\n');
    stage_times.coreg = 0;
else
    ar_files = cell(n_runs, 1);
    for i = 1:n_runs
        ar_files{i} = fullfile(func_dir, ['ar' files{i}]);
    end

    clear matlabbatch
    matlabbatch{1}.spm.spatial.coreg.estimate.ref = {[t1_file ',1']};
    matlabbatch{1}.spm.spatial.coreg.estimate.source = {[mean_file ',1']};
    matlabbatch{1}.spm.spatial.coreg.estimate.other = ar_files;
    matlabbatch{1}.spm.spatial.coreg.estimate.eoptions.cost_fun = 'nmi';
    matlabbatch{1}.spm.spatial.coreg.estimate.eoptions.sep = [4 2];
    matlabbatch{1}.spm.spatial.coreg.estimate.eoptions.tol = ...
        [0.02 0.02 0.02 0.001 0.001 0.001 0.01 0.01 0.01 0.001 0.001 0.001];
    matlabbatch{1}.spm.spatial.coreg.estimate.eoptions.fwhm = [7 7];

    t0 = tic;
    spm_jobman('run', matlabbatch);
    stage_times.coreg = toc(t0);
    fid = fopen(coreg_done_flag, 'w'); fclose(fid);
    fprintf('  coreg done in %.1f s\n', stage_times.coreg);
end

%% ---- Stage: Segment T1 (native tissues + forward deformation field) ----
tpm = fullfile(spm('Dir'), 'tpm', 'TPM.nii');
y_field = dir(fullfile(anat_dir, sprintf('y_%s_T1w.nii', subject_id)));
if ~isempty(y_field)
    fprintf('  [skip] segmentation already done (forward deformation field found)\n');
    stage_times.segment = 0;
else
    clear matlabbatch
    % NOTE: SPM25 renamed this field from 'vol' (SPM12) to 'vols' -- see
    % config/spm_cfg_preproc8.m in the SPM25 directory (vols = cfg_files,
    % tag 'vols', inside the 'channel' branch). Confirmed by reading the
    % SPM25 source directly, not guessed.
    matlabbatch{1}.spm.spatial.preproc.channel.vols = {[t1_file ',1']};
    matlabbatch{1}.spm.spatial.preproc.channel.biasreg = 0.001;
    matlabbatch{1}.spm.spatial.preproc.channel.biasfwhm = 60;
    matlabbatch{1}.spm.spatial.preproc.channel.write = [0 0];
    ngaus = [1 1 2 3 4 2];
    for c = 1:6
        matlabbatch{1}.spm.spatial.preproc.tissue(c).tpm = {sprintf('%s,%d', tpm, c)};
        matlabbatch{1}.spm.spatial.preproc.tissue(c).ngaus = ngaus(c);
        matlabbatch{1}.spm.spatial.preproc.tissue(c).native = [1 0];
        matlabbatch{1}.spm.spatial.preproc.tissue(c).warped = [0 0];
    end
    matlabbatch{1}.spm.spatial.preproc.warp.mrf = 1;
    matlabbatch{1}.spm.spatial.preproc.warp.cleanup = 1;
    matlabbatch{1}.spm.spatial.preproc.warp.reg = [0 0.001 0.5 0.05 0.2];
    matlabbatch{1}.spm.spatial.preproc.warp.affreg = 'mni';
    matlabbatch{1}.spm.spatial.preproc.warp.fwhm = 0;
    matlabbatch{1}.spm.spatial.preproc.warp.samp = 3;
    matlabbatch{1}.spm.spatial.preproc.warp.write = [0 1];  % forward only

    t0 = tic;
    spm_jobman('run', matlabbatch);
    stage_times.segment = toc(t0);
    fprintf('  segment done in %.1f s\n', stage_times.segment);
end

%% ---- Preserve anatomical derivatives permanently ----
% The decompressed working copy (data/interim/spm_work/<sub>/) is deleted
% after each subject to bound disk use -- but the T1w/segmentation outputs
% (native tissue maps c1-c6, forward deformation field y_*.nii, seg8.mat)
% are needed later for gray-matter masking and MNI normalization. Copy
% them to a permanent derivatives location before that cleanup happens.
% (Retrofitted after discovering sub-01/02/03's working copies were
% deleted before this was in place -- see scripts/spm/regenerate_anat_derivatives.m
% for the lightweight T1w-only fix applied to those three subjects.)
anat_out_dir = fullfile(root, 'data', 'derivatives', 'spm25', subject_id, 'anatomical');
if exist(anat_out_dir, 'dir') ~= 7
    mkdir(anat_out_dir);
end
anat_patterns = {sprintf('%s_T1w.nii', subject_id), ...
                  sprintf('c1%s_T1w.nii', subject_id), sprintf('c2%s_T1w.nii', subject_id), ...
                  sprintf('c3%s_T1w.nii', subject_id), sprintf('c4%s_T1w.nii', subject_id), ...
                  sprintf('c5%s_T1w.nii', subject_id), sprintf('c6%s_T1w.nii', subject_id), ...
                  sprintf('y_%s_T1w.nii', subject_id), sprintf('%s_T1w_seg8.mat', subject_id)};
for i = 1:numel(anat_patterns)
    src = fullfile(anat_dir, anat_patterns{i});
    dst = fullfile(anat_out_dir, anat_patterns{i});
    if exist(src, 'file') == 2 && exist(dst, 'file') ~= 2
        copyfile(src, dst);
    end
end
fprintf('  anatomical derivatives preserved to %s\n', anat_out_dir);

fprintf('preprocess_subject complete for %s\n', subject_id);
end
