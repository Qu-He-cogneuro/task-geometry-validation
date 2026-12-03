function regenerate_anat_derivatives(subject_id)
% REGENERATE_ANAT_DERIVATIVES  Regenerate segmentation (gray/white/CSF tissue
% maps + forward deformation field) for a subject whose decompressed
% working copy was already deleted before the permanent-anatomical-copy
% step existed in preprocess_subject.m (sub-01/02/03).
%
% Only decompresses the T1w (small, ~50MB), NOT the functional data --
% cheap (~60-100s) since it's just the Segment stage, identical
% parameters to preprocess_subject.m's segment block. Coregistration is
% NOT redone here since the functional data (and therefore the
% coregistration transform already baked into the beta/spmT image
% headers) is not being touched -- this only regenerates the anatomical
% tissue maps and deformation field, which are independent of that.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
run(fullfile(root, 'scripts', 'spm', 'setup_spm.m'));

anat_work_dir = fullfile(root, 'data', 'interim', 'spm_work', subject_id, 'anat');
if exist(anat_work_dir, 'dir') ~= 7
    mkdir(anat_work_dir);
end
t1_gz = fullfile(root, 'data', 'raw', 'ds002306', subject_id, 'anat', sprintf('%s_T1w.nii.gz', subject_id));
t1_file = fullfile(anat_work_dir, sprintf('%s_T1w.nii', subject_id));
assert(exist(t1_gz, 'file') == 2, 'raw T1w not found: %s', t1_gz);
if exist(t1_file, 'file') ~= 2
    gunzip(t1_gz, anat_work_dir);
end

tpm = fullfile(spm('Dir'), 'tpm', 'TPM.nii');
clear matlabbatch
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
matlabbatch{1}.spm.spatial.preproc.warp.write = [0 1];

t0 = tic;
spm_jobman('run', matlabbatch);
fprintf('regenerate_anat_derivatives: segment done in %.1f s for %s\n', toc(t0), subject_id);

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
    src = fullfile(anat_work_dir, anat_patterns{i});
    dst = fullfile(anat_out_dir, anat_patterns{i});
    if exist(src, 'file') == 2
        copyfile(src, dst);
    end
end
fprintf('regenerate_anat_derivatives: anatomical derivatives saved to %s\n', anat_out_dir);

rmdir(anat_work_dir, 's');
end
