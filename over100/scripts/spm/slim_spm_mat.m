function slim_spm_mat(subject_id)
% SLIM_SPM_MAT  Strip the per-contrast null-space basis (xCon.X0/X1o/iX0)
% from SPM.mat before archiving. With ~1200 single-regressor T-contrasts,
% SPM redundantly stores a full null-space basis matrix PER CONTRAST
% (~14 MB each), inflating SPM.mat to ~16 GB for a single subject even
% though X0/X1o are only needed for F-contrast machinery this project
% never uses (all contrasts here are single-regressor T-contrasts,
% verified byte-identical to their source beta image). Design matrix,
% regressor names, contrast names/weights, and all beta/con/spmT filename
% provenance are preserved untouched.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
spm_mat = fullfile(root, 'data', 'derivatives', 'spm25', subject_id, 'firstlevel', 'native', 'SPM.mat');
assert(exist(spm_mat, 'file') == 2, 'SPM.mat not found: %s', spm_mat);

info = dir(spm_mat);
fprintf('slim_spm_mat: %s before = %.2f GB\n', subject_id, info.bytes / 1e9);

L = load(spm_mat);
SPM = L.SPM;
n = numel(SPM.xCon);
for i = 1:n
    SPM.xCon(i).X0 = [];
    SPM.xCon(i).X1o = [];
end
save(spm_mat, 'SPM', '-v7.3');

info2 = dir(spm_mat);
fprintf('slim_spm_mat: %s after = %.2f GB (stripped X0/X1o from %d contrasts)\n', ...
    subject_id, info2.bytes / 1e9, n);
end
