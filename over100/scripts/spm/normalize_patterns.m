function normalize_patterns(subject_id, limit_n)
% NORMALIZE_PATTERNS  Apply SPM25 Normalise:Write to a subject's averaged
% native-space task-pattern maps, using the forward deformation field
% (y_<sub>_T1w.nii) produced by unified segmentation.
%
% TRANSFORM COMPOSITION NOTE: no manual composition is needed or done. The
% functional/beta images already carry the EPI->T1 coregistration in their
% affine headers (coregistration was run "estimate only", which rewrites the
% source+other images' headers rather than reslicing them). Their world
% coordinates are therefore already in the subject's T1 native space, which
% is exactly the space the deformation field y_*.nii maps into MNI. Applying
% y_* directly to these maps is the standard, correct SPM workflow.
%
% limit_n (optional): only process the first N maps (for QC before a full run).

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
run(fullfile(root, 'scripts', 'spm', 'setup_spm.m'));

native_dir = fullfile(root, 'data', 'interim', 'mni_work', subject_id, 'native');
files = dir(fullfile(native_dir, '*.nii'));
files = files(~startsWith({files.name}, 'w'));   % skip already-normalized outputs
names = sort({files.name});
if nargin >= 2 && ~isempty(limit_n)
    names = names(1:min(limit_n, numel(names)));
end
assert(~isempty(names), 'no native maps found in %s', native_dir);

% deformation field lives with the preserved anatomical derivatives; it may
% be gzipped, in which case gunzip a working copy (SPM cannot read .nii.gz).
anat_dir = fullfile(root, 'data', 'derivatives', 'spm25', subject_id, 'anatomical');
% The deformation field may be stored gzipped (sub-01..04) or plain
% (sub-05/06, preserved after the compression pass) -- handle both.
y_plain = fullfile(anat_dir, sprintf('y_%s_T1w.nii', subject_id));
y_gz    = [y_plain '.gz'];
tmp_y   = '';
if exist(y_plain, 'file') ~= 2
    assert(exist(y_gz, 'file') == 2, 'no deformation field (.nii or .nii.gz) for %s', subject_id);
    tmp_dir = fullfile(root, 'data', 'interim', 'mni_work', subject_id);
    gunzip(y_gz, tmp_dir);
    y_plain = fullfile(tmp_dir, sprintf('y_%s_T1w.nii', subject_id));
    tmp_y = y_plain;   % only delete the temp copy we created, never the source
end

resample = cell(numel(names), 1);
for i = 1:numel(names)
    resample{i} = [fullfile(native_dir, names{i}) ',1'];
end

clear matlabbatch
matlabbatch{1}.spm.spatial.normalise.write.subj.def = {y_plain};
matlabbatch{1}.spm.spatial.normalise.write.subj.resample = resample;
matlabbatch{1}.spm.spatial.normalise.write.woptions.bb = [-78 -112 -70; 78 76 85];
matlabbatch{1}.spm.spatial.normalise.write.woptions.vox = [2 2 2];
matlabbatch{1}.spm.spatial.normalise.write.woptions.interp = 4;
matlabbatch{1}.spm.spatial.normalise.write.woptions.prefix = 'w';

t0 = tic;
spm_jobman('run', matlabbatch);
fprintf('normalize_patterns: %s -- %d maps in %.1f s\n', subject_id, numel(names), toc(t0));

if ~isempty(tmp_y) && exist(tmp_y, 'file') == 2
    delete(tmp_y);
end
end
