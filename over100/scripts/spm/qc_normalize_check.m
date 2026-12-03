function qc_normalize_check(subject_id)
% QC_NORMALIZE_CHECK  Normalize the subject's EPI brain mask (which carries
% the same coregistration-updated header as the beta maps) and the subject's
% T1 into MNI, so the native->MNI transform can be validated visually before
% committing to normalizing all task-pattern maps.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
run(fullfile(root, 'scripts', 'spm', 'setup_spm.m'));

qc = fullfile(root, 'data', 'interim', 'mni_work', subject_id, 'qc');
anat = fullfile(root, 'data', 'derivatives', 'spm25', subject_id, 'anatomical');

y_plain = fullfile(qc, sprintf('y_%s_T1w.nii', subject_id));
if exist(y_plain, 'file') ~= 2
    gunzip(fullfile(anat, sprintf('y_%s_T1w.nii.gz', subject_id)), qc);
end

targets = {fullfile(qc, sprintf('epimask_%s.nii,1', subject_id)); ...
           fullfile(qc, sprintf('T1_%s.nii,1', subject_id))};

clear matlabbatch
matlabbatch{1}.spm.spatial.normalise.write.subj.def = {y_plain};
matlabbatch{1}.spm.spatial.normalise.write.subj.resample = targets;
matlabbatch{1}.spm.spatial.normalise.write.woptions.bb = [-78 -112 -70; 78 76 85];
matlabbatch{1}.spm.spatial.normalise.write.woptions.vox = [2 2 2];
matlabbatch{1}.spm.spatial.normalise.write.woptions.interp = 4;
matlabbatch{1}.spm.spatial.normalise.write.woptions.prefix = 'w';
spm_jobman('run', matlabbatch);
fprintf('qc_normalize_check: done for %s\n', subject_id);
end
