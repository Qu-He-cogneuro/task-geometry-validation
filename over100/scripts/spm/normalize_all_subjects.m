function normalize_all_subjects()
% Run normalize_patterns for all six subjects, sequentially (one MATLAB
% instance, one subject at a time), plus the EPI-mask/T1 QC normalization
% each subject so coverage can be checked in the common-mask construction.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root, 'scripts', 'spm'));
subs = {'sub-01','sub-02','sub-03','sub-04','sub-05','sub-06'};

for i = 1:numel(subs)
    sub = subs{i};
    fprintf('\n########## %s (%d/%d) ##########\n', sub, i, numel(subs));

    % --- QC/coverage inputs: EPI brain mask in the same header space as betas
    qc = fullfile(root, 'data', 'interim', 'mni_work', sub, 'qc');
    if exist(qc, 'dir') ~= 7, mkdir(qc); end
    epimask_plain = fullfile(qc, sprintf('epimask_%s.nii', sub));
    if exist(epimask_plain, 'file') ~= 2
        gz = fullfile(root, 'data', 'derivatives', 'spm25', sub, 'firstlevel', 'native', 'mask.nii.gz');
        gunzip(gz, qc);
        movefile(fullfile(qc, 'mask.nii'), epimask_plain);
    end
    wepimask = fullfile(qc, sprintf('wepimask_%s.nii', sub));
    if exist(wepimask, 'file') ~= 2
        % Anatomical derivatives may be gzipped (sub-01..04, compressed in an
        % earlier pass) or plain .nii (sub-05/06, preserved after that pass).
        y_plain = fullfile(qc, sprintf('y_%s_T1w.nii', sub));
        if exist(y_plain, 'file') ~= 2
            anat_dir = fullfile(root, 'data', 'derivatives', 'spm25', sub, 'anatomical');
            src_gz    = fullfile(anat_dir, sprintf('y_%s_T1w.nii.gz', sub));
            src_plain = fullfile(anat_dir, sprintf('y_%s_T1w.nii', sub));
            if exist(src_gz, 'file') == 2
                gunzip(src_gz, qc);
            elseif exist(src_plain, 'file') == 2
                copyfile(src_plain, y_plain);
            else
                error('no deformation field (.nii or .nii.gz) for %s', sub);
            end
        end
        clear matlabbatch
        matlabbatch{1}.spm.spatial.normalise.write.subj.def = {y_plain};
        matlabbatch{1}.spm.spatial.normalise.write.subj.resample = {[epimask_plain ',1']};
        matlabbatch{1}.spm.spatial.normalise.write.woptions.bb = [-78 -112 -70; 78 76 85];
        matlabbatch{1}.spm.spatial.normalise.write.woptions.vox = [2 2 2];
        matlabbatch{1}.spm.spatial.normalise.write.woptions.interp = 4;
        matlabbatch{1}.spm.spatial.normalise.write.woptions.prefix = 'w';
        spm_jobman('run', matlabbatch);
    end

    % --- the 206 averaged task-pattern maps
    normalize_patterns(sub);
end
fprintf('\nnormalize_all_subjects: complete\n');
end
