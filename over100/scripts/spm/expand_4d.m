function frames = expand_4d(niifile)
% EXPAND4D Return a cellstr of SPM-style 'file,frame' entries for every
% volume in a 4D NIfTI file, e.g. {'a.nii,1'; 'a.nii,2'; ...}.
V = spm_vol(niifile);
n = numel(V);
frames = cell(n, 1);
for i = 1:n
    frames{i} = sprintf('%s,%d', niifile, i);
end
end
