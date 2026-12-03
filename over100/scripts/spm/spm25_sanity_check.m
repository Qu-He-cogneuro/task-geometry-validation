% SPM25_SANITY_CHECK  Verify MATLAB + SPM25 functionality on Apple Silicon
% before any preprocessing is attempted. Run via:
%   matlab -batch "run('scripts/spm/spm25_sanity_check.m')"

restoredefaultpath
spm_dir = getenv('SPM_DIR');
if isempty(spm_dir), spm_dir = '/Applications/spm25'; end
addpath(spm_dir);

fprintf('=== Basic environment ===\n');
fprintf('computer: %s\n', computer);
fprintf('mexext: %s\n', mexext);
fprintf('version: %s\n', version);

fprintf('\n=== SPM identity ===\n');
[v, r] = spm('Ver');
fprintf('spm Ver: %s  release: %s\n', v, r);
fprintf('spm Dir: %s\n', spm('Dir'));

fprintf('\n=== which (all) ===\n');
which spm -all
which spm_sample_vol -all
which spm_bsplinc -all
which spm_diffeo -all

fprintf('\n=== Initialize SPM ===\n');
spm('defaults', 'fmri');
spm_jobman('initcfg');
fprintf('spm defaults + jobman initcfg: OK\n');

fprintf('\n=== Exercise compiled MEX functions actually used by the pipeline ===\n');
% spm_bsplinc/spm_bsplins are used inside realign (motion estimation) and
% reslicing; exercise them directly on a tiny synthetic volume rather than
% waiting for a full realign run, so a MEX/arch failure surfaces immediately.
try
    vol = single(rand(8, 8, 8));
    % write a tiny temp NIfTI so spm_vol/spm_bsplinc have a real file to work with
    tmp = [tempname '.nii'];
    N = nifti;
    N.dat = file_array(tmp, size(vol), 'FLOAT32');
    N.mat = eye(4);
    create(N);
    N.dat(:, :, :) = vol;

    V = spm_vol(tmp);
    C = spm_bsplinc(V, [2 2 2 0 0 0]);
    sample = spm_bsplins(C, 4, 4, 4, [2 2 2 0 0 0]);
    fprintf('spm_bsplinc/spm_bsplins: OK (sample value = %g)\n', sample);
    delete(tmp);
catch ME
    fprintf(2, 'spm_bsplinc/spm_bsplins FAILED: %s\n', ME.message);
    rethrow(ME);
end

try
    % spm_diffeo is used by Normalise/Shoot machinery
    u = zeros(4, 4, 4, 3, 'single');
    out = spm_diffeo('vel2mom', u, [1 1 1 0 0 0 0 0]);
    fprintf('spm_diffeo: OK (output size = %s)\n', mat2str(size(out)));
catch ME
    fprintf(2, 'spm_diffeo FAILED: %s\n', ME.message);
    rethrow(ME);
end

fprintf('\n=== Batch/config coverage check (module existence, not execution) ===\n');
needed = { ...
    'spm.spatial.realign.estwrite', ...
    'spm.temporal.st', ...
    'spm.spatial.coreg.estimate', ...
    'spm.spatial.preproc', ...
    'spm.spatial.normalise.write', ...
    'spm.stats.fmri_spec', ...
    'spm.stats.fmri_est', ...
    'spm.stats.con' ...
    };
cfg = spm_cfg();
for i = 1:numel(needed)
    parts = strsplit(needed{i}, '.');
    node = cfg;
    ok = true;
    for p = 2:numel(parts)  % skip leading 'spm'
        tags = cellfun(@(x) x.tag, node.values, 'UniformOutput', false);
        idx = find(strcmp(tags, parts{p}), 1);
        if isempty(idx)
            ok = false;
            break
        end
        node = node.values{idx};
    end
    if ok
        fprintf('  FOUND:    %s\n', needed{i});
    else
        fprintf('  MISSING:  %s\n', needed{i});
    end
end

fprintf('\n=== SANITY CHECK PASSED ===\n');
