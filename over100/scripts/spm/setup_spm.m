function setup_spm()
% SETUP_SPM  Centralized, idempotent SPM25 initialization for all project
% MATLAB scripts. Does NOT modify the saved/global MATLAB path --
% restores the default path then adds only SPM25 for the current session.
%
% The SPM25 directory is read from the SPM_DIR environment variable
% (default /Applications/spm25). SPM25 ships native Apple-Silicon
% (mexmaca64) binaries; Intel-only SPM12 builds are not used.

restoredefaultpath
spm25_dir = getenv('SPM_DIR');
if isempty(spm25_dir)
    spm25_dir = '/Applications/spm25';
end
assert(exist(spm25_dir, 'dir') == 7, 'SPM25 not found at %s', spm25_dir);
addpath(spm25_dir);

% restoredefaultpath also strips this project's own script directory, which
% silently breaks any caller that invokes another project function AFTER
% calling setup_spm (e.g. a per-subject driver loop). Re-add it here so the
% project's functions stay callable for the rest of the session.
this_dir = fileparts(mfilename('fullpath'));
addpath(this_dir);

spm('defaults', 'fmri');
spm_jobman('initcfg');
end
