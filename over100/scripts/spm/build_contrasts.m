function build_contrasts(subject_id)
% BUILD_CONTRASTS  One T-contrast per (session, condition) -- i.e. per task
% per run -- against the session's implicit baseline, EXCLUDING the
% FeedbackPos nuisance regressor (it is modeled in the GLM for variance
% control but is not one of the 103 tasks; see docs/analysis_units.md).
% Contrast weight is 1 at that regressor's column, 0 elsewhere (equivalent
% to the beta itself, formalized as an SPM con/spmT pair for convenience).

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
run(fullfile(root, 'scripts', 'spm', 'setup_spm.m'));

out_dir = fullfile(root, 'data', 'derivatives', 'spm25', subject_id, 'firstlevel', 'native');
spm_mat = fullfile(out_dir, 'SPM.mat');
assert(exist(spm_mat, 'file') == 2, 'SPM.mat not found: %s', spm_mat);

L = load(spm_mat);
SPM = L.SPM;
names = SPM.xX.name;  % 1 x nCol cellstr, e.g. 'Sn(3) TaskName*bf(1)'
nCol = numel(names);

con_names = {};
con_vecs = {};
for c = 1:nCol
    tok = regexp(names{c}, '^Sn\((\d+)\) (.+)\*bf\(1\)$', 'tokens', 'once');
    if isempty(tok)
        continue  % motion regressor, constant, etc. -- not a task condition
    end
    sess_num = tok{1};
    cond_name = tok{2};
    if strcmp(cond_name, 'FeedbackPos')
        continue
    end
    v = zeros(1, nCol);
    v(c) = 1;
    con_names{end+1} = sprintf('sess-%s_%s', sess_num, cond_name); %#ok<AGROW>
    con_vecs{end+1} = v; %#ok<AGROW>
end
fprintf('build_contrasts: %d task-vs-baseline contrasts for %s\n', numel(con_names), subject_id);

clear matlabbatch
matlabbatch{1}.spm.stats.con.spmmat = {spm_mat};
for i = 1:numel(con_names)
    matlabbatch{1}.spm.stats.con.consess{i}.tcon.name = con_names{i};
    matlabbatch{1}.spm.stats.con.consess{i}.tcon.weights = con_vecs{i};
    matlabbatch{1}.spm.stats.con.consess{i}.tcon.sessrep = 'none';
end
matlabbatch{1}.spm.stats.con.delete = 1;  % remove any pre-existing contrasts first (idempotent rerun)

t0 = tic;
spm_jobman('run', matlabbatch);
fprintf('build_contrasts: done in %.1f s for %s\n', toc(t0), subject_id);
end
