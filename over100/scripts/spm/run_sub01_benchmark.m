function run_sub01_benchmark()
% RUN_SUB01_BENCHMARK  Full sub-01 pipeline (preprocess -> firstlevel ->
% contrasts), timed, with a JSON timing/log summary written to
% results/SUB01_TIMING.json. Idempotent (each stage skips already-complete
% work) so it can be safely rerun after an interruption.

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root, 'scripts', 'spm'));

subject_id = 'sub-01';
t_all = tic;
timing = struct();

fprintf('=== [1/3] preprocess_subject(%s) ===\n', subject_id);
t0 = tic;
stage_times = preprocess_subject(subject_id);
timing.preprocess = stage_times;
timing.preprocess_total_s = toc(t0);

fprintf('=== [2/3] firstlevel_subject(%s) ===\n', subject_id);
t0 = tic;
firstlevel_subject(subject_id);
timing.firstlevel_s = toc(t0);

fprintf('=== [3/3] build_contrasts(%s) ===\n', subject_id);
t0 = tic;
build_contrasts(subject_id);
timing.contrasts_s = toc(t0);

timing.total_s = toc(t_all);

out_json = fullfile(root, 'results', 'SUB01_TIMING.json');
fid = fopen(out_json, 'w');
fprintf(fid, '%s', jsonencode(timing, 'PrettyPrint', true));
fclose(fid);
fprintf('=== sub-01 benchmark complete, total %.1f s. Timing written to %s ===\n', ...
    timing.total_s, out_json);
end
