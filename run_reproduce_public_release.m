%RUN_REPRODUCE_PUBLIC_RELEASE
% -------------------------------------------------------------------------
% One-click MATLAB entrypoint for reproducing the main public-release
% pipeline used by the current DI-POD manuscript package.
%
% Default behavior:
%   - rerun the beam benchmark chain
%   - rerun the rectangular-plate benchmark chain
%   - rerun the cross-stiffened panel extension
%   - regenerate paper_final_summary outputs
%
% Notes:
%   - Results are written back into the existing `results/` directories.
%   - The archived computational benchmark CSV is retained as-is because its
%     exact timing values are hardware-dependent.
%   - The manuscript DOCX build is not run by default.
% -------------------------------------------------------------------------

clear; clc;

runAppendixSensitivity = true;

rootDir = fileparts(mfilename("fullpath"));
beamDir = fullfile(rootDir, "cantilever_beam_matlab");
plateDir = fullfile(rootDir, "rectangular_plate_matlab");

steps = {
    makeStep("Beam dataset", beamDir, "run_generate_cantilever_dataset")
    makeStep("Beam POD baseline", beamDir, "run_pod_baseline")
    makeStep("Beam DI-POD baseline", beamDir, "run_dipod_baseline")
    makeStep("Beam train/validation/test screen", beamDir, "run_pod_dipod_train_test")
    makeStep("Beam sparse-task objective", beamDir, "run_beam_sparse_task_objective")
    makeStep("Beam external baselines", beamDir, "run_beam_external_baseline_comparison")
    makeStep("Plate dataset", plateDir, "run_generate_rectangular_plate_dataset")
    makeStep("Plate POD baseline", plateDir, "run_plate_pod_baseline")
    makeStep("Plate train/validation/test screen", plateDir, "run_plate_pod_dipod_train_test")
    makeStep("Plate sparse-task objective", plateDir, "run_plate_sparse_task_objective")
    makeStep("Plate external baselines", plateDir, "run_plate_external_baseline_comparison")
    makeStep("Plate final robustness", plateDir, "run_plate_final_robustness")
    makeStep("Plate uncertainty robustness", plateDir, "run_plate_uncertainty_robustness")
    makeStep("Cross-stiffened dataset", plateDir, "run_generate_cross_stiffened_plate_dataset")
    makeStep("Cross-stiffened POD baseline", plateDir, "run_cross_stiffened_plate_pod_baseline")
    makeStep("Cross-stiffened train/validation/test screen", plateDir, "run_cross_stiffened_plate_pod_dipod_train_test")
    makeStep("Cross-stiffened sparse-task objective", plateDir, "run_cross_stiffened_plate_sparse_task_objective")
    makeStep("Cross-stiffened final robustness", plateDir, "run_cross_stiffened_plate_final_robustness")
    };

if runAppendixSensitivity
    steps{end + 1} = makeStep("Plate appendix reproducibility sensitivity", ...
        plateDir, "run_plate_reproducibility_sensitivity");
end

steps{end + 1} = makeStep("Paper summary", rootDir, "summarize_final_paper_results");

stepLines = strings(numel(steps), 1);

for i = 1:numel(steps)
    step = steps{i};
    fprintf("\n[%02d/%02d] %s\n", i, numel(steps), step.label);
    tStart = tic;
    runScriptInFolder(step.folder, step.scriptName);
    elapsedSeconds = toc(tStart);
    fprintf("Completed in %.2f s\n", elapsedSeconds);
    stepLines(i) = sprintf("%02d. %s -- %.2f s", i, step.label, elapsedSeconds);
end

logLines = [
    "DI-POD public release reproduction log"
    "Generated at " + string(datetime("now", "Format", "yyyy-MM-dd HH:mm:ss"))
    ""
    stepLines
    ];

benchmarkCsv = fullfile(rootDir, "rectangular_plate_matlab", "results", ...
    "plate_computational_benchmark", "plate_computational_benchmark.csv");
if isfile(benchmarkCsv)
    fprintf("\nArchived computational benchmark retained at:\n%s\n", benchmarkCsv);
    logLines(end + 1) = "";
    logLines(end + 1) = "Archived computational benchmark retained at:";
    logLines(end + 1) = string(benchmarkCsv);
end

logFile = fullfile(rootDir, "public_release_reproduction_log.txt");
writeTextLines(logFile, logLines);

fprintf("\nRelease pipeline complete.\n");
fprintf("Summary log: %s\n", logFile);

function step = makeStep(label, folder, scriptName)
step = struct("label", string(label), "folder", string(folder), ...
    "scriptName", string(scriptName));
end

function runScriptInFolder(folder, scriptName)
scriptFile = fullfile(folder, scriptName + ".m");
if ~isfile(scriptFile)
    error("Required script not found: %s", scriptFile);
end

startDir = pwd;
cleanupObj = onCleanup(@() cd(startDir));
cd(folder);
run(scriptFile);
clear cleanupObj;
cd(startDir);
end

function writeTextLines(fileName, lines)
fid = fopen(fileName, "w");
if fid < 0
    error("Cannot write log file: %s", fileName);
end
for i = 1:numel(lines)
    fprintf(fid, "%s\n", lines(i));
end
fclose(fid);
end
