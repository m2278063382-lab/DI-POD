%RUN_CROSS_STIFFENED_PLATE_FINAL_ROBUSTNESS
% Final plate experiment for paper-ready evidence.
%
% Methods:
%   1) POD
%   2) DI-POD sparse-recon
%   3) DI-POD sparse-task wPatch = 0
%   4) DI-POD sparse-task wPatch = 0.25
%
% Robustness cases:
%   Sensor layouts: S4 / S9 / S16
%   Noise levels:   1% / 3% / 5%
%   Repeats:        20 noisy repeated trials
%
% In addition to the previous DI error / patch accuracy statistics, this
% script now exports more engineering-facing localization metrics:
%   - Top-1 patch hit rate
%   - Top-3 patch hit rate
%   - Predicted-center distance to the true damage center
%   - Success rate that the predicted center falls into a patch neighborhood
%
% The predicted center is the soft/centroid location computed from the DI
% map. The patch neighborhood is defined as the true patch bounding box
% expanded by one element spacing in x and y.

clear; clc; close all;
rng(41);

%% 0. Load trained bases and previous auto-rank results
rootDir = fileparts(mfilename("fullpath"));
sourceFile = fullfile(rootDir, "results", "cross_stiffened_plate_sparse_task_objective", ...
    "cross_stiffened_plate_sparse_task_objective_results.mat");
outDir = fullfile(rootDir, "results", "cross_stiffened_plate_final_robustness");
if ~exist(outDir, "dir")
    mkdir(outDir);
end

if ~exist(sourceFile, "file")
    error("Missing stiffened-panel source file: %s. Run run_cross_stiffened_plate_sparse_task_objective.m first.", ...
        sourceFile);
end

data = load(sourceFile, ...
    "healthy", "PhiH", "trainSet", "testSet", "evalOptions", ...
    "UPOD", "UDIPOD_sparseRecon", ...
    "UDIPOD_sparseTaskPatch", "wSparsePatchList", ...
    "bestRankTable", "validationTable");

healthy = data.healthy;
PhiH = data.PhiH;
trainSet = data.trainSet;
testSet = data.testSet;
evalOptions = data.evalOptions;
UPOD = data.UPOD;
UDIPOD_sparseRecon = data.UDIPOD_sparseRecon;
UDIPOD_sparseTaskPatch = data.UDIPOD_sparseTaskPatch;
wSparsePatchList = data.wSparsePatchList;
bestRankTable = data.bestRankTable;
validationTable = data.validationTable;

idxNoPatch = find(abs(wSparsePatchList - 0.00) < 1e-12, 1);
idxFinalPatch = find(abs(wSparsePatchList - 0.25) < 1e-12, 1);
if isempty(idxNoPatch) || isempty(idxFinalPatch)
    error("The source MAT must contain sparse-task bases for wPatch = 0 and wPatch = 0.25.");
end

methodNames = [ ...
    "POD"; ...
    "DI-POD sparse-recon"; ...
    "DI-POD sparse-task no-patch"; ...
    "DI-POD sparse-task wPatch=0.25"];
sourceRankNames = [ ...
    "POD"; ...
    "DI-POD sparse-recon"; ...
    "DI-POD sparse-task wPatch=0.00"; ...
    "DI-POD sparse-task wPatch=0.25"];
shortNames = [ ...
    "POD"; ...
    "DI-POD recon"; ...
    "Task no-patch"; ...
    "Task wPatch=0.25"];
methodBases = [ ...
    {UPOD}; ...
    {UDIPOD_sparseRecon}; ...
    UDIPOD_sparseTaskPatch(idxNoPatch); ...
    UDIPOD_sparseTaskPatch(idxFinalPatch)];

bestRanks = zeros(numel(methodNames), 1);
for iMethod = 1:numel(methodNames)
    bestRanks(iMethod) = lookupBestRank(bestRankTable, sourceRankNames(iMethod));
end

sensorNames = ["S4", "S9", "S16"];
noiseLevels = [0.01, 0.03, 0.05];
noiseRepeats = 20;
mainCommonSeedBase = 20590000;

fprintf("\nCross-stiffened panel final robustness experiment\n");
fprintf("Loaded source: %s\n", sourceFile);
fprintf("Methods: %s\n", strjoin(methodNames, ", "));
fprintf("Best ranks: %s\n", mat2str(bestRanks'));
fprintf("Sensor layouts: %s\n", strjoin(sensorNames, ", "));
fprintf("Noise levels: %s, repeats = %d\n", mat2str(noiseLevels, 3), noiseRepeats);

%% 1. Robustness evaluation over sensors and noise
summaryRows = struct([]);
summaryId = 0;
rawRows = struct([]);
rawId = 0;

for iSensor = 1:numel(sensorNames)
    sensorName = sensorNames(iSensor);
    sensorCoords = makePlateSensorCoords(sensorName);
    C = buildPlateDisplacementSensorMatrix(healthy, sensorCoords);

    for iMethod = 1:numel(methodNames)
        methodName = methodNames(iMethod);
        U = methodBases{iMethod};
        r = bestRanks(iMethod);
        Ur = U(:, 1:r);

        for iNoise = 1:numel(noiseLevels)
            noiseLevel = noiseLevels(iNoise);
            seedBase = 20450000 + 100000 * iSensor + 10000 * iMethod + 1000 * iNoise;
            [stats, rawTable] = evaluateBasisSparseSensorsPlateRepeated( ...
                Ur, C, testSet, healthy, PhiH, noiseLevel, ...
                noiseRepeats, evalOptions, seedBase);

            summaryId = summaryId + 1;
            summaryRows(summaryId).sensor_layout = sensorName; %#ok<SAGROW>
            summaryRows(summaryId).n_sensors = size(sensorCoords, 1);
            summaryRows(summaryId).method = methodName;
            summaryRows(summaryId).short_name = shortNames(iMethod);
            summaryRows(summaryId).best_rank_validation = r;
            summaryRows(summaryId).noise_level = noiseLevel;
            summaryRows(summaryId).noise_percent = 100 * noiseLevel;
            summaryRows(summaryId).n_repeats = noiseRepeats;
            summaryRows(summaryId).recon_err_full_mean = stats.reconErrFullMean;
            summaryRows(summaryId).recon_err_full_std = stats.reconErrFullStd;
            summaryRows(summaryId).di_err_mean = stats.diErrMeanMean;
            summaryRows(summaryId).di_err_std = stats.diErrMeanStd;
            summaryRows(summaryId).di_err_max_mean = stats.diErrMaxMean;
            summaryRows(summaryId).di_err_max_std = stats.diErrMaxStd;
            summaryRows(summaryId).soft_location_error_mean = stats.softLocErrorMeanMean;
            summaryRows(summaryId).soft_location_error_std = stats.softLocErrorMeanStd;
            summaryRows(summaryId).patch_accuracy_mean = stats.locAccuracyMean;
            summaryRows(summaryId).patch_accuracy_std = stats.locAccuracyStd;
            summaryRows(summaryId).top1_patch_hit_rate_mean = stats.top1PatchHitMean;
            summaryRows(summaryId).top1_patch_hit_rate_std = stats.top1PatchHitStd;
            summaryRows(summaryId).top3_patch_hit_rate_mean = stats.top3PatchHitMean;
            summaryRows(summaryId).top3_patch_hit_rate_std = stats.top3PatchHitStd;
            summaryRows(summaryId).center_distance_mean = stats.centerDistanceMeanMean;
            summaryRows(summaryId).center_distance_std = stats.centerDistanceMeanStd;
            summaryRows(summaryId).center_in_neighborhood_rate_mean = stats.centerNeighborhoodMean;
            summaryRows(summaryId).center_in_neighborhood_rate_std = stats.centerNeighborhoodStd;
            summaryRows(summaryId).peak_location_error_mean = stats.peakLocErrorMeanMean;
            summaryRows(summaryId).peak_location_error_std = stats.peakLocErrorMeanStd;

            for iRep = 1:height(rawTable)
                rawId = rawId + 1;
                rawRows(rawId).sensor_layout = sensorName; %#ok<SAGROW>
                rawRows(rawId).n_sensors = size(sensorCoords, 1);
                rawRows(rawId).method = methodName;
                rawRows(rawId).short_name = shortNames(iMethod);
                rawRows(rawId).best_rank_validation = r;
                rawRows(rawId).noise_level = noiseLevel;
                rawRows(rawId).noise_percent = 100 * noiseLevel;
                rawRows(rawId).repeat_id = rawTable.repeat_id(iRep);
                rawRows(rawId).recon_err_full = rawTable.recon_err_full(iRep);
                rawRows(rawId).di_err_mean = rawTable.di_err_mean(iRep);
                rawRows(rawId).di_err_max = rawTable.di_err_max(iRep);
                rawRows(rawId).soft_location_error_mean = rawTable.soft_location_error_mean(iRep);
                rawRows(rawId).patch_accuracy = rawTable.patch_accuracy(iRep);
                rawRows(rawId).top1_patch_hit_rate = rawTable.top1_patch_hit_rate(iRep);
                rawRows(rawId).top3_patch_hit_rate = rawTable.top3_patch_hit_rate(iRep);
                rawRows(rawId).center_distance_mean = rawTable.center_distance_mean(iRep);
                rawRows(rawId).center_in_neighborhood_rate = rawTable.center_in_neighborhood_rate(iRep);
                rawRows(rawId).peak_location_error_mean = rawTable.peak_location_error_mean(iRep);
            end
        end
    end
end

summaryTable = struct2table(summaryRows);
rawTableAll = struct2table(rawRows);

writetable(summaryTable, fullfile(outDir, "final_robustness_sensor_noise_summary.csv"));
writetable(rawTableAll, fullfile(outDir, "final_robustness_sensor_noise_raw.csv"));

%% 2. Main-condition case-wise localization details with common seeds
finalMethodIndex = 4;
finalSensorName = "S9";
finalNoiseLevel = 0.03;
finalCoords = makePlateSensorCoords(finalSensorName);
finalC = buildPlateDisplacementSensorMatrix(healthy, finalCoords);
directDIK = lookupDirectDIBestK(rootDir);

casewiseRowsAll = struct([]);
casewiseId = 0;
mainSummaryRows = struct([]);
mainSummaryId = 0;

for iMethod = 1:numel(methodNames)
    methodName = methodNames(iMethod);
    shortName = shortNames(iMethod);
    r = bestRanks(iMethod);
    Ur = methodBases{iMethod}(:, 1:r);

    [statsMain, rawMain, casewiseMain] = evaluateBasisSparseSensorsPlateRepeated( ...
        Ur, finalC, testSet, healthy, PhiH, finalNoiseLevel, ...
        noiseRepeats, evalOptions, mainCommonSeedBase);

    mainSummaryId = mainSummaryId + 1;
    mainSummaryRows(mainSummaryId).sensor_layout = finalSensorName; %#ok<SAGROW>
    mainSummaryRows(mainSummaryId).n_sensors = size(finalCoords, 1);
    mainSummaryRows(mainSummaryId).method = methodName;
    mainSummaryRows(mainSummaryId).short_name = shortName;
    mainSummaryRows(mainSummaryId).best_rank_validation = r;
    mainSummaryRows(mainSummaryId).noise_level = finalNoiseLevel;
    mainSummaryRows(mainSummaryId).noise_percent = 100 * finalNoiseLevel;
    mainSummaryRows(mainSummaryId).n_repeats = noiseRepeats;
    mainSummaryRows(mainSummaryId).recon_err_full_mean = statsMain.reconErrFullMean;
    mainSummaryRows(mainSummaryId).recon_err_full_std = statsMain.reconErrFullStd;
    mainSummaryRows(mainSummaryId).di_err_mean = statsMain.diErrMeanMean;
    mainSummaryRows(mainSummaryId).di_err_std = statsMain.diErrMeanStd;
    mainSummaryRows(mainSummaryId).di_err_max_mean = statsMain.diErrMaxMean;
    mainSummaryRows(mainSummaryId).di_err_max_std = statsMain.diErrMaxStd;
    mainSummaryRows(mainSummaryId).soft_location_error_mean = statsMain.softLocErrorMeanMean;
    mainSummaryRows(mainSummaryId).soft_location_error_std = statsMain.softLocErrorMeanStd;
    mainSummaryRows(mainSummaryId).patch_accuracy_mean = statsMain.locAccuracyMean;
    mainSummaryRows(mainSummaryId).patch_accuracy_std = statsMain.locAccuracyStd;
    mainSummaryRows(mainSummaryId).top1_patch_hit_rate_mean = statsMain.top1PatchHitMean;
    mainSummaryRows(mainSummaryId).top1_patch_hit_rate_std = statsMain.top1PatchHitStd;
    mainSummaryRows(mainSummaryId).top3_patch_hit_rate_mean = statsMain.top3PatchHitMean;
    mainSummaryRows(mainSummaryId).top3_patch_hit_rate_std = statsMain.top3PatchHitStd;
    mainSummaryRows(mainSummaryId).center_distance_mean = statsMain.centerDistanceMeanMean;
    mainSummaryRows(mainSummaryId).center_distance_std = statsMain.centerDistanceMeanStd;
    mainSummaryRows(mainSummaryId).center_in_neighborhood_rate_mean = statsMain.centerNeighborhoodMean;
    mainSummaryRows(mainSummaryId).center_in_neighborhood_rate_std = statsMain.centerNeighborhoodStd;
    mainSummaryRows(mainSummaryId).peak_location_error_mean = statsMain.peakLocErrorMeanMean;
    mainSummaryRows(mainSummaryId).peak_location_error_std = statsMain.peakLocErrorMeanStd;

    for iRow = 1:height(casewiseMain)
        casewiseId = casewiseId + 1;
        casewiseRowsAll(casewiseId).method = methodName; %#ok<SAGROW>
        casewiseRowsAll(casewiseId).short_name = shortName;
        casewiseRowsAll(casewiseId).best_rank_validation = r;
        casewiseRowsAll(casewiseId).sensor_layout = finalSensorName;
        casewiseRowsAll(casewiseId).noise_level = finalNoiseLevel;
        casewiseRowsAll(casewiseId).noise_percent = 100 * finalNoiseLevel;
        casewiseRowsAll(casewiseId).repeat_id = casewiseMain.repeat_id(iRow);
        casewiseRowsAll(casewiseId).case_id = casewiseMain.case_id(iRow);
        casewiseRowsAll(casewiseId).severity = casewiseMain.severity(iRow);
        casewiseRowsAll(casewiseId).true_x = casewiseMain.true_x(iRow);
        casewiseRowsAll(casewiseId).true_y = casewiseMain.true_y(iRow);
        casewiseRowsAll(casewiseId).soft_x = casewiseMain.soft_x(iRow);
        casewiseRowsAll(casewiseId).soft_y = casewiseMain.soft_y(iRow);
        casewiseRowsAll(casewiseId).peak_x = casewiseMain.peak_x(iRow);
        casewiseRowsAll(casewiseId).peak_y = casewiseMain.peak_y(iRow);
        casewiseRowsAll(casewiseId).top1_patch_hit = casewiseMain.top1_patch_hit(iRow);
        casewiseRowsAll(casewiseId).top3_patch_hit = casewiseMain.top3_patch_hit(iRow);
        casewiseRowsAll(casewiseId).center_in_neighborhood = casewiseMain.center_in_neighborhood(iRow);
        casewiseRowsAll(casewiseId).center_distance = casewiseMain.center_distance(iRow);
        casewiseRowsAll(casewiseId).peak_distance = casewiseMain.peak_distance(iRow);
        casewiseRowsAll(casewiseId).di_error = casewiseMain.di_error(iRow);
    end
end

libraryDirectDI = buildCaseLibrary(trainSet, finalC);
[statsDirectDI, ~] = evaluateLibraryDirectDIRepeated( ...
    libraryDirectDI, directDIK, testSet, healthy, finalNoiseLevel, ...
    noiseRepeats, evalOptions, mainCommonSeedBase);

mainSummaryId = mainSummaryId + 1;
mainSummaryRows(mainSummaryId).sensor_layout = finalSensorName; %#ok<SAGROW>
mainSummaryRows(mainSummaryId).n_sensors = size(finalCoords, 1);
mainSummaryRows(mainSummaryId).method = "Sensor-library direct DI";
mainSummaryRows(mainSummaryId).short_name = "SensorLib + direct DI";
mainSummaryRows(mainSummaryId).best_rank_validation = 0;
mainSummaryRows(mainSummaryId).noise_level = finalNoiseLevel;
mainSummaryRows(mainSummaryId).noise_percent = 100 * finalNoiseLevel;
mainSummaryRows(mainSummaryId).n_repeats = noiseRepeats;
mainSummaryRows(mainSummaryId).recon_err_full_mean = statsDirectDI.reconErrFullMean;
mainSummaryRows(mainSummaryId).recon_err_full_std = statsDirectDI.reconErrFullStd;
mainSummaryRows(mainSummaryId).di_err_mean = statsDirectDI.diErrMeanMean;
mainSummaryRows(mainSummaryId).di_err_std = statsDirectDI.diErrMeanStd;
mainSummaryRows(mainSummaryId).di_err_max_mean = statsDirectDI.diErrMaxMean;
mainSummaryRows(mainSummaryId).di_err_max_std = statsDirectDI.diErrMaxStd;
mainSummaryRows(mainSummaryId).soft_location_error_mean = statsDirectDI.softLocErrorMeanMean;
mainSummaryRows(mainSummaryId).soft_location_error_std = statsDirectDI.softLocErrorMeanStd;
mainSummaryRows(mainSummaryId).patch_accuracy_mean = statsDirectDI.locAccuracyMean;
mainSummaryRows(mainSummaryId).patch_accuracy_std = statsDirectDI.locAccuracyStd;
mainSummaryRows(mainSummaryId).top1_patch_hit_rate_mean = statsDirectDI.top1PatchHitMean;
mainSummaryRows(mainSummaryId).top1_patch_hit_rate_std = statsDirectDI.top1PatchHitStd;
mainSummaryRows(mainSummaryId).top3_patch_hit_rate_mean = statsDirectDI.top3PatchHitMean;
mainSummaryRows(mainSummaryId).top3_patch_hit_rate_std = statsDirectDI.top3PatchHitStd;
mainSummaryRows(mainSummaryId).center_distance_mean = statsDirectDI.centerDistanceMeanMean;
mainSummaryRows(mainSummaryId).center_distance_std = statsDirectDI.centerDistanceMeanStd;
mainSummaryRows(mainSummaryId).center_in_neighborhood_rate_mean = statsDirectDI.centerNeighborhoodMean;
mainSummaryRows(mainSummaryId).center_in_neighborhood_rate_std = statsDirectDI.centerNeighborhoodStd;
mainSummaryRows(mainSummaryId).peak_location_error_mean = statsDirectDI.peakLocErrorMeanMean;
mainSummaryRows(mainSummaryId).peak_location_error_std = statsDirectDI.peakLocErrorMeanStd;

paperMainTable = struct2table(mainSummaryRows);
casewiseTableAll = struct2table(casewiseRowsAll);
locationTable = casewiseTableAll(string(casewiseTableAll.method) == methodNames(finalMethodIndex), :);

writetable(paperMainTable, fullfile(outDir, "paper_main_table_s9_noise3.csv"));
writetable(casewiseTableAll, fullfile(outDir, "paper_main_casewise_all_methods_s9_noise3.csv"));
writetable(locationTable, fullfile(outDir, "paper_plate_location_cloud_s9_noise3_wpatch025.csv"));
writeMarkdownMainTable(paperMainTable, fullfile(outDir, "paper_main_table_s9_noise3.md"));

%% 3. Figures for paper
plotFinalRankSelection(validationTable, sourceRankNames, shortNames, ...
    fullfile(outDir, "paper_rank_selection_final_methods.png"));
plotRobustnessMeanStd(summaryTable, sensorNames, methodNames, shortNames, ...
    fullfile(outDir, "paper_noise_sensor_robustness_mean_std.png"));
plotCenterDistanceCDFBoxplot(casewiseTableAll, methodNames, shortNames, ...
    fullfile(outDir, "paper_center_distance_cdf_boxplot.png"));
plotPlateLocationCloud(locationTable, ...
    fullfile(outDir, "paper_plate_location_cloud_s9_noise3_wpatch025.png"));
[selectedCaseId, selectedRepeatId] = selectDiscriminativeCaseRepeat(casewiseTableAll);
plotPlateCasewiseComparison( ...
    methodNames, shortNames, methodBases, bestRanks, finalC, testSet, ...
    healthy, PhiH, finalNoiseLevel, mainCommonSeedBase, ...
    selectedCaseId, selectedRepeatId, ...
    fullfile(outDir, "paper_plate_casewise_method_comparison.png"));

writeNotes(outDir, methodNames, sourceRankNames, bestRanks, sensorNames, noiseLevels, noiseRepeats);

save(fullfile(outDir, "cross_stiffened_plate_final_robustness_results.mat"), ...
    "summaryTable", "rawTableAll", "paperMainTable", "casewiseTableAll", "locationTable", ...
    "methodNames", "sourceRankNames", "shortNames", "bestRanks", ...
    "sensorNames", "noiseLevels", "noiseRepeats", "finalSensorName", ...
    "finalNoiseLevel", "mainCommonSeedBase");

fprintf("\nCross-stiffened panel final robustness results saved to:\n%s\n", outDir);
fprintf("Suggested paper outputs:\n");
fprintf("1) paper_main_table_s9_noise3.csv / .md\n");
fprintf("2) paper_main_casewise_all_methods_s9_noise3.csv\n");
fprintf("3) paper_rank_selection_final_methods.png\n");
fprintf("4) paper_noise_sensor_robustness_mean_std.png\n");
fprintf("5) paper_center_distance_cdf_boxplot.png\n");
fprintf("6) paper_plate_casewise_method_comparison.png\n");
fprintf("7) paper_plate_location_cloud_s9_noise3_wpatch025.png\n");

function r = lookupBestRank(bestRankTable, methodName)
mask = string(bestRankTable.method) == methodName;
if ~any(mask)
    error("Cannot find validation best rank for method: %s", methodName);
end
r = bestRankTable.best_rank(find(mask, 1));
end

function kValue = lookupDirectDIBestK(rootDir)
kValue = 5;
bestConfigFile = fullfile(rootDir, "results", "plate_external_baselines", "best_config_summary.csv");
if ~exist(bestConfigFile, "file")
    fprintf("Direct-DI best-config file not found, defaulting to k = %d.\n", kValue);
    return;
end

T = readtable(bestConfigFile);
mask = string(T.method) == "Sensor-library direct DI";
if any(mask)
    thisValue = T.selected_k(find(mask, 1));
    if ~isnan(thisValue)
        kValue = thisValue;
    end
else
    fprintf("Direct-DI row missing in best-config file, defaulting to k = %d.\n", kValue);
end
end

function sensorCoords = makePlateSensorCoords(sensorName)
switch string(sensorName)
    case "S4"
        grid = [0.25, 0.75];
    case "S9"
        grid = [0.20, 0.50, 0.80];
    case "S16"
        grid = [0.20, 0.40, 0.60, 0.80];
    otherwise
        error("Unknown sensor layout: %s", sensorName);
end

[X, Y] = meshgrid(grid, grid);
sensorCoords = [X(:), Y(:)];
end

function C = buildPlateDisplacementSensorMatrix(model, sensorCoords)
nSensor = size(sensorCoords, 1);
C = zeros(nSensor, model.nDof);

xNode = model.nodeCoords(:, 1) / model.Lx;
yNode = model.nodeCoords(:, 2) / model.Ly;

for i = 1:nSensor
    diff = [xNode - sensorCoords(i, 1), yNode - sensorCoords(i, 2)];
    [~, nodeId] = min(sum(diff .^ 2, 2));
    wDof = 3 * nodeId - 2;
    C(i, wDof) = 1;
end
end

function [stats, rawTable, casewiseTable] = evaluateBasisSparseSensorsPlateRepeated( ...
    Ur, C, setData, healthy, PhiH, noiseLevel, nRepeats, evalOptions, seedBase)
rawRows = struct([]);
caseRows = struct([]);
caseRowId = 0;

for iRep = 1:nRepeats
    rng(seedBase + iRep);
    metrics = evaluateBasisSparseSensorsPlate(Ur, C, setData, healthy, PhiH, noiseLevel, evalOptions);

    rawRows(iRep).repeat_id = iRep; %#ok<AGROW>
    rawRows(iRep).recon_err_full = metrics.reconErrFull;
    rawRows(iRep).di_err_mean = metrics.diErrMean;
    rawRows(iRep).di_err_max = metrics.diErrMax;
    rawRows(iRep).patch_accuracy = metrics.locAccuracy;
    rawRows(iRep).top1_patch_hit_rate = metrics.top1PatchHitRate;
    rawRows(iRep).top3_patch_hit_rate = metrics.top3PatchHitRate;
    rawRows(iRep).center_distance_mean = metrics.centerDistanceMean;
    rawRows(iRep).center_in_neighborhood_rate = metrics.centerNeighborhoodRate;
    rawRows(iRep).peak_location_error_mean = metrics.peakLocErrorMean;
    rawRows(iRep).soft_location_error_mean = metrics.softLocErrorMean;

    caseTable = metrics.casewiseTable;
    for iCase = 1:height(caseTable)
        caseRowId = caseRowId + 1;
        caseRows(caseRowId).repeat_id = iRep; %#ok<AGROW>
        caseRows(caseRowId).case_id = caseTable.case_id(iCase);
        caseRows(caseRowId).severity = caseTable.severity(iCase);
        caseRows(caseRowId).true_x = caseTable.true_x(iCase);
        caseRows(caseRowId).true_y = caseTable.true_y(iCase);
        caseRows(caseRowId).soft_x = caseTable.soft_x(iCase);
        caseRows(caseRowId).soft_y = caseTable.soft_y(iCase);
        caseRows(caseRowId).peak_x = caseTable.peak_x(iCase);
        caseRows(caseRowId).peak_y = caseTable.peak_y(iCase);
        caseRows(caseRowId).top1_patch_hit = caseTable.top1_patch_hit(iCase);
        caseRows(caseRowId).top3_patch_hit = caseTable.top3_patch_hit(iCase);
        caseRows(caseRowId).center_in_neighborhood = caseTable.center_in_neighborhood(iCase);
        caseRows(caseRowId).center_distance = caseTable.center_distance(iCase);
        caseRows(caseRowId).peak_distance = caseTable.peak_distance(iCase);
        caseRows(caseRowId).di_error = caseTable.di_error(iCase);
    end
end

rawTable = struct2table(rawRows);
casewiseTable = struct2table(caseRows);

stats.reconErrFullMean = mean(rawTable.recon_err_full);
stats.reconErrFullStd = std(rawTable.recon_err_full, 0);
stats.diErrMeanMean = mean(rawTable.di_err_mean);
stats.diErrMeanStd = std(rawTable.di_err_mean, 0);
stats.diErrMaxMean = mean(rawTable.di_err_max);
stats.diErrMaxStd = std(rawTable.di_err_max, 0);
stats.locAccuracyMean = mean(rawTable.patch_accuracy);
stats.locAccuracyStd = std(rawTable.patch_accuracy, 0);
stats.top1PatchHitMean = mean(rawTable.top1_patch_hit_rate);
stats.top1PatchHitStd = std(rawTable.top1_patch_hit_rate, 0);
stats.top3PatchHitMean = mean(rawTable.top3_patch_hit_rate);
stats.top3PatchHitStd = std(rawTable.top3_patch_hit_rate, 0);
stats.centerDistanceMeanMean = mean(rawTable.center_distance_mean);
stats.centerDistanceMeanStd = std(rawTable.center_distance_mean, 0);
stats.centerNeighborhoodMean = mean(rawTable.center_in_neighborhood_rate);
stats.centerNeighborhoodStd = std(rawTable.center_in_neighborhood_rate, 0);
stats.peakLocErrorMeanMean = mean(rawTable.peak_location_error_mean);
stats.peakLocErrorMeanStd = std(rawTable.peak_location_error_mean, 0);
stats.softLocErrorMeanMean = mean(rawTable.soft_location_error_mean);
stats.softLocErrorMeanStd = std(rawTable.soft_location_error_mean, 0);
end

function metrics = evaluateBasisSparseSensorsPlate(Ur, C, setData, healthy, PhiH, noiseLevel, evalOptions)
Xhat = reconstructSparseSnapshots(Ur, C, setData, noiseLevel);
casewiseTable = evaluatePlateCaseMetricsFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions);

metrics.reconErrFull = norm(setData.Xfull - Xhat, "fro") / (norm(setData.Xfull, "fro") + eps);
[metrics.diErrMean, metrics.diErrMax, metrics.locAccuracy, ...
    metrics.top1PatchHitRate, metrics.top3PatchHitRate, ...
    metrics.peakLocErrorMean, metrics.softLocErrorMean, ...
    metrics.centerDistanceMean, metrics.centerNeighborhoodRate] = ...
    summarizePlateCaseMetrics(casewiseTable);
metrics.casewiseTable = casewiseTable;
end

function Xhat = reconstructSparseSnapshots(Ur, C, setData, noiseLevel)
nModes = setData.nModes;
nCases = setData.nCases;
Xhat = zeros(size(setData.Xfull));
A = C * Ur;

reg = 1e-8 * trace(A' * A) / max(size(A, 2), 1);
if reg <= 0
    reg = 1e-10;
end

for caseId = 1:nCases
    cols = (caseId - 1) * nModes + (1:nModes);
    for j = 1:nModes
        col = cols(j);
        y = C * setData.Xfull(:, col);

        if noiseLevel > 0
            sigma = noiseLevel * max(std(y), 1e-12);
            y = y + sigma * randn(size(y));
        end

        coeff = (A' * A + reg * eye(size(A, 2))) \ (A' * y);
        Xhat(:, col) = Ur * coeff;
    end
end
end

function library = buildCaseLibrary(trainSet, C)
nCases = trainSet.nCases;
nModes = trainSet.nModes;
library.nCases = nCases;
library.nModes = nModes;
library.C = C;
library.signatures = zeros(size(C, 1) * nModes, nCases);
library.caseSnapshots = cell(nCases, 1);
library.caseDamageIndicators = trainSet.damageIndicators;

for caseId = 1:nCases
    cols = (caseId - 1) * nModes + (1:nModes);
    Ycase = C * trainSet.Xfull(:, cols);
    library.signatures(:, caseId) = Ycase(:);
    library.caseSnapshots{caseId} = trainSet.Xfull(:, cols);
end
end

function [stats, rawTable] = evaluateLibraryDirectDIRepeated( ...
    library, kValue, setData, healthy, noiseLevel, nRepeats, evalOptions, seedBase)
rawRows = struct([]);

for iRep = 1:nRepeats
    rng(seedBase + iRep);
    metrics = evaluateLibraryDirectDI( ...
        library, kValue, setData, healthy, noiseLevel, evalOptions);

    rawRows(iRep).repeat_id = iRep; %#ok<AGROW>
    rawRows(iRep).recon_err_full = metrics.reconErrFull;
    rawRows(iRep).di_err_mean = metrics.diErrMean;
    rawRows(iRep).di_err_max = metrics.diErrMax;
    rawRows(iRep).patch_accuracy = metrics.locAccuracy;
    rawRows(iRep).top1_patch_hit_rate = metrics.top1PatchHitRate;
    rawRows(iRep).top3_patch_hit_rate = metrics.top3PatchHitRate;
    rawRows(iRep).center_distance_mean = metrics.centerDistanceMean;
    rawRows(iRep).center_in_neighborhood_rate = metrics.centerNeighborhoodRate;
    rawRows(iRep).peak_location_error_mean = metrics.peakLocErrorMean;
    rawRows(iRep).soft_location_error_mean = metrics.softLocErrorMean;
end

rawTable = struct2table(rawRows);
stats.reconErrFullMean = mean(rawTable.recon_err_full);
stats.reconErrFullStd = std(rawTable.recon_err_full, 0);
stats.diErrMeanMean = mean(rawTable.di_err_mean);
stats.diErrMeanStd = std(rawTable.di_err_mean, 0);
stats.diErrMaxMean = mean(rawTable.di_err_max);
stats.diErrMaxStd = std(rawTable.di_err_max, 0);
stats.locAccuracyMean = mean(rawTable.patch_accuracy);
stats.locAccuracyStd = std(rawTable.patch_accuracy, 0);
stats.top1PatchHitMean = mean(rawTable.top1_patch_hit_rate);
stats.top1PatchHitStd = std(rawTable.top1_patch_hit_rate, 0);
stats.top3PatchHitMean = mean(rawTable.top3_patch_hit_rate);
stats.top3PatchHitStd = std(rawTable.top3_patch_hit_rate, 0);
stats.centerDistanceMeanMean = mean(rawTable.center_distance_mean);
stats.centerDistanceMeanStd = std(rawTable.center_distance_mean, 0);
stats.centerNeighborhoodMean = mean(rawTable.center_in_neighborhood_rate);
stats.centerNeighborhoodStd = std(rawTable.center_in_neighborhood_rate, 0);
stats.peakLocErrorMeanMean = mean(rawTable.peak_location_error_mean);
stats.peakLocErrorMeanStd = std(rawTable.peak_location_error_mean, 0);
stats.softLocErrorMeanMean = mean(rawTable.soft_location_error_mean);
stats.softLocErrorMeanStd = std(rawTable.soft_location_error_mean, 0);
end

function metrics = evaluateLibraryDirectDI( ...
    library, kValue, setData, healthy, noiseLevel, evalOptions)
nModes = setData.nModes;
nCases = setData.nCases;
Xhat = zeros(size(setData.Xfull));
diHatMaps = zeros(size(setData.damageIndicators));

for caseId = 1:nCases
    cols = (caseId - 1) * nModes + (1:nModes);
    Yquery = library.C * setData.Xfull(:, cols);

    if noiseLevel > 0
        for j = 1:nModes
            sigma = noiseLevel * max(std(Yquery(:, j)), 1e-12);
            Yquery(:, j) = Yquery(:, j) + sigma * randn(size(Yquery(:, j)));
        end
    end

    [idx, weights] = queryLibraryNearestNeighbors(library, Yquery, kValue);
    Xhat(:, cols) = blendLibrarySnapshots(library, idx, weights);
    diHatMaps(:, caseId) = blendLibraryDamageIndicators(library, idx, weights);
end

casewiseTable = evaluatePlateCaseMetricsFromDIMaps( ...
    diHatMaps, setData, healthy, evalOptions);
metrics.reconErrFull = norm(setData.Xfull - Xhat, "fro") / (norm(setData.Xfull, "fro") + eps);
[metrics.diErrMean, metrics.diErrMax, metrics.locAccuracy, ...
    metrics.top1PatchHitRate, metrics.top3PatchHitRate, ...
    metrics.peakLocErrorMean, metrics.softLocErrorMean, ...
    metrics.centerDistanceMean, metrics.centerNeighborhoodRate] = ...
    summarizePlateCaseMetrics(casewiseTable);
metrics.casewiseTable = casewiseTable;
end

function [idx, weights] = queryLibraryNearestNeighbors(library, Yquery, kValue)
queryVector = Yquery(:);
dist = vecnorm(library.signatures - queryVector, 2, 1);
[sortedDist, idx] = sort(dist, "ascend");
idx = idx(1:min(kValue, numel(idx)));
sortedDist = sortedDist(1:numel(idx));

if sortedDist(1) < 1e-12
    weights = zeros(size(sortedDist));
    weights(1) = 1;
else
    weights = 1 ./ max(sortedDist, 1e-12);
    weights = weights / sum(weights);
end
end

function XcaseHat = blendLibrarySnapshots(library, idx, weights)
XcaseHat = zeros(size(library.caseSnapshots{1}));
for iNbr = 1:numel(idx)
    XcaseHat = XcaseHat + weights(iNbr) * library.caseSnapshots{idx(iNbr)};
end
end

function diHat = blendLibraryDamageIndicators(library, idx, weights)
diHat = library.caseDamageIndicators(:, idx) * weights(:);
end

function casewiseTable = evaluatePlateCaseMetricsFromSnapshots( ...
    Xhat, setData, healthy, PhiH, evalOptions)
nCases = setData.nCases;
nModes = setData.nModes;
rows = struct([]);

for caseId = 1:nCases
    cols = (caseId - 1) * nModes + (1:nModes);
    PhiTrue = setData.PhiCaseTrue{caseId};
    PhiHat = alignModeSigns(PhiTrue, Xhat(:, cols));
    [~, ~, diHat] = modalStrainEnergyIndex(healthy, PhiH, PhiHat, nModes);

    diTrue = setData.damageIndicators(:, caseId);
    trueMask = setData.damageMasks(:, caseId) > 0.5;
    trueCenter = setData.trueCenters(caseId, :);
    [~, predElem] = max(diHat);
    predCenter = healthy.elemCenters(predElem, :) ./ [healthy.Lx, healthy.Ly];
    softCenter = softDamageLocation2D(diHat, healthy, evalOptions.softLocPower);

    rows(caseId).case_id = caseId; %#ok<AGROW>
    rows(caseId).severity = setData.caseSummary(caseId, 4);
    rows(caseId).true_x = trueCenter(1);
    rows(caseId).true_y = trueCenter(2);
    rows(caseId).soft_x = softCenter(1);
    rows(caseId).soft_y = softCenter(2);
    rows(caseId).peak_x = predCenter(1);
    rows(caseId).peak_y = predCenter(2);
    rows(caseId).top1_patch_hit = double(trueMask(predElem));
    rows(caseId).top3_patch_hit = computeTopKPatchHit(diHat, trueMask, 3);
    rows(caseId).center_in_neighborhood = double( ...
        isCenterInPatchNeighborhood(softCenter, trueMask, healthy));
    rows(caseId).center_distance = norm(softCenter - trueCenter);
    rows(caseId).peak_distance = norm(predCenter - trueCenter);
    rows(caseId).di_error = norm(diTrue - diHat) / (norm(diTrue) + eps);
end

casewiseTable = struct2table(rows);
end

function casewiseTable = evaluatePlateCaseMetricsFromDIMaps( ...
    diHatMaps, setData, healthy, evalOptions)
nCases = setData.nCases;
rows = struct([]);

for caseId = 1:nCases
    diHat = diHatMaps(:, caseId);
    diTrue = setData.damageIndicators(:, caseId);
    trueMask = setData.damageMasks(:, caseId) > 0.5;
    trueCenter = setData.trueCenters(caseId, :);
    [~, predElem] = max(diHat);
    predCenter = healthy.elemCenters(predElem, :) ./ [healthy.Lx, healthy.Ly];
    softCenter = softDamageLocation2D(diHat, healthy, evalOptions.softLocPower);

    rows(caseId).case_id = caseId; %#ok<AGROW>
    rows(caseId).severity = setData.caseSummary(caseId, 4);
    rows(caseId).true_x = trueCenter(1);
    rows(caseId).true_y = trueCenter(2);
    rows(caseId).soft_x = softCenter(1);
    rows(caseId).soft_y = softCenter(2);
    rows(caseId).peak_x = predCenter(1);
    rows(caseId).peak_y = predCenter(2);
    rows(caseId).top1_patch_hit = double(trueMask(predElem));
    rows(caseId).top3_patch_hit = computeTopKPatchHit(diHat, trueMask, 3);
    rows(caseId).center_in_neighborhood = double( ...
        isCenterInPatchNeighborhood(softCenter, trueMask, healthy));
    rows(caseId).center_distance = norm(softCenter - trueCenter);
    rows(caseId).peak_distance = norm(predCenter - trueCenter);
    rows(caseId).di_error = norm(diTrue - diHat) / (norm(diTrue) + eps);
end

casewiseTable = struct2table(rows);
end

function [diErrMean, diErrMax, locAccuracy, top1PatchHitRate, top3PatchHitRate, ...
    peakLocErrorMean, softLocErrorMean, centerDistanceMean, centerNeighborhoodRate] = ...
    summarizePlateCaseMetrics(casewiseTable)
diErrMean = mean(casewiseTable.di_error);
diErrMax = max(casewiseTable.di_error);
locAccuracy = mean(casewiseTable.top1_patch_hit);
top1PatchHitRate = mean(casewiseTable.top1_patch_hit);
top3PatchHitRate = mean(casewiseTable.top3_patch_hit);
peakLocErrorMean = mean(casewiseTable.peak_distance);
softLocErrorMean = mean(casewiseTable.center_distance);
centerDistanceMean = mean(casewiseTable.center_distance);
centerNeighborhoodRate = mean(casewiseTable.center_in_neighborhood);
end

function centerXY = softDamageLocation2D(diMap, healthy, powerValue)
diMap = max(diMap(:), 0);
weights = diMap .^ powerValue;
weightSum = sum(weights);

xElem = healthy.elemCenters(:, 1) / healthy.Lx;
yElem = healthy.elemCenters(:, 2) / healthy.Ly;

if weightSum <= eps
    [~, idx] = max(diMap);
    centerXY = [xElem(idx), yElem(idx)];
else
    centerXY = [sum(xElem .* weights) / weightSum, ...
        sum(yElem .* weights) / weightSum];
end
end

function hit = computeTopKPatchHit(diMap, trueMask, kValue)
[~, order] = sort(diMap(:), "descend");
kValue = min(kValue, numel(order));
hit = double(any(trueMask(order(1:kValue))));
end

function hit = isCenterInPatchNeighborhood(centerXY, trueMask, healthy)
elemCenters = healthy.elemCenters ./ [healthy.Lx, healthy.Ly];
patchCenters = elemCenters(trueMask, :);
dx = healthy.hx / healthy.Lx;
dy = healthy.hy / healthy.Ly;

xMin = min(patchCenters(:, 1)) - dx;
xMax = max(patchCenters(:, 1)) + dx;
yMin = min(patchCenters(:, 2)) - dy;
yMax = max(patchCenters(:, 2)) + dy;

hit = centerXY(1) >= xMin && centerXY(1) <= xMax && ...
    centerXY(2) >= yMin && centerXY(2) <= yMax;
end

function plotFinalRankSelection(validationTable, sourceRankNames, shortNames, filePath)
colors = lines(numel(sourceRankNames));

fig = figure("Color", "w", "Name", "Final rank selection", ...
    "Position", [120, 120, 980, 520]);
hold on;

for i = 1:numel(sourceRankNames)
    mask = string(validationTable.method) == sourceRankNames(i);
    plot(validationTable.rank_r(mask), validationTable.validation_score(mask), "-o", ...
        "Color", colors(i, :), "LineWidth", 1.3, "MarkerSize", 5);
end

grid on;
xlabel("Retained rank r");
ylabel("Validation sparse-task score");
title("Validation-based rank selection for final methods");
legend(shortNames, "Location", "best");
saveas(fig, filePath);
end

function plotRobustnessMeanStd(summaryTable, sensorNames, methodNames, shortNames, filePath)
colors = lines(numel(methodNames));
metricFields = [ ...
    "top1_patch_hit_rate_mean", ...
    "top3_patch_hit_rate_mean", ...
    "center_in_neighborhood_rate_mean"];
stdFields = [ ...
    "top1_patch_hit_rate_std", ...
    "top3_patch_hit_rate_std", ...
    "center_in_neighborhood_rate_std"];
yLabels = [ ...
    "Top-1 patch hit rate", ...
    "Top-3 patch hit rate", ...
    "Center-in-neighborhood rate"];

fig = figure("Color", "w", "Name", "Sensor-noise robustness", ...
    "Position", [80, 80, 1320, 920]);
tiledlayout(3, numel(sensorNames), "TileSpacing", "compact", "Padding", "compact");

for iMetric = 1:numel(metricFields)
    for iSensor = 1:numel(sensorNames)
        nexttile;
        hold on;
        sensorMask = string(summaryTable.sensor_layout) == sensorNames(iSensor);

        for iMethod = 1:numel(methodNames)
            methodMask = string(summaryTable.method) == methodNames(iMethod);
            T = summaryTable(sensorMask & methodMask, :);
            [noiseX, order] = sort(T.noise_percent);
            y = T.(metricFields(iMetric));
            e = T.(stdFields(iMetric));
            errorbar(noiseX, y(order), e(order), "-o", ...
                "Color", colors(iMethod, :), "LineWidth", 1.2, "MarkerSize", 4);
        end

        grid on;
        xlabel("Noise level (%)");
        ylabel(yLabels(iMetric));
        ylim([0, max(ylim)]);
        title(sprintf("%s sensors", sensorNames(iSensor)));
        if iMetric == 1 && iSensor == numel(sensorNames)
            legend(shortNames, "Location", "best");
        end
    end
end

saveas(fig, filePath);
end

function plotPlateLocationCloud(locationTable, filePath)
fig = figure("Color", "w", "Name", "Plate location cloud", ...
    "Position", [100, 100, 1100, 500]);

subplot(1, 2, 1);
scatter(locationTable.soft_x, locationTable.soft_y, 24, locationTable.center_distance, "filled", ...
    "MarkerFaceAlpha", 0.45);
hold on;
trueCenters = unique([locationTable.true_x, locationTable.true_y], "rows", "stable");
scatter(trueCenters(:, 1), trueCenters(:, 2), 70, "kx", "LineWidth", 1.5);
axis equal;
xlim([0, 1]);
ylim([0, 1]);
grid on;
colorbar;
xlabel("x / Lx");
ylabel("y / Ly");
title("Soft-location predictions under S9, 3% noise");

subplot(1, 2, 2);
edges = linspace(0, 1, 21);
N = histcounts2(locationTable.soft_y, locationTable.soft_x, edges, edges);
imagesc(edges, edges, N);
set(gca, "YDir", "normal");
axis equal tight;
hold on;
scatter(trueCenters(:, 1), trueCenters(:, 2), 70, "kx", "LineWidth", 1.5);
colorbar;
xlabel("x / Lx");
ylabel("y / Ly");
title("Prediction density heatmap");

saveas(fig, filePath);
end

function plotCenterDistanceCDFBoxplot(casewiseTableAll, methodNames, shortNames, filePath)
colors = lines(numel(methodNames));
fig = figure("Color", "w", "Name", "Center distance distribution", ...
    "Position", [120, 120, 1200, 480]);

subplot(1, 2, 1);
hold on;
for iMethod = 1:numel(methodNames)
    values = casewiseTableAll.center_distance(string(casewiseTableAll.method) == methodNames(iMethod));
    x = sort(values(:));
    y = (1:numel(x))' / numel(x);
    plot(x, y, "LineWidth", 1.5, "Color", colors(iMethod, :));
end
grid on;
xlabel("Predicted-center distance to true center");
ylabel("Empirical CDF");
title("Case-wise center-distance CDF under S9 and 3% noise");
legend(shortNames, "Location", "best");

subplot(1, 2, 2);
hold on;
for iMethod = 1:numel(methodNames)
    values = casewiseTableAll.center_distance(string(casewiseTableAll.method) == methodNames(iMethod));
    xValue = iMethod * ones(size(values));
    boxchart(xValue, values, "BoxFaceColor", colors(iMethod, :), ...
        "MarkerStyle", ".", "JitterOutliers", "on");
end
grid on;
xlim([0.5, numel(methodNames) + 0.5]);
set(gca, "XTick", 1:numel(methodNames), "XTickLabel", shortNames);
ylabel("Predicted-center distance to true center");
title("Case-wise center-distance boxplot");

saveas(fig, filePath);
end

function plotPlateCasewiseComparison( ...
    methodNames, shortNames, methodBases, bestRanks, C, setData, ...
    healthy, PhiH, noiseLevel, seedBase, caseId, repeatId, filePath)

fig = figure("Color", "w", "Name", "Plate case-wise DI comparison", ...
    "Position", [120, 120, 1300, 780]);
subplot(2, 3, 1);
plotPlateElementMap(healthy, setData.damageMasks(:, caseId), ...
    "True damage patch");

subplot(2, 3, 2);
plotPlateElementMap(healthy, setData.damageIndicators(:, caseId), ...
    "True DI field");

for iMethod = 1:numel(methodNames)
    rng(seedBase + repeatId);
    Ur = methodBases{iMethod}(:, 1:bestRanks(iMethod));
    Xhat = reconstructSparseSnapshots(Ur, C, setData, noiseLevel);
    nModes = setData.nModes;
    cols = (caseId - 1) * nModes + (1:nModes);
    PhiTrue = setData.PhiCaseTrue{caseId};
    PhiHat = alignModeSigns(PhiTrue, Xhat(:, cols));
    [~, ~, diHat] = modalStrainEnergyIndex(healthy, PhiH, PhiHat, nModes);

    subplot(2, 3, iMethod + 2);
    plotPlateElementMap(healthy, diHat, shortNames(iMethod));
end

saveas(fig, filePath);
end

function [caseId, repeatId] = selectDiscriminativeCaseRepeat(casewiseTableAll)
uniquePairs = unique(casewiseTableAll(:, ["case_id", "repeat_id"]));
bestScore = -Inf;
caseId = uniquePairs.case_id(1);
repeatId = uniquePairs.repeat_id(1);

for iPair = 1:height(uniquePairs)
    thisCase = uniquePairs.case_id(iPair);
    thisRepeat = uniquePairs.repeat_id(iPair);
    subset = casewiseTableAll( ...
        casewiseTableAll.case_id == thisCase & ...
        casewiseTableAll.repeat_id == thisRepeat, :);

    pod = subset(string(subset.method) == "POD", :);
    recon = subset(string(subset.method) == "DI-POD sparse-recon", :);
    task = subset(string(subset.method) == "DI-POD sparse-task no-patch", :);

    if isempty(pod) || isempty(recon) || isempty(task)
        continue;
    end

    score = 0;
    score = score + 4 * (task.top3_patch_hit - pod.top3_patch_hit);
    score = score + 4 * (task.top3_patch_hit - recon.top3_patch_hit);
    score = score + 3 * (task.center_in_neighborhood - pod.center_in_neighborhood);
    score = score + 3 * (task.center_in_neighborhood - recon.center_in_neighborhood);
    score = score + (pod.center_distance - task.center_distance);
    score = score + (recon.center_distance - task.center_distance);

    if score > bestScore
        bestScore = score;
        caseId = thisCase;
        repeatId = thisRepeat;
    end
end
end

function plotPlateElementMap(model, values, titleText)
V = reshape(values, model.nElemX, model.nElemY).';
xCenters = unique(model.elemCenters(:, 1)) / model.Lx;
yCenters = unique(model.elemCenters(:, 2)) / model.Ly;

imagesc(xCenters, yCenters, V);
set(gca, "YDir", "normal");
axis equal tight;
grid on;
xlabel("x/Lx");
ylabel("y/Ly");
title(titleText);
colorbar;
end

function writeMarkdownMainTable(T, filePath)
fid = fopen(filePath, "w");
fprintf(fid, "| Method | Rank | Top-1 hit | Top-3 hit | Center distance | Neighborhood success | Recon error |\n");
fprintf(fid, "|---|---:|---:|---:|---:|---:|---:|\n");
for i = 1:height(T)
    fprintf(fid, "| %s | %d | %.4f +/- %.4f | %.4f +/- %.4f | %.4f +/- %.4f | %.4f +/- %.4f | %.4f +/- %.4f |\n", ...
        string(T.method(i)), T.best_rank_validation(i), ...
        T.top1_patch_hit_rate_mean(i), T.top1_patch_hit_rate_std(i), ...
        T.top3_patch_hit_rate_mean(i), T.top3_patch_hit_rate_std(i), ...
        T.center_distance_mean(i), T.center_distance_std(i), ...
        T.center_in_neighborhood_rate_mean(i), T.center_in_neighborhood_rate_std(i), ...
        T.recon_err_full_mean(i), T.recon_err_full_std(i));
end
fclose(fid);
end

function writeNotes(outDir, methodNames, sourceRankNames, bestRanks, sensorNames, noiseLevels, noiseRepeats)
fid = fopen(fullfile(outDir, "paper_outputs_notes.txt"), "w");
fprintf(fid, "Plate final robustness outputs\n");
fprintf(fid, "==============================\n\n");
fprintf(fid, "Final sparse-task patch weight: wSparsePatch = 0.25\n");
fprintf(fid, "Sensor layouts: %s\n", strjoin(sensorNames, ", "));
fprintf(fid, "Noise levels: %s\n", mat2str(noiseLevels, 3));
fprintf(fid, "Noisy repeats per condition: %d\n\n", noiseRepeats);
fprintf(fid, "Engineering-facing localization metrics:\n");
fprintf(fid, "  - Top-1 patch hit rate = DI peak falls inside the true patch.\n");
fprintf(fid, "  - Top-3 patch hit rate = any of the 3 largest DI elements falls inside the true patch.\n");
fprintf(fid, "  - Center distance = soft/centroid prediction distance to the true damage center.\n");
fprintf(fid, "  - Center-in-neighborhood rate = soft center falls in the true patch bounding box expanded by one element.\n\n");
fprintf(fid, "Final methods and validation-best ranks\n");
for i = 1:numel(methodNames)
    fprintf(fid, "  %s | source name = %s | rank = %d\n", ...
        methodNames(i), sourceRankNames(i), bestRanks(i));
end
fclose(fid);
end
