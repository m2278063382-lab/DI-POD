%RUN_PLATE_EXTERNAL_BASELINE_COMPARISON
% -------------------------------------------------------------------------
% Add stronger external baselines to the plate case and compare them with
% the existing projection-ROM methods under a unified auto-rank /
% same-seed protocol:
%   1) Curv-POD
%   2) Sensor-library recon + MSE
%   3) Sensor-library direct DI
%
% Fairness rules:
%   - Same train / validation / test split
%   - Same sparse sensor layout S9
%   - Same validation noise levels [0, 3%]
%   - Same 3% main-test repeated-noise setup
%   - All methods share the same noise seeds
% -------------------------------------------------------------------------

clear; clc; close all;
rng(101);

%% 0. Paths and source data
rootDir = fileparts(mfilename("fullpath"));
sourceFile = fullfile(rootDir, "results", "plate_sparse_task_objective", ...
    "plate_sparse_task_objective_results.mat");
outDir = fullfile(rootDir, "results", "plate_external_baselines");
if ~exist(outDir, "dir")
    mkdir(outDir);
end

if ~exist(sourceFile, "file")
    error("Missing source file: %s. Run run_plate_sparse_task_objective.m first.", sourceFile);
end

data = load(sourceFile, ...
    "params", "healthy", "PhiH", ...
    "trainSet", "valSet", "testSet", ...
    "Bscaled", "evalOptions", ...
    "UPOD", "UDIPOD_sparseRecon", ...
    "UDIPOD_sparseTaskNoPatch", "UDIPOD_sparseTaskFull");

params = data.params;
healthy = data.healthy;
PhiH = data.PhiH;
trainSet = data.trainSet;
valSet = data.valSet;
testSet = data.testSet;
Bscaled = data.Bscaled;
evalOptions = data.evalOptions;
UPOD = data.UPOD;
UDIPOD_sparseRecon = data.UDIPOD_sparseRecon;
UDIPOD_sparseTask = data.UDIPOD_sparseTaskNoPatch;
UDIPOD_sparseTaskPatch = data.UDIPOD_sparseTaskFull;

fprintf("\nPlate external baseline comparison\n");
fprintf("Source: %s\n", sourceFile);

%% 1. Unified settings
rankSelectionList = 6:12;
maxRank = max(rankSelectionList);
candidateLambdaList = [0.03, 0.10, 0.30, 1.0, 3.0];
kList = [1, 3, 5];

sensorName = "S9";
sensorCoords = [ ...
    0.20, 0.20; 0.50, 0.20; 0.80, 0.20; ...
    0.20, 0.50; 0.50, 0.50; 0.80, 0.50; ...
    0.20, 0.80; 0.50, 0.80; 0.80, 0.80];
Cfocus = buildPlateDisplacementSensorMatrix(healthy, sensorCoords);

validationNoiseLevels = [0, 0.03];
validationNoiseRepeats = 20;
mainNoiseLevel = 0.03;
mainNoiseRepeats = 50;
validationSeedBase = 41100000;
mainNoiseSeedBase = 41200000;

fprintf("Rank candidates = %s\n", mat2str(rankSelectionList));
fprintf("Curv-POD lambda candidates = %s\n", mat2str(candidateLambdaList, 3));
fprintf("Library k candidates = %s\n", mat2str(kList));
fprintf("Validation noise levels = %s, repeats = %d\n", ...
    mat2str(validationNoiseLevels, 3), validationNoiseRepeats);
fprintf("Main test noise = %.1f%%, repeats = %d\n", ...
    100 * mainNoiseLevel, mainNoiseRepeats);

%% 2. Method registration
methodDefs = [ ...
    makeBasisMethod("POD", "POD", "projection ROM", UPOD, rankSelectionList), ...
    makeBasisMethod("Curv-POD", "Curv-POD", "enhanced ROM", [], rankSelectionList), ...
    makeLibraryMethod("Sensor-library recon + MSE", "SensorLib + MSE", ...
        "direct SHM baseline", kList, "reconstruction"), ...
    makeLibraryMethod("Sensor-library direct DI", "SensorLib + direct DI", ...
        "direct SHM baseline", kList, "direct_di"), ...
    makeBasisMethod("DI-POD sparse-recon", "DI-POD recon", ...
        "DI-POD family", UDIPOD_sparseRecon, rankSelectionList), ...
    makeBasisMethod("Task-oriented DI-POD", "Task DI-POD", ...
        "DI-POD family", UDIPOD_sparseTask, rankSelectionList), ...
    makeBasisMethod("Task-oriented DI-POD + patch term", "Task DI-POD + patch", ...
        "DI-POD family", UDIPOD_sparseTaskPatch, rankSelectionList)];

%% 3. Validation scan
validationRows = struct( ...
    "method", {}, ...
    "short_name", {}, ...
    "family", {}, ...
    "decode_mode", {}, ...
    "rank_r", {}, ...
    "selected_lambda", {}, ...
    "selected_k", {}, ...
    "validation_score", {}, ...
    "validation_sparse_di_mean", {}, ...
    "validation_sparse_soft_location_mean", {}, ...
    "validation_sparse_patch_accuracy_mean", {}, ...
    "validation_sparse_patch_penalty_mean", {}, ...
    "validation_sparse_recon_err_mean", {}, ...
    "validation_sparse_di_std", {}, ...
    "validation_sparse_soft_location_std", {}, ...
    "validation_sparse_patch_accuracy_std", {}, ...
    "validation_sparse_recon_err_std", {});
rowId = 0;

for iMethod = 1:numel(methodDefs)
    M = methodDefs(iMethod);
    fprintf("\nValidation scan: %s\n", M.method);

    switch M.kind
        case "basis"
            if M.method == "Curv-POD"
                for iLambda = 1:numel(candidateLambdaList)
                    lambda = candidateLambdaList(iLambda);
                    W = eye(healthy.nDof) + lambda * (Bscaled' * Bscaled);
                    Ucurv = computeWeightedPOD(trainSet.Xfull, W, maxRank);
                    for r = M.rankList
                        stats = evaluateBasisAcrossNoiseCommonSeeds( ...
                            Ucurv(:, 1:r), Cfocus, valSet, healthy, PhiH, ...
                            validationNoiseLevels, validationNoiseRepeats, ...
                            evalOptions, validationSeedBase);
                        rowId = rowId + 1;
                        validationRows(rowId) = makeValidationRow(M, r, lambda, NaN, stats); %#ok<SAGROW>
                    end
                end
            else
                U = M.U;
                for r = M.rankList
                    stats = evaluateBasisAcrossNoiseCommonSeeds( ...
                        U(:, 1:r), Cfocus, valSet, healthy, PhiH, ...
                        validationNoiseLevels, validationNoiseRepeats, ...
                        evalOptions, validationSeedBase);
                    rowId = rowId + 1;
                    validationRows(rowId) = makeValidationRow(M, r, NaN, NaN, stats); %#ok<SAGROW>
                end
            end

        case "library"
            library = buildCaseLibrary(trainSet, Cfocus);
            for iK = 1:numel(M.kList)
                kValue = M.kList(iK);
                stats = evaluateLibraryAcrossNoiseCommonSeeds( ...
                    library, kValue, valSet, healthy, PhiH, ...
                    validationNoiseLevels, validationNoiseRepeats, ...
                    evalOptions, validationSeedBase, M.decode_mode);
                rowId = rowId + 1;
                validationRows(rowId) = makeValidationRow(M, 0, NaN, kValue, stats); %#ok<SAGROW>
            end

        otherwise
            error("Unknown method kind: %s", M.kind);
    end
end

validationTable = struct2table(validationRows);
writetable(validationTable, fullfile(outDir, "validation_candidate_scan.csv"));

bestConfigTable = selectBestConfigs(validationTable);
writetable(bestConfigTable, fullfile(outDir, "best_config_summary.csv"));

%% 4. Main 3% repeated-noise comparison
mainRows = struct( ...
    "method", {}, ...
    "short_name", {}, ...
    "family", {}, ...
    "decode_mode", {}, ...
    "best_rank_validation", {}, ...
    "selected_lambda", {}, ...
    "selected_k", {}, ...
    "noise_level", {}, ...
    "noise_percent", {}, ...
    "n_repeats", {}, ...
    "validation_score", {}, ...
    "validation_di_mean", {}, ...
    "validation_soft_location_mean", {}, ...
    "validation_patch_accuracy_mean", {}, ...
    "recon_err_mean", {}, ...
    "recon_err_std", {}, ...
    "di_err_mean", {}, ...
    "di_err_std", {}, ...
    "di_err_max_mean", {}, ...
    "di_err_max_std", {}, ...
    "soft_location_error_mean", {}, ...
    "soft_location_error_std", {}, ...
    "top1_patch_hit_rate_mean", {}, ...
    "top1_patch_hit_rate_std", {}, ...
    "top3_patch_hit_rate_mean", {}, ...
    "top3_patch_hit_rate_std", {}, ...
    "center_distance_mean", {}, ...
    "center_distance_std", {}, ...
    "center_in_neighborhood_rate_mean", {}, ...
    "center_in_neighborhood_rate_std", {}, ...
    "patch_accuracy_mean", {}, ...
    "patch_accuracy_std", {}, ...
    "peak_location_error_mean", {}, ...
    "peak_location_error_std", {});
rawRows = struct( ...
    "method", {}, ...
    "short_name", {}, ...
    "family", {}, ...
    "decode_mode", {}, ...
    "best_rank_validation", {}, ...
    "selected_lambda", {}, ...
    "selected_k", {}, ...
    "noise_level", {}, ...
    "noise_percent", {}, ...
    "repeat_id", {}, ...
    "recon_err_full", {}, ...
    "di_err_mean", {}, ...
    "di_err_max", {}, ...
    "top1_patch_hit_rate", {}, ...
    "top3_patch_hit_rate", {}, ...
    "center_distance_mean", {}, ...
    "center_in_neighborhood_rate", {}, ...
    "patch_accuracy", {}, ...
    "peak_location_error_mean", {}, ...
    "soft_location_error_mean", {});
mainId = 0;
rawId = 0;

for iMethod = 1:height(bestConfigTable)
    methodName = string(bestConfigTable.method(iMethod));
    shortName = string(bestConfigTable.short_name(iMethod));
    family = string(bestConfigTable.family(iMethod));
    selectedRank = bestConfigTable.best_rank_validation(iMethod);
    selectedLambda = bestConfigTable.selected_lambda(iMethod);
    selectedK = bestConfigTable.selected_k(iMethod);

    fprintf("Main test: %s\n", methodName);

    if methodName == "Curv-POD"
        W = eye(healthy.nDof) + selectedLambda * (Bscaled' * Bscaled);
        U = computeWeightedPOD(trainSet.Xfull, W, maxRank);
        [stats, rawTable] = evaluateBasisRepeatedAtNoise( ...
            U(:, 1:selectedRank), Cfocus, testSet, healthy, PhiH, ...
            mainNoiseLevel, mainNoiseRepeats, evalOptions, mainNoiseSeedBase);
    elseif methodName == "Sensor-library recon + MSE" || methodName == "Sensor-library direct DI"
        library = buildCaseLibrary(trainSet, Cfocus);
        decodeMode = string(bestConfigTable.decode_mode(iMethod));
        [stats, rawTable] = evaluateLibraryRepeatedAtNoise( ...
            library, selectedK, testSet, healthy, PhiH, mainNoiseLevel, ...
            mainNoiseRepeats, evalOptions, mainNoiseSeedBase, decodeMode);
    else
        U = lookupExistingBasis(methodName, UPOD, UDIPOD_sparseRecon, ...
            UDIPOD_sparseTask, UDIPOD_sparseTaskPatch);
        [stats, rawTable] = evaluateBasisRepeatedAtNoise( ...
            U(:, 1:selectedRank), Cfocus, testSet, healthy, PhiH, ...
            mainNoiseLevel, mainNoiseRepeats, evalOptions, mainNoiseSeedBase);
    end

    mainId = mainId + 1;
    mainRows(mainId).method = methodName; %#ok<SAGROW>
    mainRows(mainId).short_name = shortName;
    mainRows(mainId).family = family;
    mainRows(mainId).decode_mode = bestConfigTable.decode_mode(iMethod);
    mainRows(mainId).best_rank_validation = selectedRank;
    mainRows(mainId).selected_lambda = selectedLambda;
    mainRows(mainId).selected_k = selectedK;
    mainRows(mainId).noise_level = mainNoiseLevel;
    mainRows(mainId).noise_percent = 100 * mainNoiseLevel;
    mainRows(mainId).n_repeats = mainNoiseRepeats;
    mainRows(mainId).validation_score = bestConfigTable.validation_score(iMethod);
    mainRows(mainId).validation_di_mean = bestConfigTable.validation_sparse_di_mean(iMethod);
    mainRows(mainId).validation_soft_location_mean = ...
        bestConfigTable.validation_sparse_soft_location_mean(iMethod);
    mainRows(mainId).validation_patch_accuracy_mean = ...
        bestConfigTable.validation_sparse_patch_accuracy_mean(iMethod);
    mainRows(mainId).recon_err_mean = stats.reconErrFullMean;
    mainRows(mainId).recon_err_std = stats.reconErrFullStd;
    mainRows(mainId).di_err_mean = stats.diErrMeanMean;
    mainRows(mainId).di_err_std = stats.diErrMeanStd;
    mainRows(mainId).di_err_max_mean = stats.diErrMaxMean;
    mainRows(mainId).di_err_max_std = stats.diErrMaxStd;
    mainRows(mainId).soft_location_error_mean = stats.softLocErrorMeanMean;
    mainRows(mainId).soft_location_error_std = stats.softLocErrorMeanStd;
    mainRows(mainId).top1_patch_hit_rate_mean = stats.top1PatchHitMean;
    mainRows(mainId).top1_patch_hit_rate_std = stats.top1PatchHitStd;
    mainRows(mainId).top3_patch_hit_rate_mean = stats.top3PatchHitMean;
    mainRows(mainId).top3_patch_hit_rate_std = stats.top3PatchHitStd;
    mainRows(mainId).center_distance_mean = stats.centerDistanceMeanMean;
    mainRows(mainId).center_distance_std = stats.centerDistanceMeanStd;
    mainRows(mainId).center_in_neighborhood_rate_mean = stats.centerNeighborhoodMean;
    mainRows(mainId).center_in_neighborhood_rate_std = stats.centerNeighborhoodStd;
    mainRows(mainId).patch_accuracy_mean = stats.locAccuracyMean;
    mainRows(mainId).patch_accuracy_std = stats.locAccuracyStd;
    mainRows(mainId).peak_location_error_mean = stats.peakLocErrorMeanMean;
    mainRows(mainId).peak_location_error_std = stats.peakLocErrorMeanStd;

    rawStruct = table2struct(rawTable);
    for j = 1:numel(rawStruct)
        rawId = rawId + 1;
        rawRows(rawId).method = methodName; %#ok<SAGROW>
        rawRows(rawId).short_name = shortName;
        rawRows(rawId).family = family;
        rawRows(rawId).decode_mode = bestConfigTable.decode_mode(iMethod);
        rawRows(rawId).best_rank_validation = selectedRank;
        rawRows(rawId).selected_lambda = selectedLambda;
        rawRows(rawId).selected_k = selectedK;
        rawRows(rawId).noise_level = mainNoiseLevel;
        rawRows(rawId).noise_percent = 100 * mainNoiseLevel;
        rawRows(rawId).repeat_id = rawStruct(j).repeat_id;
        rawRows(rawId).recon_err_full = rawStruct(j).recon_err_full;
        rawRows(rawId).di_err_mean = rawStruct(j).di_err_mean;
        rawRows(rawId).di_err_max = rawStruct(j).di_err_max;
        rawRows(rawId).top1_patch_hit_rate = rawStruct(j).top1_patch_hit_rate;
        rawRows(rawId).top3_patch_hit_rate = rawStruct(j).top3_patch_hit_rate;
        rawRows(rawId).center_distance_mean = rawStruct(j).center_distance_mean;
        rawRows(rawId).center_in_neighborhood_rate = rawStruct(j).center_in_neighborhood_rate;
        rawRows(rawId).patch_accuracy = rawStruct(j).patch_accuracy;
        rawRows(rawId).peak_location_error_mean = rawStruct(j).peak_location_error_mean;
        rawRows(rawId).soft_location_error_mean = rawStruct(j).soft_location_error_mean;
    end
end

mainTable = struct2table(mainRows);
rawMainTable = struct2table(rawRows);
writetable(mainTable, fullfile(outDir, "plate_external_baseline_main_s9_noise3.csv"));
writetable(rawMainTable, fullfile(outDir, "plate_external_baseline_main_s9_noise3_raw.csv"));

comparisonDefs = makeComparisonDefs();
metricDefs = makePlateMetricDefs();
significanceTable = buildPairedSignificanceTable(rawMainTable, comparisonDefs, metricDefs);
writetable(significanceTable, fullfile(outDir, "plate_external_baseline_significance.csv"));

save(fullfile(outDir, "plate_external_baseline_results.mat"), ...
    "params", "healthy", "PhiH", ...
    "trainSet", "valSet", "testSet", ...
    "Bscaled", "evalOptions", ...
    "rankSelectionList", "candidateLambdaList", "kList", ...
    "sensorName", "sensorCoords", ...
    "validationNoiseLevels", "validationNoiseRepeats", ...
    "mainNoiseLevel", "mainNoiseRepeats", ...
    "validationSeedBase", "mainNoiseSeedBase", ...
    "validationTable", "bestConfigTable", "mainTable", "rawMainTable", ...
    "significanceTable");

writeNotes(outDir, rankSelectionList, candidateLambdaList, kList, ...
    validationNoiseLevels, validationNoiseRepeats, mainNoiseLevel, ...
    mainNoiseRepeats, bestConfigTable, mainTable, significanceTable);

fprintf("\nPlate external baseline outputs saved to:\n%s\n", outDir);
fprintf("Recommended files:\n");
fprintf("1) validation_candidate_scan.csv\n");
fprintf("2) best_config_summary.csv\n");
fprintf("3) plate_external_baseline_main_s9_noise3.csv\n");
fprintf("4) plate_external_baseline_main_s9_noise3_raw.csv\n");
fprintf("5) plate_external_baseline_significance.csv\n");

function M = makeBasisMethod(methodName, shortName, family, U, rankList)
M.method = string(methodName);
M.short_name = string(shortName);
M.family = string(family);
M.kind = "basis";
M.decode_mode = "projection";
M.U = U;
M.rankList = rankList(:).';
M.kList = [];
end

function M = makeLibraryMethod(methodName, shortName, family, kList, decodeMode)
M.method = string(methodName);
M.short_name = string(shortName);
M.family = string(family);
M.kind = "library";
M.decode_mode = string(decodeMode);
M.U = [];
M.rankList = 0;
M.kList = kList(:).';
end

function row = makeValidationRow(M, rankValue, lambdaValue, kValue, stats)
row.method = M.method;
row.short_name = M.short_name;
row.family = M.family;
row.decode_mode = M.decode_mode;
row.rank_r = rankValue;
row.selected_lambda = lambdaValue;
row.selected_k = kValue;
row.validation_score = computePlateValidationScore(stats);
row.validation_sparse_di_mean = stats.diErrMean;
row.validation_sparse_soft_location_mean = stats.softLocErrorMean;
row.validation_sparse_patch_accuracy_mean = stats.locAccuracy;
row.validation_sparse_patch_penalty_mean = 1 - stats.locAccuracy;
row.validation_sparse_recon_err_mean = stats.reconErrFull;
row.validation_sparse_di_std = stats.diErrStdAcrossNoise;
row.validation_sparse_soft_location_std = stats.softLocErrorStdAcrossNoise;
row.validation_sparse_patch_accuracy_std = stats.locAccuracyStdAcrossNoise;
row.validation_sparse_recon_err_std = stats.reconErrStdAcrossNoise;
end

function score = computePlateValidationScore(stats)
score = stats.diErrMean + stats.softLocErrorMean + (1 - stats.locAccuracy);
end

function bestTable = selectBestConfigs(validationTable)
methods = unique(string(validationTable.method), "stable");
rows = struct( ...
    "method", {}, ...
    "short_name", {}, ...
    "family", {}, ...
    "decode_mode", {}, ...
    "best_rank_validation", {}, ...
    "selected_lambda", {}, ...
    "selected_k", {}, ...
    "validation_score", {}, ...
    "validation_sparse_di_mean", {}, ...
    "validation_sparse_soft_location_mean", {}, ...
    "validation_sparse_patch_accuracy_mean", {}, ...
    "validation_sparse_recon_err_mean", {});

for i = 1:numel(methods)
    mask = string(validationTable.method) == methods(i);
    T = validationTable(mask, :);
    [bestScore, idx] = min(T.validation_score);
    rows(i).method = methods(i); %#ok<AGROW>
    rows(i).short_name = string(T.short_name(idx));
    rows(i).family = string(T.family(idx));
    rows(i).decode_mode = string(T.decode_mode(idx));
    rows(i).best_rank_validation = T.rank_r(idx);
    rows(i).selected_lambda = T.selected_lambda(idx);
    rows(i).selected_k = T.selected_k(idx);
    rows(i).validation_score = bestScore;
    rows(i).validation_sparse_di_mean = T.validation_sparse_di_mean(idx);
    rows(i).validation_sparse_soft_location_mean = T.validation_sparse_soft_location_mean(idx);
    rows(i).validation_sparse_patch_accuracy_mean = ...
        T.validation_sparse_patch_accuracy_mean(idx);
    rows(i).validation_sparse_recon_err_mean = T.validation_sparse_recon_err_mean(idx);
end

bestTable = struct2table(rows);
end

function U = lookupExistingBasis(methodName, UPOD, UDIPOD_sparseRecon, UDIPOD_sparseTask, UDIPOD_sparseTaskPatch)
switch methodName
    case "POD"
        U = UPOD;
    case "DI-POD sparse-recon"
        U = UDIPOD_sparseRecon;
    case "Task-oriented DI-POD"
        U = UDIPOD_sparseTask;
    case "Task-oriented DI-POD + patch term"
        U = UDIPOD_sparseTaskPatch;
    otherwise
        error("Unknown existing basis method: %s", methodName);
end
end

function [aggregateStats, perNoiseTable] = evaluateBasisAcrossNoiseCommonSeeds( ...
    Ur, C, setData, healthy, PhiH, noiseLevels, noiseRepeats, evalOptions, seedBase)
rows = struct( ...
    "noise_level", {}, ...
    "n_repeats", {}, ...
    "recon_err_full_mean", {}, ...
    "recon_err_full_std", {}, ...
    "di_err_mean", {}, ...
    "di_err_std", {}, ...
    "di_err_max_mean", {}, ...
    "di_err_max_std", {}, ...
    "patch_accuracy_mean", {}, ...
    "patch_accuracy_std", {}, ...
    "peak_location_error_mean", {}, ...
    "peak_location_error_std", {}, ...
    "soft_location_error_mean", {}, ...
    "soft_location_error_std", {});
rowId = 0;

for iNoise = 1:numel(noiseLevels)
    noiseLevel = noiseLevels(iNoise);
    repeatCount = chooseRepeatCount(noiseLevel, noiseRepeats);
    [stats, ~] = evaluateBasisRepeatedAtNoise( ...
        Ur, C, setData, healthy, PhiH, noiseLevel, repeatCount, ...
        evalOptions, seedBase + 1000 * iNoise);

    rowId = rowId + 1;
    rows(rowId).noise_level = noiseLevel; %#ok<AGROW>
    rows(rowId).n_repeats = repeatCount;
    rows(rowId).recon_err_full_mean = stats.reconErrFullMean;
    rows(rowId).recon_err_full_std = stats.reconErrFullStd;
    rows(rowId).di_err_mean = stats.diErrMeanMean;
    rows(rowId).di_err_std = stats.diErrMeanStd;
    rows(rowId).di_err_max_mean = stats.diErrMaxMean;
    rows(rowId).di_err_max_std = stats.diErrMaxStd;
    rows(rowId).patch_accuracy_mean = stats.locAccuracyMean;
    rows(rowId).patch_accuracy_std = stats.locAccuracyStd;
    rows(rowId).peak_location_error_mean = stats.peakLocErrorMeanMean;
    rows(rowId).peak_location_error_std = stats.peakLocErrorMeanStd;
    rows(rowId).soft_location_error_mean = stats.softLocErrorMeanMean;
    rows(rowId).soft_location_error_std = stats.softLocErrorMeanStd;
end

perNoiseTable = struct2table(rows);
aggregateStats.reconErrFull = mean(perNoiseTable.recon_err_full_mean);
aggregateStats.diErrMean = mean(perNoiseTable.di_err_mean);
aggregateStats.diErrMax = mean(perNoiseTable.di_err_max_mean);
aggregateStats.locAccuracy = mean(perNoiseTable.patch_accuracy_mean);
aggregateStats.peakLocErrorMean = mean(perNoiseTable.peak_location_error_mean);
aggregateStats.softLocErrorMean = mean(perNoiseTable.soft_location_error_mean);
aggregateStats.reconErrStdAcrossNoise = mean(perNoiseTable.recon_err_full_std);
aggregateStats.diErrStdAcrossNoise = mean(perNoiseTable.di_err_std);
aggregateStats.locAccuracyStdAcrossNoise = mean(perNoiseTable.patch_accuracy_std);
aggregateStats.softLocErrorStdAcrossNoise = mean(perNoiseTable.soft_location_error_std);
end

function [stats, rawTable] = evaluateBasisRepeatedAtNoise( ...
    Ur, C, setData, healthy, PhiH, noiseLevel, nRepeats, evalOptions, seedBase)
rawRows = struct( ...
    "repeat_id", {}, ...
    "recon_err_full", {}, ...
    "di_err_mean", {}, ...
    "di_err_max", {}, ...
    "top1_patch_hit_rate", {}, ...
    "top3_patch_hit_rate", {}, ...
    "center_distance_mean", {}, ...
    "center_in_neighborhood_rate", {}, ...
    "patch_accuracy", {}, ...
    "peak_location_error_mean", {}, ...
    "soft_location_error_mean", {});

for iRep = 1:nRepeats
    rng(seedBase + iRep);
    metrics = evaluateBasisSparseSensorsPlate(Ur, C, setData, healthy, PhiH, noiseLevel, evalOptions);
    rawRows(iRep).repeat_id = iRep; %#ok<AGROW>
    rawRows(iRep).recon_err_full = metrics.reconErrFull;
    rawRows(iRep).di_err_mean = metrics.diErrMean;
    rawRows(iRep).di_err_max = metrics.diErrMax;
    rawRows(iRep).top1_patch_hit_rate = metrics.top1PatchHitRate;
    rawRows(iRep).top3_patch_hit_rate = metrics.top3PatchHitRate;
    rawRows(iRep).center_distance_mean = metrics.centerDistanceMean;
    rawRows(iRep).center_in_neighborhood_rate = metrics.centerNeighborhoodRate;
    rawRows(iRep).patch_accuracy = metrics.locAccuracy;
    rawRows(iRep).peak_location_error_mean = metrics.peakLocErrorMean;
    rawRows(iRep).soft_location_error_mean = metrics.softLocErrorMean;
end

rawTable = struct2table(rawRows);
stats = summarizePlateRawTable(rawTable);
end

function [aggregateStats, perNoiseTable] = evaluateLibraryAcrossNoiseCommonSeeds( ...
    library, kValue, setData, healthy, PhiH, noiseLevels, noiseRepeats, ...
    evalOptions, seedBase, decodeMode)
rows = struct( ...
    "noise_level", {}, ...
    "n_repeats", {}, ...
    "recon_err_full_mean", {}, ...
    "recon_err_full_std", {}, ...
    "di_err_mean", {}, ...
    "di_err_std", {}, ...
    "di_err_max_mean", {}, ...
    "di_err_max_std", {}, ...
    "patch_accuracy_mean", {}, ...
    "patch_accuracy_std", {}, ...
    "peak_location_error_mean", {}, ...
    "peak_location_error_std", {}, ...
    "soft_location_error_mean", {}, ...
    "soft_location_error_std", {});
rowId = 0;

for iNoise = 1:numel(noiseLevels)
    noiseLevel = noiseLevels(iNoise);
    repeatCount = chooseRepeatCount(noiseLevel, noiseRepeats);
    [stats, ~] = evaluateLibraryRepeatedAtNoise( ...
        library, kValue, setData, healthy, PhiH, noiseLevel, repeatCount, ...
        evalOptions, seedBase + 1000 * iNoise, decodeMode);

    rowId = rowId + 1;
    rows(rowId).noise_level = noiseLevel; %#ok<AGROW>
    rows(rowId).n_repeats = repeatCount;
    rows(rowId).recon_err_full_mean = stats.reconErrFullMean;
    rows(rowId).recon_err_full_std = stats.reconErrFullStd;
    rows(rowId).di_err_mean = stats.diErrMeanMean;
    rows(rowId).di_err_std = stats.diErrMeanStd;
    rows(rowId).di_err_max_mean = stats.diErrMaxMean;
    rows(rowId).di_err_max_std = stats.diErrMaxStd;
    rows(rowId).patch_accuracy_mean = stats.locAccuracyMean;
    rows(rowId).patch_accuracy_std = stats.locAccuracyStd;
    rows(rowId).peak_location_error_mean = stats.peakLocErrorMeanMean;
    rows(rowId).peak_location_error_std = stats.peakLocErrorMeanStd;
    rows(rowId).soft_location_error_mean = stats.softLocErrorMeanMean;
    rows(rowId).soft_location_error_std = stats.softLocErrorMeanStd;
end

perNoiseTable = struct2table(rows);
aggregateStats.reconErrFull = mean(perNoiseTable.recon_err_full_mean);
aggregateStats.diErrMean = mean(perNoiseTable.di_err_mean);
aggregateStats.diErrMax = mean(perNoiseTable.di_err_max_mean);
aggregateStats.locAccuracy = mean(perNoiseTable.patch_accuracy_mean);
aggregateStats.peakLocErrorMean = mean(perNoiseTable.peak_location_error_mean);
aggregateStats.softLocErrorMean = mean(perNoiseTable.soft_location_error_mean);
aggregateStats.reconErrStdAcrossNoise = mean(perNoiseTable.recon_err_full_std);
aggregateStats.diErrStdAcrossNoise = mean(perNoiseTable.di_err_std);
aggregateStats.locAccuracyStdAcrossNoise = mean(perNoiseTable.patch_accuracy_std);
aggregateStats.softLocErrorStdAcrossNoise = mean(perNoiseTable.soft_location_error_std);
end

function [stats, rawTable] = evaluateLibraryRepeatedAtNoise( ...
    library, kValue, setData, healthy, PhiH, noiseLevel, nRepeats, ...
    evalOptions, seedBase, decodeMode)
rawRows = struct( ...
    "repeat_id", {}, ...
    "recon_err_full", {}, ...
    "di_err_mean", {}, ...
    "di_err_max", {}, ...
    "top1_patch_hit_rate", {}, ...
    "top3_patch_hit_rate", {}, ...
    "center_distance_mean", {}, ...
    "center_in_neighborhood_rate", {}, ...
    "patch_accuracy", {}, ...
    "peak_location_error_mean", {}, ...
    "soft_location_error_mean", {});

for iRep = 1:nRepeats
    rng(seedBase + iRep);
    metrics = evaluateLibrarySparseSensorsPlate( ...
        library, kValue, setData, healthy, PhiH, noiseLevel, evalOptions, decodeMode);
    rawRows(iRep).repeat_id = iRep; %#ok<AGROW>
    rawRows(iRep).recon_err_full = metrics.reconErrFull;
    rawRows(iRep).di_err_mean = metrics.diErrMean;
    rawRows(iRep).di_err_max = metrics.diErrMax;
    rawRows(iRep).top1_patch_hit_rate = metrics.top1PatchHitRate;
    rawRows(iRep).top3_patch_hit_rate = metrics.top3PatchHitRate;
    rawRows(iRep).center_distance_mean = metrics.centerDistanceMean;
    rawRows(iRep).center_in_neighborhood_rate = metrics.centerNeighborhoodRate;
    rawRows(iRep).patch_accuracy = metrics.locAccuracy;
    rawRows(iRep).peak_location_error_mean = metrics.peakLocErrorMean;
    rawRows(iRep).soft_location_error_mean = metrics.softLocErrorMean;
end

rawTable = struct2table(rawRows);
stats = summarizePlateRawTable(rawTable);
end

function stats = summarizePlateRawTable(rawTable)
stats.reconErrFullMean = mean(rawTable.recon_err_full);
stats.reconErrFullStd = std(rawTable.recon_err_full, 0);
stats.diErrMeanMean = mean(rawTable.di_err_mean);
stats.diErrMeanStd = std(rawTable.di_err_mean, 0);
stats.diErrMaxMean = mean(rawTable.di_err_max);
stats.diErrMaxStd = std(rawTable.di_err_max, 0);
stats.top1PatchHitMean = mean(rawTable.top1_patch_hit_rate);
stats.top1PatchHitStd = std(rawTable.top1_patch_hit_rate, 0);
stats.top3PatchHitMean = mean(rawTable.top3_patch_hit_rate);
stats.top3PatchHitStd = std(rawTable.top3_patch_hit_rate, 0);
stats.centerDistanceMeanMean = mean(rawTable.center_distance_mean);
stats.centerDistanceMeanStd = std(rawTable.center_distance_mean, 0);
stats.centerNeighborhoodMean = mean(rawTable.center_in_neighborhood_rate);
stats.centerNeighborhoodStd = std(rawTable.center_in_neighborhood_rate, 0);
stats.locAccuracyMean = mean(rawTable.patch_accuracy);
stats.locAccuracyStd = std(rawTable.patch_accuracy, 0);
stats.peakLocErrorMeanMean = mean(rawTable.peak_location_error_mean);
stats.peakLocErrorMeanStd = std(rawTable.peak_location_error_mean, 0);
stats.softLocErrorMeanMean = mean(rawTable.soft_location_error_mean);
stats.softLocErrorMeanStd = std(rawTable.soft_location_error_mean, 0);
end

function metrics = evaluateBasisSparseSensorsPlate(Ur, C, setData, healthy, PhiH, noiseLevel, evalOptions)
Xhat = reconstructSparseSnapshots(Ur, C, setData, noiseLevel);
metrics.reconErrFull = norm(setData.Xfull - Xhat, "fro") / (norm(setData.Xfull, "fro") + eps);
casewiseTable = evaluatePlateCaseMetricsFromSnapshots( ...
    Xhat, setData, healthy, PhiH, evalOptions);
[metrics.diErrMean, metrics.diErrMax, metrics.locAccuracy, ...
    metrics.top1PatchHitRate, metrics.top3PatchHitRate, ...
    metrics.peakLocErrorMean, metrics.softLocErrorMean, ...
    metrics.centerDistanceMean, metrics.centerNeighborhoodRate] = ...
    summarizePlateCaseMetrics(casewiseTable);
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

function metrics = evaluateLibrarySparseSensorsPlate( ...
    library, kValue, setData, healthy, PhiH, noiseLevel, evalOptions, decodeMode)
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
    XcaseHat = blendLibrarySnapshots(library, idx, weights);
    Xhat(:, cols) = XcaseHat;

    switch string(decodeMode)
        case "reconstruction"
            PhiTrue = setData.PhiCaseTrue{caseId};
            PhiHat = alignModeSigns(PhiTrue, XcaseHat);
            [~, ~, diHat] = modalStrainEnergyIndex(healthy, PhiH, PhiHat, nModes);
        case "direct_di"
            diHat = blendLibraryDamageIndicators(library, idx, weights);
        otherwise
            error("Unknown library decode mode: %s", decodeMode);
    end
    diHatMaps(:, caseId) = diHat(:);
end

metrics.reconErrFull = norm(setData.Xfull - Xhat, "fro") / (norm(setData.Xfull, "fro") + eps);
casewiseTable = evaluatePlateCaseMetricsFromDIMaps( ...
    diHatMaps, setData, healthy, evalOptions);
[metrics.diErrMean, metrics.diErrMax, metrics.locAccuracy, ...
    metrics.top1PatchHitRate, metrics.top3PatchHitRate, ...
    metrics.peakLocErrorMean, metrics.softLocErrorMean, ...
    metrics.centerDistanceMean, metrics.centerNeighborhoodRate] = ...
    summarizePlateCaseMetrics(casewiseTable);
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
diHatMaps = zeros(size(setData.damageIndicators));

for caseId = 1:nCases
    cols = (caseId - 1) * nModes + (1:nModes);
    PhiTrue = setData.PhiCaseTrue{caseId};
    PhiHat = Xhat(:, cols);
    PhiHat = alignModeSigns(PhiTrue, PhiHat);

    [~, ~, diHat] = modalStrainEnergyIndex(healthy, PhiH, PhiHat, nModes);
    diHatMaps(:, caseId) = diHat(:);
end

casewiseTable = evaluatePlateCaseMetricsFromDIMaps( ...
    diHatMaps, setData, healthy, evalOptions);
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

function U = computeWeightedPOD(X, W, maxRank)
R = chol(W);
Z = R * X;
[Uz, ~, ~] = svd(Z, "econ");
maxRank = min(maxRank, size(Uz, 2));
U = R \ Uz(:, 1:maxRank);
end

function repeatCount = chooseRepeatCount(noiseLevel, noiseRepeats)
if abs(noiseLevel) < 1e-15
    repeatCount = 1;
else
    repeatCount = noiseRepeats;
end
end

function defs = makeComparisonDefs()
defs = struct( ...
    "comparison_label", { ...
        "POD vs Task-oriented DI-POD", ...
        "Task-oriented DI-POD vs Sensor-library recon + MSE", ...
        "Task-oriented DI-POD vs Sensor-library direct DI", ...
        "Sensor-library recon + MSE vs Sensor-library direct DI"}, ...
    "ref_method", { ...
        "POD", ...
        "Task-oriented DI-POD", ...
        "Task-oriented DI-POD", ...
        "Sensor-library recon + MSE"}, ...
    "test_method", { ...
        "Task-oriented DI-POD", ...
        "Sensor-library recon + MSE", ...
        "Sensor-library direct DI", ...
        "Sensor-library direct DI"});
end

function defs = makePlateMetricDefs()
defs = struct( ...
    "metric_label", { ...
        "DI error", ...
        "Soft location error", ...
        "Patch accuracy", ...
        "Reconstruction error"}, ...
    "metric_field", { ...
        "di_err_mean", ...
        "soft_location_error_mean", ...
        "patch_accuracy", ...
        "recon_err_full"}, ...
    "better_direction", { ...
        "lower", ...
        "lower", ...
        "higher", ...
        "lower"});
end

function significanceTable = buildPairedSignificanceTable(rawMainTable, comparisonDefs, metricDefs)
rows = struct( ...
    "comparison_label", {}, ...
    "ref_method", {}, ...
    "test_method", {}, ...
    "metric_label", {}, ...
    "metric_field", {}, ...
    "better_direction", {}, ...
    "n_pairs", {}, ...
    "mean_ref", {}, ...
    "std_ref", {}, ...
    "mean_test", {}, ...
    "std_test", {}, ...
    "delta_test_minus_ref", {}, ...
    "p_value", {}, ...
    "cohens_dz", {}, ...
    "significant_p05", {}, ...
    "winner", {});
rowId = 0;

for iComp = 1:numel(comparisonDefs)
    refName = string(comparisonDefs(iComp).ref_method);
    testName = string(comparisonDefs(iComp).test_method);

    refTable = sortrows(rawMainTable(string(rawMainTable.method) == refName, :), "repeat_id");
    testTable = sortrows(rawMainTable(string(rawMainTable.method) == testName, :), "repeat_id");

    if height(refTable) ~= height(testTable) || any(refTable.repeat_id ~= testTable.repeat_id)
        error("Paired significance requires identical repeat ids for %s vs %s.", refName, testName);
    end

    for iMetric = 1:numel(metricDefs)
        fieldName = string(metricDefs(iMetric).metric_field);
        betterDirection = string(metricDefs(iMetric).better_direction);
        xRef = refTable.(fieldName);
        xTest = testTable.(fieldName);
        diffValue = xTest - xRef;

        [pValue, dz] = computePairedStats(xRef, xTest);
        winner = decideWinner(mean(diffValue), betterDirection);

        rowId = rowId + 1;
        rows(rowId).comparison_label = string(comparisonDefs(iComp).comparison_label); %#ok<AGROW>
        rows(rowId).ref_method = refName;
        rows(rowId).test_method = testName;
        rows(rowId).metric_label = string(metricDefs(iMetric).metric_label);
        rows(rowId).metric_field = fieldName;
        rows(rowId).better_direction = betterDirection;
        rows(rowId).n_pairs = numel(diffValue);
        rows(rowId).mean_ref = mean(xRef);
        rows(rowId).std_ref = std(xRef, 0);
        rows(rowId).mean_test = mean(xTest);
        rows(rowId).std_test = std(xTest, 0);
        rows(rowId).delta_test_minus_ref = mean(diffValue);
        rows(rowId).p_value = pValue;
        rows(rowId).cohens_dz = dz;
        rows(rowId).significant_p05 = double(pValue < 0.05);
        rows(rowId).winner = winner;
    end
end

significanceTable = struct2table(rows);
end

function [pValue, dz] = computePairedStats(xRef, xTest)
diffValue = xTest - xRef;

if all(abs(diffValue) < 1e-15)
    pValue = 1.0;
    dz = 0.0;
    return;
end

pValue = pairedSignTestPValue(diffValue);

diffStd = std(diffValue, 0);
if diffStd < 1e-15
    dz = sign(mean(diffValue)) * Inf;
else
    dz = mean(diffValue) / diffStd;
end
end

function pValue = pairedSignTestPValue(diffValue)
nonzero = diffValue(abs(diffValue) >= 1e-15);
nEff = numel(nonzero);

if nEff == 0
    pValue = 1.0;
    return;
end

kPos = sum(nonzero > 0);
kTail = min(kPos, nEff - kPos);
tailProb = 0.0;

for k = 0:kTail
    logComb = gammaln(nEff + 1) - gammaln(k + 1) - gammaln(nEff - k + 1);
    tailProb = tailProb + exp(logComb - nEff * log(2));
end

pValue = min(1.0, 2.0 * tailProb);
end

function winner = decideWinner(deltaValue, betterDirection)
if abs(deltaValue) < 1e-15
    winner = "tie";
    return;
end

switch betterDirection
    case "lower"
        if deltaValue < 0
            winner = "test";
        else
            winner = "reference";
        end
    case "higher"
        if deltaValue > 0
            winner = "test";
        else
            winner = "reference";
        end
    otherwise
        error("Unknown better direction: %s", betterDirection);
end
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

function writeNotes(outDir, rankSelectionList, lambdaList, kList, ...
    validationNoiseLevels, validationNoiseRepeats, mainNoiseLevel, ...
    mainNoiseRepeats, bestConfigTable, mainTable, significanceTable)
fid = fopen(fullfile(outDir, "plate_external_baseline_notes.txt"), "w");
fprintf(fid, "Plate external baseline comparison\n");
fprintf(fid, "=================================\n\n");
fprintf(fid, "Rank candidates: %s\n", mat2str(rankSelectionList));
fprintf(fid, "Curv-POD lambda candidates: %s\n", mat2str(lambdaList, 3));
fprintf(fid, "Library k candidates: %s\n", mat2str(kList));
fprintf(fid, "Validation noise levels: %s, repeats = %d\n", ...
    mat2str(validationNoiseLevels, 3), validationNoiseRepeats);
fprintf(fid, "Main test noise: %.1f%%, repeats = %d\n\n", ...
    100 * mainNoiseLevel, mainNoiseRepeats);

fprintf(fid, "Best configuration summary\n");
fprintf(fid, "--------------------------\n");
for i = 1:height(bestConfigTable)
    fprintf(fid, "%s\n", string(bestConfigTable.method(i)));
    fprintf(fid, "  selected rank   = %d\n", bestConfigTable.best_rank_validation(i));
    fprintf(fid, "  selected lambda = %.6g\n", bestConfigTable.selected_lambda(i));
    fprintf(fid, "  selected k      = %.6g\n", bestConfigTable.selected_k(i));
    fprintf(fid, "  validation score= %.6f\n", bestConfigTable.validation_score(i));
    fprintf(fid, "  val DI          = %.6f\n", bestConfigTable.validation_sparse_di_mean(i));
    fprintf(fid, "  val soft loc    = %.6f\n", ...
        bestConfigTable.validation_sparse_soft_location_mean(i));
    fprintf(fid, "  val patch acc   = %.6f\n\n", ...
        bestConfigTable.validation_sparse_patch_accuracy_mean(i));
end

fprintf(fid, "Main 3%% noise summary\n");
fprintf(fid, "---------------------\n");
for i = 1:height(mainTable)
    fprintf(fid, "%s\n", string(mainTable.method(i)));
    fprintf(fid, "  rank             = %d\n", mainTable.best_rank_validation(i));
    fprintf(fid, "  recon err        = %.6f +- %.6f\n", ...
        mainTable.recon_err_mean(i), mainTable.recon_err_std(i));
    fprintf(fid, "  DI err           = %.6f +- %.6f\n", ...
        mainTable.di_err_mean(i), mainTable.di_err_std(i));
    fprintf(fid, "  soft loc err     = %.6f +- %.6f\n", ...
        mainTable.soft_location_error_mean(i), mainTable.soft_location_error_std(i));
    fprintf(fid, "  patch accuracy   = %.6f +- %.6f\n\n", ...
        mainTable.patch_accuracy_mean(i), mainTable.patch_accuracy_std(i));
end

fprintf(fid, "Paired significance summary\n");
fprintf(fid, "---------------------------\n");
for i = 1:height(significanceTable)
    fprintf(fid, "%s | %s\n", ...
        string(significanceTable.comparison_label(i)), ...
        string(significanceTable.metric_label(i)));
    fprintf(fid, "  delta(test-ref)  = %.6f\n", significanceTable.delta_test_minus_ref(i));
    fprintf(fid, "  p-value          = %.6g\n", significanceTable.p_value(i));
    fprintf(fid, "  Cohen's dz       = %.6f\n", significanceTable.cohens_dz(i));
    fprintf(fid, "  winner           = %s\n\n", string(significanceTable.winner(i)));
end
fclose(fid);
end
