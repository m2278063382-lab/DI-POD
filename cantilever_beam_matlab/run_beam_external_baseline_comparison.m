%RUN_BEAM_EXTERNAL_BASELINE_COMPARISON
% -------------------------------------------------------------------------
% 在梁算例中补充两个“非 DI-POD 家族”外部基线，并与现有 4 个方法统一比较：
%   1) Curv-POD
%      只做曲率增强的加权 POD，不使用 DI-POD 的任务驱动贪心选基。
%      用同一套 validation sparse-task score 在 (lambda, rank) 上选最优。
%
%   2) Sensor-library recon + MSE
%      不建立 ROM 基，而是直接用训练库的稀疏传感器模态签名做 kNN 回归，
%      重构整组模态快照，再做 MSE 损伤定位。
%      这是一个“非 ROM 的 SHM 直接定位”基线。
%
% 关键公平性设置：
%   - 与现有主线相同的 train / val / test 划分
%   - 相同的传感器布局 S5
%   - 相同的 validation 噪声水平 [0, 3%]
%   - 相同的 test 主场景 3% 噪声、20 次重复
%   - 所有方法共享同一套噪声随机种子，便于后续做 paired 统计检验
% -------------------------------------------------------------------------

clear; clc; close all;
rng(91);

%% 0. Paths and source data
rootDir = fileparts(mfilename("fullpath"));
sourceBasisFile = fullfile(rootDir, "results", "beam_sparse_task_objective", ...
    "beam_sparse_task_objective_results.mat");
sourceTrainFile = fullfile(rootDir, "results", "pod_dipod_train_test", ...
    "pod_dipod_train_test_results.mat");
outDir = fullfile(rootDir, "results", "beam_external_baselines");
if ~exist(outDir, "dir")
    mkdir(outDir);
end

if ~exist(sourceBasisFile, "file")
    error("Missing source file: %s. Run run_beam_sparse_task_objective.m first.", sourceBasisFile);
end
if ~exist(sourceTrainFile, "file")
    error("Missing source file: %s. Run run_pod_dipod_train_test.m first.", sourceTrainFile);
end

basisData = load(sourceBasisFile, ...
    "params", "healthy", "PhiH", ...
    "basisTrainSet", "valSet", "testSet", ...
    "Bscaled", "evalOptions", ...
    "UPOD", "UDIPOD_sparseRecon", ...
    "UDIPOD_sparseTaskNoPatch", "UDIPOD_sparseTaskFull");
trainData = load(sourceTrainFile, "candidateLambdaList");

params = basisData.params;
healthy = basisData.healthy;
PhiH = basisData.PhiH;
basisTrainSet = basisData.basisTrainSet;
valSet = basisData.valSet;
testSet = basisData.testSet;
Bscaled = basisData.Bscaled;
evalOptions = basisData.evalOptions;
UPOD = basisData.UPOD;
UDIPOD_sparseRecon = basisData.UDIPOD_sparseRecon;
UDIPOD_sparseTask = basisData.UDIPOD_sparseTaskNoPatch;
UDIPOD_sparseTaskPatch = basisData.UDIPOD_sparseTaskFull;
candidateLambdaList = trainData.candidateLambdaList;

fprintf("\nBeam external baseline comparison\n");
fprintf("Basis source: %s\n", sourceBasisFile);
fprintf("Train source: %s\n", sourceTrainFile);

%% 1. Unified settings
rankSelectionList = 5:12;
maxRank = max(rankSelectionList);
sensorName = "S5";
sensorXOverL = [0.15, 0.35, 0.55, 0.75, 0.95];
Cfocus = buildDisplacementSensorMatrix(healthy, sensorXOverL);

validationNoiseLevels = [0, 0.03];
validationNoiseRepeats = 20;
mainNoiseLevel = 0.03;
mainNoiseRepeats = 50;
kList = [1, 3, 5];

% 所有方法共享同一套噪声随机种子，不再按 method 分开取 seed。
validationSeedBase = 31100000;
mainNoiseSeedBase = 31200000;

fprintf("Rank candidates = %s\n", mat2str(rankSelectionList));
fprintf("Curv-POD lambda candidates = %s\n", mat2str(candidateLambdaList, 3));
fprintf("Library k candidates = %s\n", mat2str(kList));
fprintf("Validation noise levels = %s, repeats = %d\n", ...
    mat2str(validationNoiseLevels, 3), validationNoiseRepeats);
fprintf("Main test noise = %.1f%%, repeats = %d\n", 100 * mainNoiseLevel, mainNoiseRepeats);

%% 2. Method registration
methodDefs = [ ...
    makeBasisMethod("POD", "POD", "projection ROM", UPOD, rankSelectionList, NaN), ...
    makeBasisMethod("Curv-POD", "Curv-POD", "enhanced ROM", [], rankSelectionList, NaN), ...
    makeLibraryMethod("Sensor-library recon + MSE", "SensorLib + MSE", ...
        "direct SHM baseline", kList), ...
    makeBasisMethod("DI-POD sparse-recon", "DI-POD recon", ...
        "DI-POD family", UDIPOD_sparseRecon, rankSelectionList, NaN), ...
    makeBasisMethod("Task-oriented DI-POD", "Task DI-POD", ...
        "DI-POD family", UDIPOD_sparseTask, rankSelectionList, NaN), ...
    makeBasisMethod("Task-oriented DI-POD + patch term", "Task DI-POD + patch", ...
        "DI-POD family", UDIPOD_sparseTaskPatch, rankSelectionList, NaN)];

%% 3. Validation scan for all methods
validationRows = struct( ...
    "method", {}, ...
    "short_name", {}, ...
    "family", {}, ...
    "rank_r", {}, ...
    "selected_lambda", {}, ...
    "selected_k", {}, ...
    "validation_score", {}, ...
    "validation_sparse_di_mean", {}, ...
    "validation_sparse_soft_location_mean", {}, ...
    "validation_sparse_patch_metric_mean", {}, ...
    "validation_sparse_patch_penalty_mean", {}, ...
    "validation_sparse_recon_err_mean", {}, ...
    "validation_sparse_di_std", {}, ...
    "validation_sparse_soft_location_std", {}, ...
    "validation_sparse_patch_metric_std", {}, ...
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
                    Ucurv = computeWeightedPOD(basisTrainSet.Xfull, W, maxRank);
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
            library = buildCaseLibrary(basisTrainSet, Cfocus);
            for iK = 1:numel(M.kList)
                kValue = M.kList(iK);
                stats = evaluateLibraryAcrossNoiseCommonSeeds( ...
                    library, kValue, valSet, healthy, PhiH, ...
                    validationNoiseLevels, validationNoiseRepeats, ...
                    evalOptions, validationSeedBase);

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

%% 4. Main 3% repeated-noise comparison using selected configs
mainRows = struct( ...
    "method", {}, ...
    "short_name", {}, ...
    "family", {}, ...
    "best_rank_validation", {}, ...
    "selected_lambda", {}, ...
    "selected_k", {}, ...
    "noise_level", {}, ...
    "noise_percent", {}, ...
    "n_repeats", {}, ...
    "validation_score", {}, ...
    "validation_di_mean", {}, ...
    "validation_soft_location_mean", {}, ...
    "validation_patch_metric_mean", {}, ...
    "recon_err_mean", {}, ...
    "recon_err_std", {}, ...
    "di_err_mean", {}, ...
    "di_err_std", {}, ...
    "di_err_max_mean", {}, ...
    "di_err_max_std", {}, ...
    "soft_location_error_mean", {}, ...
    "soft_location_error_std", {}, ...
    "patch_metric_mean", {}, ...
    "patch_metric_std", {}, ...
    "patch_accuracy_pm2_mean", {}, ...
    "patch_accuracy_pm2_std", {}, ...
    "peak_location_error_mean", {}, ...
    "peak_location_error_std", {});
rawRows = struct( ...
    "method", {}, ...
    "short_name", {}, ...
    "family", {}, ...
    "best_rank_validation", {}, ...
    "selected_lambda", {}, ...
    "selected_k", {}, ...
    "noise_level", {}, ...
    "noise_percent", {}, ...
    "repeat_id", {}, ...
    "recon_err_full", {}, ...
    "di_err_mean", {}, ...
    "di_err_max", {}, ...
    "patch_accuracy_pm2", {}, ...
    "patch_proximity", {}, ...
    "location_error_mean", {}, ...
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
        U = computeWeightedPOD(basisTrainSet.Xfull, W, maxRank);
        [stats, rawTable] = evaluateBasisRepeatedAtNoise( ...
            U(:, 1:selectedRank), Cfocus, testSet, healthy, PhiH, ...
            mainNoiseLevel, mainNoiseRepeats, evalOptions, mainNoiseSeedBase);
    elseif methodName == "Sensor-library recon + MSE"
        library = buildCaseLibrary(basisTrainSet, Cfocus);
        [stats, rawTable] = evaluateLibraryRepeatedAtNoise( ...
            library, selectedK, testSet, healthy, PhiH, mainNoiseLevel, ...
            mainNoiseRepeats, evalOptions, mainNoiseSeedBase);
    else
        U = lookupExistingBasis(methodName, UPOD, UDIPOD_sparseRecon, UDIPOD_sparseTask, UDIPOD_sparseTaskPatch);
        [stats, rawTable] = evaluateBasisRepeatedAtNoise( ...
            U(:, 1:selectedRank), Cfocus, testSet, healthy, PhiH, ...
            mainNoiseLevel, mainNoiseRepeats, evalOptions, mainNoiseSeedBase);
    end

    mainId = mainId + 1;
    mainRows(mainId).method = methodName; %#ok<SAGROW>
    mainRows(mainId).short_name = shortName;
    mainRows(mainId).family = family;
    mainRows(mainId).best_rank_validation = selectedRank;
    mainRows(mainId).selected_lambda = selectedLambda;
    mainRows(mainId).selected_k = selectedK;
    mainRows(mainId).noise_level = mainNoiseLevel;
    mainRows(mainId).noise_percent = 100 * mainNoiseLevel;
    mainRows(mainId).n_repeats = mainNoiseRepeats;
    mainRows(mainId).validation_score = bestConfigTable.validation_score(iMethod);
    mainRows(mainId).validation_di_mean = bestConfigTable.validation_sparse_di_mean(iMethod);
    mainRows(mainId).validation_soft_location_mean = bestConfigTable.validation_sparse_soft_location_mean(iMethod);
    mainRows(mainId).validation_patch_metric_mean = bestConfigTable.validation_sparse_patch_metric_mean(iMethod);
    mainRows(mainId).recon_err_mean = stats.reconErrFullMean;
    mainRows(mainId).recon_err_std = stats.reconErrFullStd;
    mainRows(mainId).di_err_mean = stats.diErrMeanMean;
    mainRows(mainId).di_err_std = stats.diErrMeanStd;
    mainRows(mainId).di_err_max_mean = stats.diErrMaxMean;
    mainRows(mainId).di_err_max_std = stats.diErrMaxStd;
    mainRows(mainId).soft_location_error_mean = stats.softLocErrorMeanMean;
    mainRows(mainId).soft_location_error_std = stats.softLocErrorMeanStd;
    mainRows(mainId).patch_metric_mean = stats.patchProximityMean;
    mainRows(mainId).patch_metric_std = stats.patchProximityStd;
    mainRows(mainId).patch_accuracy_pm2_mean = stats.locAccuracyPm2Mean;
    mainRows(mainId).patch_accuracy_pm2_std = stats.locAccuracyPm2Std;
    mainRows(mainId).peak_location_error_mean = stats.locErrorMeanMean;
    mainRows(mainId).peak_location_error_std = stats.locErrorMeanStd;

    rawStruct = table2struct(rawTable);
    for j = 1:numel(rawStruct)
        rawId = rawId + 1;
        rawRows(rawId).method = methodName; %#ok<SAGROW>
        rawRows(rawId).short_name = shortName;
        rawRows(rawId).family = family;
        rawRows(rawId).best_rank_validation = selectedRank;
        rawRows(rawId).selected_lambda = selectedLambda;
        rawRows(rawId).selected_k = selectedK;
        rawRows(rawId).noise_level = mainNoiseLevel;
        rawRows(rawId).noise_percent = 100 * mainNoiseLevel;
        rawRows(rawId).repeat_id = rawStruct(j).repeat_id;
        rawRows(rawId).recon_err_full = rawStruct(j).recon_err_full;
        rawRows(rawId).di_err_mean = rawStruct(j).di_err_mean;
        rawRows(rawId).di_err_max = rawStruct(j).di_err_max;
        rawRows(rawId).patch_accuracy_pm2 = rawStruct(j).patch_accuracy_pm2;
        rawRows(rawId).patch_proximity = rawStruct(j).patch_proximity;
        rawRows(rawId).location_error_mean = rawStruct(j).location_error_mean;
        rawRows(rawId).soft_location_error_mean = rawStruct(j).soft_location_error_mean;
    end
end

mainTable = struct2table(mainRows);
rawMainTable = struct2table(rawRows);
writetable(mainTable, fullfile(outDir, "beam_external_baseline_main_s5_noise3.csv"));
writetable(rawMainTable, fullfile(outDir, "beam_external_baseline_main_s5_noise3_raw.csv"));

comparisonDefs = makeComparisonDefs();
metricDefs = makeBeamMetricDefs();
significanceTable = buildPairedSignificanceTable(rawMainTable, comparisonDefs, metricDefs);
writetable(significanceTable, fullfile(outDir, "beam_external_baseline_significance.csv"));

save(fullfile(outDir, "beam_external_baseline_results.mat"), ...
    "params", "healthy", "PhiH", ...
    "basisTrainSet", "valSet", "testSet", ...
    "Bscaled", "evalOptions", ...
    "rankSelectionList", "candidateLambdaList", "kList", ...
    "validationNoiseLevels", "validationNoiseRepeats", ...
    "mainNoiseLevel", "mainNoiseRepeats", ...
    "validationSeedBase", "mainNoiseSeedBase", ...
    "validationTable", "bestConfigTable", "mainTable", "rawMainTable", ...
    "significanceTable");

writeNotes(outDir, rankSelectionList, candidateLambdaList, kList, ...
    validationNoiseLevels, validationNoiseRepeats, mainNoiseLevel, ...
    mainNoiseRepeats, bestConfigTable, mainTable, significanceTable);

fprintf("\nBeam external baseline outputs saved to:\n%s\n", outDir);
fprintf("Recommended files:\n");
fprintf("1) validation_candidate_scan.csv\n");
fprintf("2) best_config_summary.csv\n");
fprintf("3) beam_external_baseline_main_s5_noise3.csv\n");
fprintf("4) beam_external_baseline_main_s5_noise3_raw.csv\n");
fprintf("5) beam_external_baseline_significance.csv\n");

function M = makeBasisMethod(methodName, shortName, family, U, rankList, selectedLambda)
M.method = string(methodName);
M.short_name = string(shortName);
M.family = string(family);
M.kind = "basis";
M.U = U;
M.rankList = rankList(:).';
M.selectedLambda = selectedLambda;
M.kList = [];
end

function M = makeLibraryMethod(methodName, shortName, family, kList)
M.method = string(methodName);
M.short_name = string(shortName);
M.family = string(family);
M.kind = "library";
M.U = [];
M.rankList = 0;
M.selectedLambda = NaN;
M.kList = kList(:).';
end

function row = makeValidationRow(M, rankValue, lambdaValue, kValue, stats)
row.method = M.method;
row.short_name = M.short_name;
row.family = M.family;
row.rank_r = rankValue;
row.selected_lambda = lambdaValue;
row.selected_k = kValue;
row.validation_score = computeBeamValidationScore(stats);
row.validation_sparse_di_mean = stats.diErrMean;
row.validation_sparse_soft_location_mean = stats.softLocErrorMean;
row.validation_sparse_patch_metric_mean = stats.patchProximity;
row.validation_sparse_patch_penalty_mean = 1 - stats.patchProximity;
row.validation_sparse_recon_err_mean = stats.reconErrFull;
row.validation_sparse_di_std = stats.diErrStdAcrossNoise;
row.validation_sparse_soft_location_std = stats.softLocErrorStdAcrossNoise;
row.validation_sparse_patch_metric_std = stats.patchProximityStdAcrossNoise;
row.validation_sparse_recon_err_std = stats.reconErrStdAcrossNoise;
end

function score = computeBeamValidationScore(stats)
score = stats.diErrMean + stats.softLocErrorMean + (1 - stats.patchProximity);
end

function bestTable = selectBestConfigs(validationTable)
methods = unique(string(validationTable.method), "stable");
rows = struct( ...
    "method", {}, ...
    "short_name", {}, ...
    "family", {}, ...
    "best_rank_validation", {}, ...
    "selected_lambda", {}, ...
    "selected_k", {}, ...
    "validation_score", {}, ...
    "validation_sparse_di_mean", {}, ...
    "validation_sparse_soft_location_mean", {}, ...
    "validation_sparse_patch_metric_mean", {}, ...
    "validation_sparse_recon_err_mean", {});

for i = 1:numel(methods)
    mask = string(validationTable.method) == methods(i);
    T = validationTable(mask, :);
    [bestScore, idx] = min(T.validation_score);
    rows(i).method = methods(i); %#ok<AGROW>
    rows(i).short_name = string(T.short_name(idx));
    rows(i).family = string(T.family(idx));
    rows(i).best_rank_validation = T.rank_r(idx);
    rows(i).selected_lambda = T.selected_lambda(idx);
    rows(i).selected_k = T.selected_k(idx);
    rows(i).validation_score = bestScore;
    rows(i).validation_sparse_di_mean = T.validation_sparse_di_mean(idx);
    rows(i).validation_sparse_soft_location_mean = T.validation_sparse_soft_location_mean(idx);
    rows(i).validation_sparse_patch_metric_mean = T.validation_sparse_patch_metric_mean(idx);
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
    "patch_accuracy_pm2_mean", {}, ...
    "patch_accuracy_pm2_std", {}, ...
    "patch_proximity_mean", {}, ...
    "patch_proximity_std", {}, ...
    "location_error_mean", {}, ...
    "location_error_std", {}, ...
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
    rows(rowId).patch_accuracy_pm2_mean = stats.locAccuracyPm2Mean;
    rows(rowId).patch_accuracy_pm2_std = stats.locAccuracyPm2Std;
    rows(rowId).patch_proximity_mean = stats.patchProximityMean;
    rows(rowId).patch_proximity_std = stats.patchProximityStd;
    rows(rowId).location_error_mean = stats.locErrorMeanMean;
    rows(rowId).location_error_std = stats.locErrorMeanStd;
    rows(rowId).soft_location_error_mean = stats.softLocErrorMeanMean;
    rows(rowId).soft_location_error_std = stats.softLocErrorMeanStd;
end

perNoiseTable = struct2table(rows);
aggregateStats.reconErrFull = mean(perNoiseTable.recon_err_full_mean);
aggregateStats.diErrMean = mean(perNoiseTable.di_err_mean);
aggregateStats.diErrMax = mean(perNoiseTable.di_err_max_mean);
aggregateStats.locAccuracyPm2 = mean(perNoiseTable.patch_accuracy_pm2_mean);
aggregateStats.patchProximity = mean(perNoiseTable.patch_proximity_mean);
aggregateStats.locErrorMean = mean(perNoiseTable.location_error_mean);
aggregateStats.softLocErrorMean = mean(perNoiseTable.soft_location_error_mean);
aggregateStats.reconErrStdAcrossNoise = mean(perNoiseTable.recon_err_full_std);
aggregateStats.diErrStdAcrossNoise = mean(perNoiseTable.di_err_std);
aggregateStats.locAccuracyPm2StdAcrossNoise = mean(perNoiseTable.patch_accuracy_pm2_std);
aggregateStats.patchProximityStdAcrossNoise = mean(perNoiseTable.patch_proximity_std);
aggregateStats.softLocErrorStdAcrossNoise = mean(perNoiseTable.soft_location_error_std);
end

function [stats, rawTable] = evaluateBasisRepeatedAtNoise( ...
    Ur, C, setData, healthy, PhiH, noiseLevel, nRepeats, evalOptions, seedBase)
rawRows = struct( ...
    "repeat_id", {}, ...
    "recon_err_full", {}, ...
    "di_err_mean", {}, ...
    "di_err_max", {}, ...
    "patch_accuracy_pm2", {}, ...
    "patch_proximity", {}, ...
    "location_error_mean", {}, ...
    "soft_location_error_mean", {});

for iRep = 1:nRepeats
    rng(seedBase + iRep);
    metrics = evaluateBasisSparseSensors(Ur, C, setData, healthy, PhiH, noiseLevel, evalOptions);

    rawRows(iRep).repeat_id = iRep; %#ok<AGROW>
    rawRows(iRep).recon_err_full = metrics.reconErrFull;
    rawRows(iRep).di_err_mean = metrics.diErrMean;
    rawRows(iRep).di_err_max = metrics.diErrMax;
    rawRows(iRep).patch_accuracy_pm2 = metrics.locAccuracyPm2;
    rawRows(iRep).patch_proximity = metrics.patchProximity;
    rawRows(iRep).location_error_mean = metrics.locErrorMean;
    rawRows(iRep).soft_location_error_mean = metrics.softLocErrorMean;
end

rawTable = struct2table(rawRows);
stats = summarizeBeamRawTable(rawTable);
end

function [aggregateStats, perNoiseTable] = evaluateLibraryAcrossNoiseCommonSeeds( ...
    library, kValue, setData, healthy, PhiH, noiseLevels, noiseRepeats, evalOptions, seedBase)
rows = struct( ...
    "noise_level", {}, ...
    "n_repeats", {}, ...
    "recon_err_full_mean", {}, ...
    "recon_err_full_std", {}, ...
    "di_err_mean", {}, ...
    "di_err_std", {}, ...
    "di_err_max_mean", {}, ...
    "di_err_max_std", {}, ...
    "patch_accuracy_pm2_mean", {}, ...
    "patch_accuracy_pm2_std", {}, ...
    "patch_proximity_mean", {}, ...
    "patch_proximity_std", {}, ...
    "location_error_mean", {}, ...
    "location_error_std", {}, ...
    "soft_location_error_mean", {}, ...
    "soft_location_error_std", {});
rowId = 0;

for iNoise = 1:numel(noiseLevels)
    noiseLevel = noiseLevels(iNoise);
    repeatCount = chooseRepeatCount(noiseLevel, noiseRepeats);
    [stats, ~] = evaluateLibraryRepeatedAtNoise( ...
        library, kValue, setData, healthy, PhiH, noiseLevel, repeatCount, ...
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
    rows(rowId).patch_accuracy_pm2_mean = stats.locAccuracyPm2Mean;
    rows(rowId).patch_accuracy_pm2_std = stats.locAccuracyPm2Std;
    rows(rowId).patch_proximity_mean = stats.patchProximityMean;
    rows(rowId).patch_proximity_std = stats.patchProximityStd;
    rows(rowId).location_error_mean = stats.locErrorMeanMean;
    rows(rowId).location_error_std = stats.locErrorMeanStd;
    rows(rowId).soft_location_error_mean = stats.softLocErrorMeanMean;
    rows(rowId).soft_location_error_std = stats.softLocErrorMeanStd;
end

perNoiseTable = struct2table(rows);
aggregateStats.reconErrFull = mean(perNoiseTable.recon_err_full_mean);
aggregateStats.diErrMean = mean(perNoiseTable.di_err_mean);
aggregateStats.diErrMax = mean(perNoiseTable.di_err_max_mean);
aggregateStats.locAccuracyPm2 = mean(perNoiseTable.patch_accuracy_pm2_mean);
aggregateStats.patchProximity = mean(perNoiseTable.patch_proximity_mean);
aggregateStats.locErrorMean = mean(perNoiseTable.location_error_mean);
aggregateStats.softLocErrorMean = mean(perNoiseTable.soft_location_error_mean);
aggregateStats.reconErrStdAcrossNoise = mean(perNoiseTable.recon_err_full_std);
aggregateStats.diErrStdAcrossNoise = mean(perNoiseTable.di_err_std);
aggregateStats.locAccuracyPm2StdAcrossNoise = mean(perNoiseTable.patch_accuracy_pm2_std);
aggregateStats.patchProximityStdAcrossNoise = mean(perNoiseTable.patch_proximity_std);
aggregateStats.softLocErrorStdAcrossNoise = mean(perNoiseTable.soft_location_error_std);
end

function [stats, rawTable] = evaluateLibraryRepeatedAtNoise( ...
    library, kValue, setData, healthy, PhiH, noiseLevel, nRepeats, evalOptions, seedBase)
rawRows = struct( ...
    "repeat_id", {}, ...
    "recon_err_full", {}, ...
    "di_err_mean", {}, ...
    "di_err_max", {}, ...
    "patch_accuracy_pm2", {}, ...
    "patch_proximity", {}, ...
    "location_error_mean", {}, ...
    "soft_location_error_mean", {});

for iRep = 1:nRepeats
    rng(seedBase + iRep);
    metrics = evaluateLibrarySparseSensors(library, kValue, setData, healthy, PhiH, noiseLevel, evalOptions);

    rawRows(iRep).repeat_id = iRep; %#ok<AGROW>
    rawRows(iRep).recon_err_full = metrics.reconErrFull;
    rawRows(iRep).di_err_mean = metrics.diErrMean;
    rawRows(iRep).di_err_max = metrics.diErrMax;
    rawRows(iRep).patch_accuracy_pm2 = metrics.locAccuracyPm2;
    rawRows(iRep).patch_proximity = metrics.patchProximity;
    rawRows(iRep).location_error_mean = metrics.locErrorMean;
    rawRows(iRep).soft_location_error_mean = metrics.softLocErrorMean;
end

rawTable = struct2table(rawRows);
stats = summarizeBeamRawTable(rawTable);
end

function stats = summarizeBeamRawTable(rawTable)
stats.reconErrFullMean = mean(rawTable.recon_err_full);
stats.reconErrFullStd = std(rawTable.recon_err_full, 0);
stats.diErrMeanMean = mean(rawTable.di_err_mean);
stats.diErrMeanStd = std(rawTable.di_err_mean, 0);
stats.diErrMaxMean = mean(rawTable.di_err_max);
stats.diErrMaxStd = std(rawTable.di_err_max, 0);
stats.locAccuracyPm2Mean = mean(rawTable.patch_accuracy_pm2);
stats.locAccuracyPm2Std = std(rawTable.patch_accuracy_pm2, 0);
stats.patchProximityMean = mean(rawTable.patch_proximity);
stats.patchProximityStd = std(rawTable.patch_proximity, 0);
stats.locErrorMeanMean = mean(rawTable.location_error_mean);
stats.locErrorMeanStd = std(rawTable.location_error_mean, 0);
stats.softLocErrorMeanMean = mean(rawTable.soft_location_error_mean);
stats.softLocErrorMeanStd = std(rawTable.soft_location_error_mean, 0);
end

function metrics = evaluateBasisSparseSensors(Ur, C, setData, healthy, PhiH, noiseLevel, evalOptions)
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

metrics.reconErrFull = norm(setData.Xfull - Xhat, "fro") / (norm(setData.Xfull, "fro") + eps);
[metrics.diErrMean, metrics.diErrMax, ~, ~, metrics.locAccuracyPm2, ~, ...
    metrics.locErrorMean, metrics.softLocErrorMean, metrics.patchProximity] = ...
    evaluateDamageIndicatorFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions);
end

function library = buildCaseLibrary(trainSet, C)
nCases = trainSet.nCases;
nModes = trainSet.nModes;
library.nCases = nCases;
library.nModes = nModes;
library.C = C;
library.signatures = zeros(size(C, 1) * nModes, nCases);
library.caseSnapshots = cell(nCases, 1);

for caseId = 1:nCases
    cols = (caseId - 1) * nModes + (1:nModes);
    Ycase = C * trainSet.Xfull(:, cols);
    library.signatures(:, caseId) = Ycase(:);
    library.caseSnapshots{caseId} = trainSet.Xfull(:, cols);
end
end

function metrics = evaluateLibrarySparseSensors(library, kValue, setData, healthy, PhiH, noiseLevel, evalOptions)
nModes = setData.nModes;
nCases = setData.nCases;
Xhat = zeros(size(setData.Xfull));

for caseId = 1:nCases
    cols = (caseId - 1) * nModes + (1:nModes);
    Yquery = library.C * setData.Xfull(:, cols);

    if noiseLevel > 0
        for j = 1:nModes
            sigma = noiseLevel * max(std(Yquery(:, j)), 1e-12);
            Yquery(:, j) = Yquery(:, j) + sigma * randn(size(Yquery(:, j)));
        end
    end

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

    XcaseHat = zeros(size(library.caseSnapshots{1}));
    for iNbr = 1:numel(idx)
        XcaseHat = XcaseHat + weights(iNbr) * library.caseSnapshots{idx(iNbr)};
    end
    Xhat(:, cols) = XcaseHat;
end

metrics.reconErrFull = norm(setData.Xfull - Xhat, "fro") / (norm(setData.Xfull, "fro") + eps);
[metrics.diErrMean, metrics.diErrMax, ~, ~, metrics.locAccuracyPm2, ~, ...
    metrics.locErrorMean, metrics.softLocErrorMean, metrics.patchProximity] = ...
    evaluateDamageIndicatorFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions);
end

function [diErrMean, diErrMax, locAccuracy, locAccuracyPm1, locAccuracyPm2, ...
    locAccuracyPm3, locErrorMean, softLocErrorMean, patchProximityMean] = ...
    evaluateDamageIndicatorFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions)
nCases = setData.nCases;
nModes = setData.nModes;

diErrCase = zeros(nCases, 1);
locHit = zeros(nCases, 1);
locHitPm1 = zeros(nCases, 1);
locHitPm2 = zeros(nCases, 1);
locHitPm3 = zeros(nCases, 1);
locError = zeros(nCases, 1);
softLocError = zeros(nCases, 1);
patchProximity = zeros(nCases, 1);

for caseId = 1:nCases
    if setData.caseSummary(caseId, 2) == 0
        diErrCase(caseId) = NaN;
        locHit(caseId) = NaN;
        locHitPm1(caseId) = NaN;
        locHitPm2(caseId) = NaN;
        locHitPm3(caseId) = NaN;
        locError(caseId) = NaN;
        softLocError(caseId) = NaN;
        patchProximity(caseId) = NaN;
        continue;
    end

    cols = (caseId - 1) * nModes + (1:nModes);
    PhiTrue = setData.PhiCaseTrue{caseId};
    PhiHat = Xhat(:, cols);
    PhiHat = alignModeSigns(PhiTrue, PhiHat);

    [~, ~, diHat] = modalStrainEnergyIndex(healthy, PhiH, PhiHat, nModes);
    diTrue = setData.damageIndicators(:, caseId);
    diErrCase(caseId) = norm(diTrue - diHat) / (norm(diTrue) + eps);

    [~, predElem] = max(diHat);
    trueElem = round(setData.caseSummary(caseId, 2));
    elemError = abs(predElem - trueElem);
    locHit(caseId) = double(elemError == 0);
    locHitPm1(caseId) = double(elemError <= 1);
    locHitPm2(caseId) = double(elemError <= 2);
    locHitPm3(caseId) = double(elemError <= 3);

    xPred = healthy.elemCenters(predElem) / healthy.L;
    xTrue = healthy.elemCenters(trueElem) / healthy.L;
    xTrueContinuous = setData.caseSummary(caseId, 3);
    locError(caseId) = abs(xPred - xTrue);

    diMass = max(diHat(:), 0);
    if sum(diMass) <= eps
        patchProximity(caseId) = 0;
    else
        xElem = healthy.elemCenters(:) / healthy.L;
        patchWeight = exp(-((xElem - xTrueContinuous) / evalOptions.patchRadius) .^ 2);
        patchProximity(caseId) = sum(patchWeight .* diMass) / (sum(diMass) + eps);
    end

    xSoft = softDamageLocation(diHat, healthy, evalOptions.softLocPower);
    softLocError(caseId) = abs(xSoft - xTrueContinuous);
end

diErrMean = mean(diErrCase, "omitnan");
diErrMax = max(diErrCase, [], "omitnan");
locAccuracy = mean(locHit, "omitnan");
locAccuracyPm1 = mean(locHitPm1, "omitnan");
locAccuracyPm2 = mean(locHitPm2, "omitnan");
locAccuracyPm3 = mean(locHitPm3, "omitnan");
locErrorMean = mean(locError, "omitnan");
softLocErrorMean = mean(softLocError, "omitnan");
patchProximityMean = mean(patchProximity, "omitnan");
end

function xSoft = softDamageLocation(diCurve, healthy, powerValue)
diCurve = max(diCurve(:), 0);
weights = diCurve .^ powerValue;
weightSum = sum(weights);

if weightSum <= eps
    [~, idx] = max(diCurve);
    xSoft = healthy.elemCenters(idx) / healthy.L;
else
    xElem = healthy.elemCenters(:) / healthy.L;
    xSoft = sum(xElem .* weights) / weightSum;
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
        "POD vs Task-oriented DI-POD + patch term", ...
        "Task-oriented DI-POD vs Task-oriented DI-POD + patch term"}, ...
    "ref_method", { ...
        "POD", ...
        "POD", ...
        "Task-oriented DI-POD"}, ...
    "test_method", { ...
        "Task-oriented DI-POD", ...
        "Task-oriented DI-POD + patch term", ...
        "Task-oriented DI-POD + patch term"});
end

function defs = makeBeamMetricDefs()
defs = struct( ...
    "metric_label", { ...
        "DI error", ...
        "Soft location error", ...
        "Patch proximity", ...
        "Reconstruction error"}, ...
    "metric_field", { ...
        "di_err_mean", ...
        "soft_location_error_mean", ...
        "patch_proximity", ...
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

function C = buildDisplacementSensorMatrix(model, xOverL)
nSensor = numel(xOverL);
C = zeros(nSensor, model.nDof);

for i = 1:nSensor
    [~, nodeId] = min(abs(model.nodeCoords / model.L - xOverL(i)));
    wDof = 2 * nodeId - 1;
    C(i, wDof) = 1;
end
end

function writeNotes(outDir, rankSelectionList, lambdaList, kList, ...
    validationNoiseLevels, validationNoiseRepeats, mainNoiseLevel, ...
    mainNoiseRepeats, bestConfigTable, mainTable, significanceTable)
fid = fopen(fullfile(outDir, "beam_external_baseline_notes.txt"), "w");
fprintf(fid, "Beam external baseline comparison\n");
fprintf(fid, "================================\n\n");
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
    fprintf(fid, "  val soft loc    = %.6f\n", bestConfigTable.validation_sparse_soft_location_mean(i));
    fprintf(fid, "  val patch metric= %.6f\n\n", bestConfigTable.validation_sparse_patch_metric_mean(i));
end

fprintf(fid, "Main 3%% repeated-noise comparison\n");
fprintf(fid, "---------------------------------\n");
for i = 1:height(mainTable)
    fprintf(fid, "%s\n", string(mainTable.method(i)));
    fprintf(fid, "  DI error        = %.6f +/- %.6f\n", ...
        mainTable.di_err_mean(i), mainTable.di_err_std(i));
    fprintf(fid, "  soft loc        = %.6f +/- %.6f\n", ...
        mainTable.soft_location_error_mean(i), mainTable.soft_location_error_std(i));
    fprintf(fid, "  patch metric    = %.6f +/- %.6f\n", ...
        mainTable.patch_metric_mean(i), mainTable.patch_metric_std(i));
    fprintf(fid, "  recon error     = %.6f +/- %.6f\n\n", ...
        mainTable.recon_err_mean(i), mainTable.recon_err_std(i));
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
