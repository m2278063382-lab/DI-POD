%RUN_CROSS_STIFFENED_PLATE_SPARSE_TASK_OBJECTIVE
% -------------------------------------------------------------------------
% 二维板稀疏传感器目标函数改造实验
%
% 本脚本完成 3 件事：
% 1) 将 sparse-task objective 拆成 3 个独立权重：
%       - wSparseDI
%       - wSparseSoft
%       - wSparsePatch
% 2) 用 validation 集自动选择每种方法的最优 rank，而不是固定 r = 12
% 3) 对 3% 噪声做 20 次随机重复实验，输出 mean ± std
%
% 对比方法：
%   1) POD
%   2) DI-POD sparse-recon objective
%   3) DI-POD sparse-task objective
%
% 输出目录：
%   ./results/cross_stiffened_plate_sparse_task_objective/
% -------------------------------------------------------------------------

clear; clc; close all;
rng(23);

%% 0. Paths and input data
rootDir = fileparts(mfilename("fullpath"));
sourceFile = fullfile(rootDir, "results", "cross_stiffened_plate_pod_dipod_train_test", ...
    "cross_stiffened_plate_pod_dipod_train_test_results.mat");
outDir = fullfile(rootDir, "results", "cross_stiffened_plate_sparse_task_objective");
if ~exist(outDir, "dir")
    mkdir(outDir);
end

if ~exist(sourceFile, "file")
    error("Missing stiffened-panel source file: %s. Run run_cross_stiffened_plate_pod_dipod_train_test.m first.", ...
        sourceFile);
end

data = load(sourceFile, ...
    "params", "healthy", "PhiH", ...
    "trainSet", "valSet", "testSet", ...
    "Bscaled", "evalOptions", "UPOD", "UDIPOD");

params = data.params;
healthy = data.healthy;
PhiH = data.PhiH;
trainSet = data.trainSet;
valSet = data.valSet;
testSet = data.testSet;
Bscaled = data.Bscaled;
evalOptions = data.evalOptions;
UPOD = data.UPOD;
UDIPOD_sparseRecon = data.UDIPOD;

fprintf("\nCross-stiffened panel sparse-task objective experiment\n");
fprintf("Loaded source: %s\n", sourceFile);
fprintf("Train / val / test cases: %d / %d / %d\n", ...
    trainSet.nCases, valSet.nCases, testSet.nCases);

%% 1. Settings
maxRank = 12;
rankSelectionList = 6:maxRank;
rankPlotList = [6, 8, 10, 12];
rankPlotList = rankPlotList(rankPlotList >= min(rankSelectionList) & ...
    rankPlotList <= max(rankSelectionList));

candidateLambdaList = [0.03, 0.10, 0.30, 1.0, 3.0];

weights.wDI = 1.0;
weights.wLoc = 0.0;
weights.wSoftLoc = 1.0;
weights.wRecon = 0.05;
weights.wCurv = 0.05;
weights.wSparseDI = 1.0;
weights.wSparseSoft = 1.0;
weights.wSparsePatch = 1.0;
wSparsePatchList = [0.00, 0.25, 0.50, 0.75, 1.00];
sparseTaskWeights = cell(numel(wSparsePatchList), 1);
for iPatch = 1:numel(wSparsePatchList)
    sparseTaskWeights{iPatch} = weights;
    sparseTaskWeights{iPatch}.wSparsePatch = wSparsePatchList(iPatch);
end
weightsNoPatch = sparseTaskWeights{1};
weightsFull = sparseTaskWeights{end};

sensorName = "S9";
sensorCoords = [ ...
    0.20, 0.20; 0.50, 0.20; 0.80, 0.20; ...
    0.20, 0.50; 0.50, 0.50; 0.80, 0.50; ...
    0.20, 0.80; 0.50, 0.80; 0.80, 0.80];
Cfocus = buildPlateDisplacementSensorMatrix(healthy, sensorCoords);

validationNoiseLevels = [0, 0.03];
validationNoiseRepeats = 20;
testNoiseLevels = [0, 0.03];
testNoiseRepeats = 20;
mainNoiseLevel = 0.03;

fprintf("Rank selection range = %s\n", mat2str(rankSelectionList));
fprintf("Validation sparse noise levels = %s, repeats = %d\n", ...
    mat2str(validationNoiseLevels, 3), validationNoiseRepeats);
fprintf("Test sparse noise levels = %s, repeats = %d\n", ...
    mat2str(testNoiseLevels, 3), testNoiseRepeats);
fprintf("Sparse weights: wDI = %.2f, wSoft = %.2f, wPatch = %.2f\n", ...
    weights.wSparseDI, weights.wSparseSoft, weights.wSparsePatch);
fprintf("Scanned sparse-task wPatch values = %s\n", mat2str(wSparsePatchList, 3));

%% 2. Build sparse-task DI-POD bases for wSparsePatch sensitivity
UDIPOD_sparseTaskPatch = cell(numel(wSparsePatchList), 1);
sparseTaskInfoPatch = cell(numel(wSparsePatchList), 1);
sparseTaskNames = strings(numel(wSparsePatchList), 1);

for iPatch = 1:numel(wSparsePatchList)
    sparseTaskNames(iPatch) = sprintf("DI-POD sparse-task wPatch=%.2f", wSparsePatchList(iPatch));
    fprintf("\nBuild sparse-task DI-POD for %s\n", sparseTaskNames(iPatch));
    [UDIPOD_sparseTaskPatch{iPatch}, sparseTaskInfoPatch{iPatch}] = computeObjectiveDIPODPlateSparseTask( ...
        trainSet, valSet, healthy, PhiH, Bscaled, maxRank, ...
        candidateLambdaList, sparseTaskWeights{iPatch}, Cfocus, validationNoiseLevels, ...
        validationNoiseRepeats, evalOptions);
end

UDIPOD_sparseTaskNoPatch = UDIPOD_sparseTaskPatch{1};
UDIPOD_sparseTaskFull = UDIPOD_sparseTaskPatch{end};
sparseTaskInfoNoPatch = sparseTaskInfoPatch{1};
sparseTaskInfoFull = sparseTaskInfoPatch{end};

%% 3. Evaluate all methods on the test set over rankSelectionList
methodNames = [ ...
    "POD"; ...
    "DI-POD sparse-recon"; ...
    sparseTaskNames];
methodBases = [ ...
    {UPOD}; ...
    {UDIPOD_sparseRecon}; ...
    UDIPOD_sparseTaskPatch(:)];
methodScoreWeights = [ ...
    {weights}; ...
    {weights}; ...
    sparseTaskWeights(:)];
methodDesignPatch = [NaN; NaN; wSparsePatchList(:)];

[fullTable, sparseRawTable, sparseSummaryTable] = evaluateMethodsOverRanks( ...
    methodNames, methodBases, rankSelectionList, Cfocus, sensorName, ...
    healthy, PhiH, testSet, testNoiseLevels, testNoiseRepeats, evalOptions);

writetable(fullTable, fullfile(outDir, "sparse_task_full_projection.csv"));
writetable(sparseRawTable, fullfile(outDir, "sparse_task_sensor_repeat_raw.csv"));
writetable(sparseSummaryTable, fullfile(outDir, "sparse_task_sensor_summary.csv"));

%% 4. Validation-based automatic best rank
validationTable = evaluateValidationRanks( ...
    methodNames, methodBases, rankSelectionList, Cfocus, ...
    healthy, PhiH, valSet, validationNoiseLevels, validationNoiseRepeats, ...
    evalOptions, methodScoreWeights);
writetable(validationTable, fullfile(outDir, "validation_rank_scores.csv"));

bestRankTable = selectBestRanks(validationTable);
writetable(bestRankTable, fullfile(outDir, "validation_best_rank_summary.csv"));

%% 5. Main comparison table using automatic best rank
mainTable = buildAutoRankMainTable( ...
    methodNames, bestRankTable, fullTable, sparseSummaryTable, mainNoiseLevel);
mainTable.design_wSparsePatch = methodDesignPatch;
writetable(mainTable, fullfile(outDir, "sparse_task_auto_rank_comparison.csv"));

patchSensitivityMask = startsWith(string(mainTable.method), "DI-POD sparse-task wPatch=");
patchSensitivityTable = mainTable(patchSensitivityMask, :);
writetable(patchSensitivityTable, fullfile(outDir, "wpatch_sensitivity_auto_rank.csv"));

ablationMethods = [ ...
    "POD"; ...
    "DI-POD sparse-recon"; ...
    "DI-POD sparse-task wPatch=0.00"; ...
    "DI-POD sparse-task wPatch=0.25"];
ablationMask = ismember(string(mainTable.method), ablationMethods);
ablationTable = mainTable(ablationMask, :);
writetable(ablationTable, fullfile(outDir, "ablation_auto_rank_comparison.csv"));

%% 6. Save MAT
save(fullfile(outDir, "cross_stiffened_plate_sparse_task_objective_results.mat"), ...
    "params", "healthy", "PhiH", ...
    "trainSet", "valSet", "testSet", ...
    "Bscaled", "evalOptions", "weights", "wSparsePatchList", ...
    "sparseTaskWeights", "weightsNoPatch", "weightsFull", ...
    "maxRank", "rankSelectionList", "rankPlotList", ...
    "sensorName", "sensorCoords", ...
    "validationNoiseLevels", "validationNoiseRepeats", ...
    "testNoiseLevels", "testNoiseRepeats", "mainNoiseLevel", ...
    "methodNames", "methodScoreWeights", "methodDesignPatch", ...
    "UPOD", "UDIPOD_sparseRecon", ...
    "UDIPOD_sparseTaskPatch", "sparseTaskInfoPatch", ...
    "UDIPOD_sparseTaskNoPatch", "UDIPOD_sparseTaskFull", ...
    "sparseTaskInfoNoPatch", "sparseTaskInfoFull", ...
    "fullTable", "sparseRawTable", "sparseSummaryTable", ...
    "validationTable", "bestRankTable", "mainTable", ...
    "patchSensitivityTable", "ablationTable");

%% 7. Figures
plotSparseComparison(sparseSummaryTable, mainNoiseLevel, ...
    fullfile(outDir, "sparse_task_s9_noise3_comparison.png"));
plotFullComparison(fullTable, ...
    fullfile(outDir, "sparse_task_full_projection_comparison.png"));
plotValidationScores(validationTable, ...
    fullfile(outDir, "validation_rank_scores.png"));
plotWPatchSensitivity(patchSensitivityTable, ...
    fullfile(outDir, "wpatch_sensitivity_auto_rank.png"));

writeNotes(outDir, mainTable, bestRankTable, sensorName, ...
    validationNoiseLevels, validationNoiseRepeats, ...
    testNoiseRepeats, mainNoiseLevel, weights, wSparsePatchList);

fprintf("\nCross-stiffened panel sparse-task objective results saved to:\n%s\n", outDir);
fprintf("Suggested outputs to inspect:\n");
fprintf("1) sparse_task_auto_rank_comparison.csv\n");
fprintf("2) wpatch_sensitivity_auto_rank.csv\n");
fprintf("3) ablation_auto_rank_comparison.csv\n");
fprintf("4) validation_best_rank_summary.csv\n");
fprintf("5) wpatch_sensitivity_auto_rank.png\n");
fprintf("6) sparse_task_s9_noise3_comparison.png\n");

function [fullTable, sparseRawTable, sparseSummaryTable] = evaluateMethodsOverRanks( ...
    methodNames, methodBases, rankList, C, sensorName, healthy, PhiH, ...
    setData, noiseLevels, noiseRepeats, evalOptions)
% 对所有方法、所有 rank 统一做 full-field 和 sparse-sensor 评估。
nDof = healthy.nDof;

fullRows = struct([]);
fullId = 0;
sparseRawRows = struct([]);
sparseRawId = 0;
sparseSummaryRows = struct([]);
sparseSummaryId = 0;

for iMethod = 1:numel(methodNames)
    U = methodBases{iMethod};
    methodName = methodNames(iMethod);

    for iRank = 1:numel(rankList)
        r = rankList(iRank);

        fullMetrics = evaluateBasisFullProjectionPlate(U, eye(nDof), r, ...
            setData, healthy, PhiH, evalOptions);

        fullId = fullId + 1;
        fullRows(fullId).method = methodName; %#ok<AGROW>
        fullRows(fullId).rank_r = r;
        fullRows(fullId).recon_err_full = fullMetrics.reconErrFull;
        fullRows(fullId).recon_err_disp = fullMetrics.reconErrDisp;
        fullRows(fullId).di_err_mean = fullMetrics.diErrMean;
        fullRows(fullId).di_err_max = fullMetrics.diErrMax;
        fullRows(fullId).patch_accuracy = fullMetrics.locAccuracy;
        fullRows(fullId).patch_penalty = 1 - fullMetrics.locAccuracy;
        fullRows(fullId).peak_location_error_mean = fullMetrics.peakLocErrorMean;
        fullRows(fullId).soft_location_error_mean = fullMetrics.softLocErrorMean;

        for iNoise = 1:numel(noiseLevels)
            noiseLevel = noiseLevels(iNoise);
            repeatCount = chooseRepeatCount(noiseLevel, noiseRepeats);
            seedBase = 20265000 + 10000 * iMethod + 1000 * iNoise + 100 * r;

            [stats, rawTable] = evaluateBasisSparseSensorsPlateRepeated( ...
                U(:, 1:r), C, setData, healthy, PhiH, noiseLevel, ...
                repeatCount, evalOptions, seedBase);

            sparseSummaryId = sparseSummaryId + 1;
            sparseSummaryRows(sparseSummaryId).method = methodName; %#ok<AGROW>
            sparseSummaryRows(sparseSummaryId).sensor_layout = sensorName;
            sparseSummaryRows(sparseSummaryId).n_sensors = size(C, 1);
            sparseSummaryRows(sparseSummaryId).noise_level = noiseLevel;
            sparseSummaryRows(sparseSummaryId).rank_r = r;
            sparseSummaryRows(sparseSummaryId).n_repeats = repeatCount;
            sparseSummaryRows(sparseSummaryId).recon_err_full_mean = stats.reconErrFullMean;
            sparseSummaryRows(sparseSummaryId).recon_err_full_std = stats.reconErrFullStd;
            sparseSummaryRows(sparseSummaryId).di_err_mean = stats.diErrMeanMean;
            sparseSummaryRows(sparseSummaryId).di_err_std = stats.diErrMeanStd;
            sparseSummaryRows(sparseSummaryId).di_err_max_mean = stats.diErrMaxMean;
            sparseSummaryRows(sparseSummaryId).di_err_max_std = stats.diErrMaxStd;
            sparseSummaryRows(sparseSummaryId).patch_accuracy_mean = stats.locAccuracyMean;
            sparseSummaryRows(sparseSummaryId).patch_accuracy_std = stats.locAccuracyStd;
            sparseSummaryRows(sparseSummaryId).patch_penalty_mean = 1 - stats.locAccuracyMean;
            sparseSummaryRows(sparseSummaryId).peak_location_error_mean = stats.peakLocErrorMeanMean;
            sparseSummaryRows(sparseSummaryId).peak_location_error_std = stats.peakLocErrorMeanStd;
            sparseSummaryRows(sparseSummaryId).soft_location_error_mean = stats.softLocErrorMeanMean;
            sparseSummaryRows(sparseSummaryId).soft_location_error_std = stats.softLocErrorMeanStd;

            rawStruct = table2struct(rawTable);
            for j = 1:numel(rawStruct)
                sparseRawId = sparseRawId + 1;
                sparseRawRows(sparseRawId).method = methodName; %#ok<AGROW>
                sparseRawRows(sparseRawId).sensor_layout = sensorName;
                sparseRawRows(sparseRawId).n_sensors = size(C, 1);
                sparseRawRows(sparseRawId).noise_level = noiseLevel;
                sparseRawRows(sparseRawId).rank_r = r;
                sparseRawRows(sparseRawId).repeat_id = rawStruct(j).repeat_id;
                sparseRawRows(sparseRawId).recon_err_full = rawStruct(j).recon_err_full;
                sparseRawRows(sparseRawId).di_err_mean = rawStruct(j).di_err_mean;
                sparseRawRows(sparseRawId).di_err_max = rawStruct(j).di_err_max;
                sparseRawRows(sparseRawId).patch_accuracy = rawStruct(j).patch_accuracy;
                sparseRawRows(sparseRawId).patch_penalty = 1 - rawStruct(j).patch_accuracy;
                sparseRawRows(sparseRawId).peak_location_error_mean = rawStruct(j).peak_location_error_mean;
                sparseRawRows(sparseRawId).soft_location_error_mean = rawStruct(j).soft_location_error_mean;
            end
        end
    end
end

fullTable = struct2table(fullRows);
sparseRawTable = struct2table(sparseRawRows);
sparseSummaryTable = struct2table(sparseSummaryRows);
end

function validationTable = evaluateValidationRanks( ...
    methodNames, methodBases, rankList, C, healthy, PhiH, valSet, ...
    noiseLevels, noiseRepeats, evalOptions, methodScoreWeights)
% 对每种方法按统一 validation sparse-task score 选择最佳 rank。
rows = struct([]);
rowId = 0;

for iMethod = 1:numel(methodNames)
    U = methodBases{iMethod};
    methodName = methodNames(iMethod);
    scoreWeights = methodScoreWeights{iMethod};

    for iRank = 1:numel(rankList)
        r = rankList(iRank);
        seedBase = 20268000 + 10000 * iMethod + 100 * r;

        fullMetrics = evaluateBasisFullProjectionPlate(U, eye(healthy.nDof), r, ...
            valSet, healthy, PhiH, evalOptions);
        [aggregateStats, perNoiseTable] = evaluateBasisSparseSensorsPlateAcrossNoise( ...
            U(:, 1:r), C, valSet, healthy, PhiH, noiseLevels, noiseRepeats, ...
            evalOptions, seedBase);

        rowId = rowId + 1;
        rows(rowId).method = methodName; %#ok<AGROW>
        rows(rowId).rank_r = r;
        rows(rowId).rank_score_wSparsePatch = scoreWeights.wSparsePatch;
        rows(rowId).validation_score = computeRankSelectionScore(aggregateStats, scoreWeights);
        rows(rowId).validation_sparse_di_mean = aggregateStats.diErrMean;
        rows(rowId).validation_sparse_soft_location_mean = aggregateStats.softLocErrorMean;
        rows(rowId).validation_sparse_patch_accuracy_mean = aggregateStats.locAccuracy;
        rows(rowId).validation_sparse_patch_penalty_mean = 1 - aggregateStats.locAccuracy;
        rows(rowId).validation_sparse_di_std = aggregateStats.diErrStdAcrossNoise;
        rows(rowId).validation_sparse_soft_location_std = aggregateStats.softLocErrorStdAcrossNoise;
        rows(rowId).validation_sparse_patch_accuracy_std = aggregateStats.locAccuracyStdAcrossNoise;
        rows(rowId).validation_full_di_err = fullMetrics.diErrMean;
        rows(rowId).validation_full_soft_location_error = fullMetrics.softLocErrorMean;
        rows(rowId).validation_full_patch_accuracy = fullMetrics.locAccuracy;
        rows(rowId).validation_noisy_rows = height(perNoiseTable);
    end
end

validationTable = struct2table(rows);
end

function bestRankTable = selectBestRanks(validationTable)
% 对每种方法选 validation score 最小的 rank。
methods = unique(string(validationTable.method), "stable");
rows = struct([]);

for i = 1:numel(methods)
    methodMask = string(validationTable.method) == methods(i);
    T = validationTable(methodMask, :);
    [bestScore, idx] = min(T.validation_score);

    rows(i).method = methods(i); %#ok<AGROW>
    rows(i).best_rank = T.rank_r(idx);
    rows(i).rank_score_wSparsePatch = T.rank_score_wSparsePatch(idx);
    rows(i).validation_score = bestScore;
    rows(i).validation_sparse_di_mean = T.validation_sparse_di_mean(idx);
    rows(i).validation_sparse_soft_location_mean = T.validation_sparse_soft_location_mean(idx);
    rows(i).validation_sparse_patch_accuracy_mean = T.validation_sparse_patch_accuracy_mean(idx);
    rows(i).validation_sparse_patch_penalty_mean = T.validation_sparse_patch_penalty_mean(idx);
    rows(i).validation_sparse_di_std = T.validation_sparse_di_std(idx);
    rows(i).validation_sparse_soft_location_std = T.validation_sparse_soft_location_std(idx);
    rows(i).validation_sparse_patch_accuracy_std = T.validation_sparse_patch_accuracy_std(idx);
end

bestRankTable = struct2table(rows);
end

function mainTable = buildAutoRankMainTable( ...
    methodNames, bestRankTable, fullTable, sparseSummaryTable, mainNoiseLevel)
% 用各自的 validation best rank 生成论文主表。
rows = struct([]);

for i = 1:numel(methodNames)
    method = methodNames(i);

    bestInfo = bestRankTable(string(bestRankTable.method) == method, :);
    if isempty(bestInfo)
        error("Missing best-rank summary for method %s.", method);
    end
    r = bestInfo.best_rank(1);

    fullInfo = fullTable(fullTable.rank_r == r & string(fullTable.method) == method, :);
    sparseInfo = sparseSummaryTable( ...
        sparseSummaryTable.rank_r == r & ...
        abs(sparseSummaryTable.noise_level - mainNoiseLevel) < 1e-12 & ...
        string(sparseSummaryTable.method) == method, :);

    rows(i).method = method; %#ok<AGROW>
    rows(i).best_rank_validation = r;
    rows(i).rank_score_wSparsePatch = bestInfo.rank_score_wSparsePatch(1);
    rows(i).validation_score = bestInfo.validation_score(1);
    rows(i).validation_sparse_di_mean = bestInfo.validation_sparse_di_mean(1);
    rows(i).validation_sparse_soft_location_mean = bestInfo.validation_sparse_soft_location_mean(1);
    rows(i).validation_sparse_patch_accuracy_mean = bestInfo.validation_sparse_patch_accuracy_mean(1);
    rows(i).full_di_err = fullInfo.di_err_mean(1);
    rows(i).full_soft_location_error = fullInfo.soft_location_error_mean(1);
    rows(i).full_patch_accuracy = fullInfo.patch_accuracy(1);
    rows(i).full_recon_err = fullInfo.recon_err_full(1);
    rows(i).sparse_noise_di_err_mean = sparseInfo.di_err_mean(1);
    rows(i).sparse_noise_di_err_std = sparseInfo.di_err_std(1);
    rows(i).sparse_noise_soft_location_error_mean = sparseInfo.soft_location_error_mean(1);
    rows(i).sparse_noise_soft_location_error_std = sparseInfo.soft_location_error_std(1);
    rows(i).sparse_noise_patch_accuracy_mean = sparseInfo.patch_accuracy_mean(1);
    rows(i).sparse_noise_patch_accuracy_std = sparseInfo.patch_accuracy_std(1);
    rows(i).sparse_noise_recon_err_mean = sparseInfo.recon_err_full_mean(1);
    rows(i).sparse_noise_recon_err_std = sparseInfo.recon_err_full_std(1);
end

mainTable = struct2table(rows);
end

function [Uobj, info] = computeObjectiveDIPODPlateSparseTask( ...
    trainSet, valSet, healthy, PhiH, Bscaled, maxRank, candidateLambdaList, ...
    weights, Ctask, validationNoiseLevels, validationNoiseRepeats, evalOptions)
% 稀疏任务驱动的 DI-POD 选基。
nDof = size(trainSet.Xfull, 1);
I = eye(nDof);

Uresp = computeWeightedPOD(trainSet.Xfull, I, maxRank);
candidateMatrix = Uresp;

for i = 1:numel(candidateLambdaList)
    lambda = candidateLambdaList(i);
    W = I + lambda * (Bscaled' * Bscaled);
    Uweighted = computeWeightedPOD(trainSet.Xfull, W, maxRank);
    candidateMatrix = [candidateMatrix, Uweighted]; %#ok<AGROW>
end

Xdelta = buildDamageDeltaMatrix(trainSet, PhiH);
targetNorm = mean(vecnorm(trainSet.Xfull, 2, 1));
Xdelta = normalizeSnapshotColumns(Xdelta, targetNorm);
Rdelta = Xdelta - Uresp * (Uresp' * Xdelta);
if norm(Rdelta, "fro") > 1e-12
    [Udelta, ~, ~] = svd(Rdelta, "econ");
    candidateMatrix = [candidateMatrix, Udelta(:, 1:min(maxRank, size(Udelta, 2)))]; %#ok<AGROW>
end

candidateBasis = orthonormalizeColumns(candidateMatrix, 1e-10);
remaining = 1:size(candidateBasis, 2);
fprintf("Sparse-task DI-POD candidate basis size: %d\n", numel(remaining));

Uobj = zeros(nDof, 0);

info.selectedCandidate = zeros(maxRank, 1);
info.bestScore = zeros(maxRank, 1);
info.validationDIErr = zeros(maxRank, 1);
info.validationSoftLocErrorMean = zeros(maxRank, 1);
info.validationReconErr = zeros(maxRank, 1);
info.validationCurvErr = zeros(maxRank, 1);
info.validationSparseDIErr = zeros(maxRank, 1);
info.validationSparseSoftLocError = zeros(maxRank, 1);
info.validationSparsePatchAccuracy = zeros(maxRank, 1);

for k = 1:maxRank
    baseResponseModes = min(trainSet.nModes, maxRank);

    podRefMetrics = evaluateBasisFullProjectionPlate(Uresp, I, k, valSet, healthy, PhiH, evalOptions);
    podRefCurvErr = evaluateFeatureReconstructionError(Uresp(:, 1:k), valSet.Xfull, Bscaled);
    sparseSeedBase = 20270000 + 100 * k;
    [podRefSparseMetrics, ~] = evaluateBasisSparseSensorsPlateAcrossNoise( ...
        Uresp(:, 1:k), Ctask, valSet, healthy, PhiH, ...
        validationNoiseLevels, validationNoiseRepeats, evalOptions, sparseSeedBase);
    normRefs = makeObjectiveNormRefs(podRefMetrics, podRefCurvErr, podRefSparseMetrics);

    if k <= baseResponseModes
        Uobj = Uresp(:, 1:k);
        metrics = evaluateBasisFullProjectionPlate(Uobj, I, k, valSet, healthy, PhiH, evalOptions);
        curvErr = evaluateFeatureReconstructionError(Uobj, valSet.Xfull, Bscaled);
        [sparseTaskMetrics, ~] = evaluateBasisSparseSensorsPlateAcrossNoise( ...
            Uobj, Ctask, valSet, healthy, PhiH, ...
            validationNoiseLevels, validationNoiseRepeats, evalOptions, sparseSeedBase);

        score = computeObjectiveScorePlateSparseTask(metrics, curvErr, ...
            sparseTaskMetrics, weights, normRefs);

        info.selectedCandidate(k) = k;
        info.bestScore(k) = score;
        info.validationDIErr(k) = metrics.diErrMean;
        info.validationSoftLocErrorMean(k) = metrics.softLocErrorMean;
        info.validationReconErr(k) = metrics.reconErrFull;
        info.validationCurvErr(k) = curvErr;
        info.validationSparseDIErr(k) = sparseTaskMetrics.diErrMean;
        info.validationSparseSoftLocError(k) = sparseTaskMetrics.softLocErrorMean;
        info.validationSparsePatchAccuracy(k) = sparseTaskMetrics.locAccuracy;
        continue;
    end

    reconLimit = max(1.5 * podRefMetrics.reconErrFull, podRefMetrics.reconErrFull + 1e-3);

    bestScore = inf;
    bestCandidate = NaN;
    bestBasis = [];
    bestMetrics = [];
    bestCurvErr = NaN;
    bestSparseTaskMetrics = [];

    for ii = 1:numel(remaining)
        idx = remaining(ii);
        Utry = orthonormalizeColumns([Uobj, candidateBasis(:, idx)], 1e-12);
        if size(Utry, 2) < k
            continue;
        end

        metrics = evaluateBasisFullProjectionPlate(Utry, I, k, valSet, healthy, PhiH, evalOptions);
        curvErr = evaluateFeatureReconstructionError(Utry, valSet.Xfull, Bscaled);
        [sparseTaskMetrics, ~] = evaluateBasisSparseSensorsPlateAcrossNoise( ...
            Utry, Ctask, valSet, healthy, PhiH, ...
            validationNoiseLevels, validationNoiseRepeats, evalOptions, sparseSeedBase);

        score = computeObjectiveScorePlateSparseTask(metrics, curvErr, ...
            sparseTaskMetrics, weights, normRefs);

        if metrics.reconErrFull > reconLimit
            excess = (metrics.reconErrFull - reconLimit) / (reconLimit + eps);
            score = score + 100 * excess^2;
        end

        if score < bestScore
            bestScore = score;
            bestCandidate = idx;
            bestBasis = Utry;
            bestMetrics = metrics;
            bestCurvErr = curvErr;
            bestSparseTaskMetrics = sparseTaskMetrics;
        end
    end

    if isempty(bestBasis)
        error("Sparse-task DI-POD failed at rank %d.", k);
    end

    Uobj = bestBasis;
    remaining(remaining == bestCandidate) = [];

    info.selectedCandidate(k) = bestCandidate;
    info.bestScore(k) = bestScore;
    info.validationDIErr(k) = bestMetrics.diErrMean;
    info.validationSoftLocErrorMean(k) = bestMetrics.softLocErrorMean;
    info.validationReconErr(k) = bestMetrics.reconErrFull;
    info.validationCurvErr(k) = bestCurvErr;
    info.validationSparseDIErr(k) = bestSparseTaskMetrics.diErrMean;
    info.validationSparseSoftLocError(k) = bestSparseTaskMetrics.softLocErrorMean;
    info.validationSparsePatchAccuracy(k) = bestSparseTaskMetrics.locAccuracy;

    fprintf("Rank %2d/%2d: score = %.4f, val DI = %.4f, sparse DI = %.4f, sparse soft = %.4f, sparse patch = %.4f\n", ...
        k, maxRank, bestScore, bestMetrics.diErrMean, ...
        bestSparseTaskMetrics.diErrMean, bestSparseTaskMetrics.softLocErrorMean, ...
        bestSparseTaskMetrics.locAccuracy);
end
end

function score = computeRankSelectionScore(sparseMetrics, weights)
% validation 自动选 rank 的统一评分。
patchPenalty = 1 - sparseMetrics.locAccuracy;
score = weights.wSparseDI * sparseMetrics.diErrMean ...
    + weights.wSparseSoft * sparseMetrics.softLocErrorMean ...
    + weights.wSparsePatch * patchPenalty;
end

function [aggregateStats, perNoiseTable] = evaluateBasisSparseSensorsPlateAcrossNoise( ...
    Ur, C, setData, healthy, PhiH, noiseLevels, noiseRepeats, evalOptions, seedBase)
% 先对每个噪声水平做重复实验，再对噪声水平求平均。
rows = struct([]);
rowId = 0;

for iNoise = 1:numel(noiseLevels)
    noiseLevel = noiseLevels(iNoise);
    repeatCount = chooseRepeatCount(noiseLevel, noiseRepeats);
    [stats, ~] = evaluateBasisSparseSensorsPlateRepeated( ...
        Ur, C, setData, healthy, PhiH, noiseLevel, ...
        repeatCount, evalOptions, seedBase + 1000 * iNoise);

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

function [stats, rawTable] = evaluateBasisSparseSensorsPlateRepeated( ...
    Ur, C, setData, healthy, PhiH, noiseLevel, nRepeats, evalOptions, seedBase)
% 对同一噪声水平重复评估，输出 mean ± std 和原始重复结果。
rawRows = struct([]);

for iRep = 1:nRepeats
    rng(seedBase + iRep);
    metrics = evaluateBasisSparseSensorsPlate(Ur, C, setData, healthy, PhiH, noiseLevel, evalOptions);

    rawRows(iRep).repeat_id = iRep; %#ok<AGROW>
    rawRows(iRep).recon_err_full = metrics.reconErrFull;
    rawRows(iRep).di_err_mean = metrics.diErrMean;
    rawRows(iRep).di_err_max = metrics.diErrMax;
    rawRows(iRep).patch_accuracy = metrics.locAccuracy;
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
stats.peakLocErrorMeanMean = mean(rawTable.peak_location_error_mean);
stats.peakLocErrorMeanStd = std(rawTable.peak_location_error_mean, 0);
stats.softLocErrorMeanMean = mean(rawTable.soft_location_error_mean);
stats.softLocErrorMeanStd = std(rawTable.soft_location_error_mean, 0);
end

function repeatCount = chooseRepeatCount(noiseLevel, noiseRepeats)
% 无噪声只需要 1 次；有噪声才做多次重复。
if abs(noiseLevel) < 1e-15
    repeatCount = 1;
else
    repeatCount = noiseRepeats;
end
end

function refs = makeObjectiveNormRefs(podMetrics, podCurvErr, podSparseMetrics)
% 归一化基准使用同 rank 的 POD validation 结果。
refs.diErrMean = podMetrics.diErrMean;
refs.locPenalty = 1 - podMetrics.locAccuracy + podMetrics.peakLocErrorMean;
refs.softLocErrorMean = podMetrics.softLocErrorMean;
refs.reconErrFull = podMetrics.reconErrFull;
refs.curvErr = podCurvErr;
refs.sparseDIErrMean = podSparseMetrics.diErrMean;
refs.sparseSoftLocErrorMean = podSparseMetrics.softLocErrorMean;
refs.sparsePatchPenalty = 1 - podSparseMetrics.locAccuracy;
end

function score = computeObjectiveScorePlateSparseTask(metrics, curvErr, sparseMetrics, weights, refs)
% 目标函数：full-field + sparse-task，多项分开加权。
locPenalty = 1 - metrics.locAccuracy + metrics.peakLocErrorMean;
sparsePatchPenalty = 1 - sparseMetrics.locAccuracy;

score = weights.wDI * normalizeByReference(metrics.diErrMean, refs.diErrMean) ...
    + weights.wLoc * normalizeByReference(locPenalty, refs.locPenalty) ...
    + weights.wSoftLoc * normalizeByReference(metrics.softLocErrorMean, refs.softLocErrorMean) ...
    + weights.wRecon * normalizeByReference(metrics.reconErrFull, refs.reconErrFull) ...
    + weights.wCurv * normalizeByReference(curvErr, refs.curvErr) ...
    + weights.wSparseDI * normalizeByReference(sparseMetrics.diErrMean, refs.sparseDIErrMean) ...
    + weights.wSparseSoft * normalizeByReference(sparseMetrics.softLocErrorMean, refs.sparseSoftLocErrorMean) ...
    + weights.wSparsePatch * normalizeByReference(sparsePatchPenalty, refs.sparsePatchPenalty);
end

function value = normalizeByReference(metricValue, referenceValue)
value = metricValue / max(abs(referenceValue), 1e-12);
end

function U = computeWeightedPOD(X, W, maxRank)
R = chol(W);
Z = R * X;
[Uz, ~, ~] = svd(Z, "econ");
maxRank = min(maxRank, size(Uz, 2));
U = R \ Uz(:, 1:maxRank);
end

function Xdelta = buildDamageDeltaMatrix(setData, PhiH)
nModes = setData.nModes;
Xdelta = zeros(size(setData.Xfull));

for caseId = 1:setData.nCases
    cols = (caseId - 1) * nModes + (1:nModes);
    Xdelta(:, cols) = setData.PhiCaseTrue{caseId} - PhiH(:, 1:nModes);
end
end

function Xnorm = normalizeSnapshotColumns(X, targetNorm)
Xnorm = zeros(size(X));
colNorms = vecnorm(X, 2, 1);

for j = 1:size(X, 2)
    if colNorms(j) > 1e-14
        Xnorm(:, j) = X(:, j) / colNorms(j) * targetNorm;
    end
end
end

function Q = orthonormalizeColumns(A, tol)
Q = zeros(size(A, 1), 0);

for j = 1:size(A, 2)
    v = A(:, j);
    if ~isempty(Q)
        v = v - Q * (Q' * v);
    end
    nv = norm(v);
    if nv > tol
        Q(:, end + 1) = v / nv; %#ok<AGROW>
    end
end
end

function curvErr = evaluateFeatureReconstructionError(Ur, X, Bscaled)
Xhat = Ur * (Ur' * X);
curvErr = norm(Bscaled * (X - Xhat), "fro") / (norm(Bscaled * X, "fro") + eps);
end

function metrics = evaluateBasisFullProjectionPlate(U, W, r, setData, healthy, PhiH, evalOptions)
Ur = U(:, 1:r);
Xhat = Ur * (Ur' * W * setData.Xfull);

metrics.reconErrFull = norm(setData.Xfull - Xhat, "fro") / (norm(setData.Xfull, "fro") + eps);
metrics.reconErrDisp = norm(setData.Xdisp - Xhat(setData.wDofs, :), "fro") / ...
    (norm(setData.Xdisp, "fro") + eps);

[metrics.diErrMean, metrics.diErrMax, metrics.locAccuracy, ...
    metrics.peakLocErrorMean, metrics.softLocErrorMean] = ...
    evaluatePlateDamageIndicatorFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions);
end

function metrics = evaluateBasisSparseSensorsPlate(Ur, C, setData, healthy, PhiH, noiseLevel, evalOptions)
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
[metrics.diErrMean, metrics.diErrMax, metrics.locAccuracy, ...
    metrics.peakLocErrorMean, metrics.softLocErrorMean] = ...
    evaluatePlateDamageIndicatorFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions);
end

function [diErrMean, diErrMax, locAccuracy, peakLocErrorMean, softLocErrorMean] = ...
    evaluatePlateDamageIndicatorFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions)
nCases = setData.nCases;
nModes = setData.nModes;

diErrCase = zeros(nCases, 1);
locHit = zeros(nCases, 1);
peakLocError = zeros(nCases, 1);
softLocError = zeros(nCases, 1);

for caseId = 1:nCases
    cols = (caseId - 1) * nModes + (1:nModes);
    PhiTrue = setData.PhiCaseTrue{caseId};
    PhiHat = Xhat(:, cols);
    PhiHat = alignModeSigns(PhiTrue, PhiHat);

    [~, ~, diHat] = modalStrainEnergyIndex(healthy, PhiH, PhiHat, nModes);
    diTrue = setData.damageIndicators(:, caseId);
    trueMask = setData.damageMasks(:, caseId) > 0.5;
    trueCenter = setData.trueCenters(caseId, :);

    diErrCase(caseId) = norm(diTrue - diHat) / (norm(diTrue) + eps);

    [~, predElem] = max(diHat);
    locHit(caseId) = double(trueMask(predElem));

    predCenter = healthy.elemCenters(predElem, :) ./ [healthy.Lx, healthy.Ly];
    peakLocError(caseId) = norm(predCenter - trueCenter);

    softCenter = softDamageLocation2D(diHat, healthy, evalOptions.softLocPower);
    softLocError(caseId) = norm(softCenter - trueCenter);
end

diErrMean = mean(diErrCase);
diErrMax = max(diErrCase);
locAccuracy = mean(locHit);
peakLocErrorMean = mean(peakLocError);
softLocErrorMean = mean(softLocError);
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

function plotSparseComparison(T, noiseLevel, filePath)
maskNoise = abs(T.noise_level - noiseLevel) < 1e-12;
methods = unique(string(T.method), "stable");
colors = lines(numel(methods));

fig = figure("Color", "w", "Name", "Sparse-task sparse comparison", ...
    "Position", [120, 120, 1000, 760]);

subplot(2, 1, 1);
hold on;
for i = 1:numel(methods)
    mask = maskNoise & string(T.method) == methods(i);
    errorbar(T.rank_r(mask), T.di_err_mean(mask), T.di_err_std(mask), "-o", ...
        "Color", colors(i, :), "LineWidth", 1.2);
end
grid on;
xlabel("Retained rank r");
ylabel("Mean DI error");
title(sprintf("S9 sparse sensors, noise = %.0f%% (mean \\pm std)", 100 * noiseLevel));
legend(methods, "Location", "northeast");

subplot(2, 1, 2);
hold on;
for i = 1:numel(methods)
    mask = maskNoise & string(T.method) == methods(i);
    errorbar(T.rank_r(mask), T.soft_location_error_mean(mask), ...
        T.soft_location_error_std(mask), "-o", ...
        "Color", colors(i, :), "LineWidth", 1.2);
end
grid on;
xlabel("Retained rank r");
ylabel("Mean soft location error");
title("Sparse-task soft/centroid localization (mean \pm std)");
legend(methods, "Location", "northeast");

saveas(fig, filePath);
end

function plotFullComparison(T, filePath)
methods = unique(string(T.method), "stable");
colors = lines(numel(methods));

fig = figure("Color", "w", "Name", "Sparse-task full comparison", ...
    "Position", [120, 120, 1000, 760]);

subplot(2, 1, 1);
hold on;
for i = 1:numel(methods)
    mask = string(T.method) == methods(i);
    plot(T.rank_r(mask), T.di_err_mean(mask), "-o", ...
        "Color", colors(i, :), "LineWidth", 1.2);
end
grid on;
xlabel("Retained rank r");
ylabel("Mean DI error");
title("Full-field projection DI error");
legend(methods, "Location", "northeast");

subplot(2, 1, 2);
hold on;
for i = 1:numel(methods)
    mask = string(T.method) == methods(i);
    plot(T.rank_r(mask), T.soft_location_error_mean(mask), "-o", ...
        "Color", colors(i, :), "LineWidth", 1.2);
end
grid on;
xlabel("Retained rank r");
ylabel("Mean soft location error");
title("Full-field soft/centroid localization");
legend(methods, "Location", "northeast");

saveas(fig, filePath);
end

function plotValidationScores(T, filePath)
methods = unique(string(T.method), "stable");
colors = lines(numel(methods));

fig = figure("Color", "w", "Name", "Validation rank scores", ...
    "Position", [120, 120, 1000, 460]);
hold on;

for i = 1:numel(methods)
    mask = string(T.method) == methods(i);
    plot(T.rank_r(mask), T.validation_score(mask), "-o", ...
        "Color", colors(i, :), "LineWidth", 1.2);
end

grid on;
xlabel("Retained rank r");
ylabel("Validation sparse-task score");
title("Automatic best-rank selection on validation set");
legend(methods, "Location", "best");

saveas(fig, filePath);
end

function plotWPatchSensitivity(T, filePath)
wPatch = T.design_wSparsePatch;

fig = figure("Color", "w", "Name", "wSparsePatch sensitivity", ...
    "Position", [120, 120, 1050, 760]);

subplot(2, 2, 1);
errorbar(wPatch, T.sparse_noise_di_err_mean, T.sparse_noise_di_err_std, "-o", ...
    "LineWidth", 1.4, "MarkerSize", 6);
grid on;
xlabel("wSparsePatch");
ylabel("Sparse DI error");
title("3% noise sparse DI error");

subplot(2, 2, 2);
errorbar(wPatch, T.sparse_noise_soft_location_error_mean, ...
    T.sparse_noise_soft_location_error_std, "-o", ...
    "LineWidth", 1.4, "MarkerSize", 6);
grid on;
xlabel("wSparsePatch");
ylabel("Soft location error");
title("3% noise soft/centroid localization");

subplot(2, 2, 3);
errorbar(wPatch, T.sparse_noise_patch_accuracy_mean, ...
    T.sparse_noise_patch_accuracy_std, "-o", ...
    "LineWidth", 1.4, "MarkerSize", 6);
grid on;
xlabel("wSparsePatch");
ylabel("Patch accuracy");
title("3% noise patch hit accuracy");

subplot(2, 2, 4);
plot(wPatch, T.full_di_err, "-o", "LineWidth", 1.4, "MarkerSize", 6);
hold on;
plot(wPatch, T.full_patch_accuracy, "-s", "LineWidth", 1.4, "MarkerSize", 6);
grid on;
xlabel("wSparsePatch");
ylabel("Full-field metric");
title("Full-field validation of selected bases");
legend(["DI error", "Patch accuracy"], "Location", "best");

saveas(fig, filePath);
end

function writeNotes(outDir, mainTable, bestRankTable, sensorName, ...
    validationNoiseLevels, validationNoiseRepeats, testNoiseRepeats, ...
    mainNoiseLevel, weights, wSparsePatchList)
notesFile = fullfile(outDir, "sparse_task_notes.txt");
fid = fopen(notesFile, "w");

fprintf(fid, "Plate sparse-task objective comparison\n");
fprintf(fid, "======================================\n\n");
fprintf(fid, "Sparse sensor layout: %s\n", sensorName);
fprintf(fid, "Validation sparse noise levels: %s\n", mat2str(validationNoiseLevels, 3));
fprintf(fid, "Validation sparse repeats (for noisy cases): %d\n", validationNoiseRepeats);
fprintf(fid, "Test noisy repeat count: %d\n", testNoiseRepeats);
fprintf(fid, "Main reported noisy case: %.1f%%\n\n", 100 * mainNoiseLevel);

fprintf(fid, "Sparse objective weights\n");
fprintf(fid, "  wSparseDI    = %.3f\n", weights.wSparseDI);
fprintf(fid, "  wSparseSoft  = %.3f\n", weights.wSparseSoft);
fprintf(fid, "  wSparsePatch = %.3f\n\n", weights.wSparsePatch);
fprintf(fid, "Scanned sparse-task wPatch values: %s\n\n", mat2str(wSparsePatchList, 3));

fprintf(fid, "Validation best rank summary\n");
fprintf(fid, "----------------------------\n");
for i = 1:height(bestRankTable)
    fprintf(fid, "%s\n", string(bestRankTable.method(i)));
    fprintf(fid, "  best rank                 = %d\n", bestRankTable.best_rank(i));
    fprintf(fid, "  validation score          = %.6f\n", bestRankTable.validation_score(i));
    fprintf(fid, "  validation sparse DI      = %.6f\n", bestRankTable.validation_sparse_di_mean(i));
    fprintf(fid, "  validation sparse soft    = %.6f\n", bestRankTable.validation_sparse_soft_location_mean(i));
    fprintf(fid, "  validation sparse patch   = %.6f\n\n", bestRankTable.validation_sparse_patch_accuracy_mean(i));
end

fprintf(fid, "Main comparison at automatic best rank\n");
fprintf(fid, "--------------------------------------\n");
for i = 1:height(mainTable)
    fprintf(fid, "%s\n", string(mainTable.method(i)));
    fprintf(fid, "  best rank                 = %d\n", mainTable.best_rank_validation(i));
    fprintf(fid, "  full DI error             = %.6f\n", mainTable.full_di_err(i));
    fprintf(fid, "  full soft location error  = %.6f\n", mainTable.full_soft_location_error(i));
    fprintf(fid, "  full patch accuracy       = %.6f\n", mainTable.full_patch_accuracy(i));
    fprintf(fid, "  sparse DI error           = %.6f +/- %.6f\n", ...
        mainTable.sparse_noise_di_err_mean(i), mainTable.sparse_noise_di_err_std(i));
    fprintf(fid, "  sparse soft location      = %.6f +/- %.6f\n", ...
        mainTable.sparse_noise_soft_location_error_mean(i), ...
        mainTable.sparse_noise_soft_location_error_std(i));
    fprintf(fid, "  sparse patch accuracy     = %.6f +/- %.6f\n\n", ...
        mainTable.sparse_noise_patch_accuracy_mean(i), ...
        mainTable.sparse_noise_patch_accuracy_std(i));
end

fclose(fid);
end
