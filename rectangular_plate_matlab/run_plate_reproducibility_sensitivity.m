%RUN_PLATE_REPRODUCIBILITY_SENSITIVITY
% -------------------------------------------------------------------------
% 附录敏感性分析：专门补“方法可复现性”需要的三组超参数实验
%   1) q = soft/centroid localization power
%   2) beta = sparse reconstruction Tikhonov regularization coefficient
%   3) 候选字典规模 = 保留多少个 curvature-weighted POD 块
%
% 设计原则：
%   - 围绕当前论文主方法：plate task-oriented DI-POD (wSparsePatch = 0)
%   - 使用同一套 train / val / test 划分
%   - 使用主场景 S9, 3% sparse-sensor noise
%   - 每个配置都重新训练 basis、重新 auto-rank，再做 test
%   - 输出 CSV / 图 / Markdown，方便直接写入附录
% -------------------------------------------------------------------------

clear; clc; close all;
rng(151);

%% 0. Paths and source data
rootDir = fileparts(mfilename("fullpath"));
sourceFile = fullfile(rootDir, "results", "plate_sparse_task_objective", ...
    "plate_sparse_task_objective_results.mat");
outDir = fullfile(rootDir, "results", "plate_reproducibility_sensitivity");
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
    "weights", "weightsNoPatch", ...
    "maxRank", "rankSelectionList", ...
    "UDIPOD_sparseTaskNoPatch");

params = data.params;
healthy = data.healthy;
PhiH = data.PhiH;
trainSet = data.trainSet;
valSet = data.valSet;
testSet = data.testSet;
Bscaled = data.Bscaled;
evalOptionsBase = data.evalOptions;
weights = data.weights;
weightsNoPatch = data.weightsNoPatch;
maxRank = data.maxRank;
rankSelectionList = data.rankSelectionList;
UDIPOD_sparseTaskNoPatch = data.UDIPOD_sparseTaskNoPatch;

% 主方法对应的基础设置。
weightsMain = weightsNoPatch;
weightsMain.wSparsePatch = 0.0;

if ~isfield(evalOptionsBase, "softLocPower") || isempty(evalOptionsBase.softLocPower)
    evalOptionsBase.softLocPower = 4;
end
evalOptionsBase.tikhonovAlpha = 1e-8;
evalOptionsBase.tikhonovFloor = 1e-10;

candidateLambdaListBase = [0.03, 0.10, 0.30, 1.0, 3.0];
sensorName = "S9";
sensorCoords = [ ...
    0.20, 0.20; 0.50, 0.20; 0.80, 0.20; ...
    0.20, 0.50; 0.50, 0.50; 0.80, 0.50; ...
    0.20, 0.80; 0.50, 0.80; 0.80, 0.80];
Cfocus = buildPlateDisplacementSensorMatrix(healthy, sensorCoords);

validationNoiseLevels = [0, 0.03];
validationNoiseRepeats = 10;
mainNoiseLevel = 0.03;
mainNoiseRepeats = 10;

fprintf("\nPlate reproducibility sensitivity analysis\n");
fprintf("Source file: %s\n", sourceFile);
fprintf("Primary method: task-oriented DI-POD (wSparsePatch = 0)\n");
fprintf("Rank candidates: %s\n", mat2str(rankSelectionList));
fprintf("Base q = %.2f\n", evalOptionsBase.softLocPower);
fprintf("Base beta alpha = %.2e\n", evalOptionsBase.tikhonovAlpha);
fprintf("Base lambda list = %s\n", mat2str(candidateLambdaListBase, 3));

%% 1. Sensitivity grids
qList = [2, 4, 6, 8];
betaAlphaList = 1e-8 * [1e-1, 1, 10];

dictConfigs = struct([]);
dictConfigs(1).label = "Resp+Residual";
dictConfigs(1).nLambdaKeep = 0;
dictConfigs(1).includeResidual = true;
dictConfigs(2).label = "Resp+1Lambda+Residual";
dictConfigs(2).nLambdaKeep = 1;
dictConfigs(2).includeResidual = true;
dictConfigs(3).label = "Resp+3Lambda+Residual";
dictConfigs(3).nLambdaKeep = 3;
dictConfigs(3).includeResidual = true;
dictConfigs(4).label = "Resp+5Lambda+Residual";
dictConfigs(4).nLambdaKeep = 5;
dictConfigs(4).includeResidual = true;

%% 2. Run q sensitivity
fprintf("\n[1/3] q sensitivity\n");
qRows = struct([]);
for i = 1:numel(qList)
    cfgEval = evalOptionsBase;
    cfgEval.softLocPower = qList(i);
    label = sprintf("q=%.0f", qList(i));
    result = runOneFixedBasisSensitivityConfig( ...
        label, "q", qList(i), cfgEval, UDIPOD_sparseTaskNoPatch, ...
        rankSelectionList, weightsMain, Cfocus, valSet, testSet, healthy, PhiH, ...
        validationNoiseLevels, validationNoiseRepeats, mainNoiseLevel, ...
        mainNoiseRepeats, 510000 + 1000 * i);
    if i == 1
        qRows = result;
    else
        qRows(i) = result; %#ok<SAGROW>
    end
end
qTable = struct2table(qRows);
writetable(qTable, fullfile(outDir, "q_sensitivity.csv"));

%% 3. Run beta sensitivity
fprintf("\n[2/3] beta sensitivity\n");
betaRows = struct([]);
for i = 1:numel(betaAlphaList)
    cfgEval = evalOptionsBase;
    cfgEval.tikhonovAlpha = betaAlphaList(i);
    label = sprintf("betaAlpha=%.2e", betaAlphaList(i));
    result = runOneFixedBasisSensitivityConfig( ...
        label, "beta_alpha", betaAlphaList(i), cfgEval, UDIPOD_sparseTaskNoPatch, ...
        rankSelectionList, weightsMain, Cfocus, valSet, testSet, healthy, PhiH, ...
        validationNoiseLevels, validationNoiseRepeats, mainNoiseLevel, ...
        mainNoiseRepeats, 520000 + 1000 * i);
    if i == 1
        betaRows = result;
    else
        betaRows(i) = result; %#ok<SAGROW>
    end
end
betaTable = struct2table(betaRows);
writetable(betaTable, fullfile(outDir, "beta_sensitivity.csv"));

%% 4. Run dictionary-size sensitivity
fprintf("\n[3/3] candidate dictionary size sensitivity\n");
dictRows = struct([]);
for i = 1:numel(dictConfigs)
    nKeep = dictConfigs(i).nLambdaKeep;
    lambdaSubList = candidateLambdaListBase(1:nKeep);
    label = string(dictConfigs(i).label);
    result = runOneSensitivityConfig( ...
        label, "candidate_dictionary", nKeep, evalOptionsBase, lambdaSubList, ...
        dictConfigs(i).includeResidual, trainSet, valSet, testSet, healthy, PhiH, ...
        Bscaled, maxRank, rankSelectionList, weightsMain, Cfocus, ...
        validationNoiseLevels, validationNoiseRepeats, mainNoiseLevel, ...
        mainNoiseRepeats, 530000 + 1000 * i);
    if i == 1
        dictRows = result;
    else
        dictRows(i) = result; %#ok<SAGROW>
    end
end
dictTable = struct2table(dictRows);
writetable(dictTable, fullfile(outDir, "dictionary_sensitivity.csv"));

%% 5. Figures
plotSensitivity(qTable, "study_value_numeric", "best_rank_validation", ...
    "best rank", "q sensitivity", fullfile(outDir, "q_sensitivity_rank.png"), false, "q");
plotSensitivity(qTable, "study_value_numeric", "patch_accuracy_mean", ...
    "patch accuracy", "q sensitivity", fullfile(outDir, "q_sensitivity_patch_accuracy.png"), false, "q");
plotSensitivity(betaTable, "study_value_numeric", "patch_accuracy_mean", ...
    "patch accuracy", "Tikhonov alpha sensitivity", fullfile(outDir, "beta_sensitivity_patch_accuracy.png"), true, "Tikhonov alpha");
plotSensitivity(betaTable, "study_value_numeric", "soft_location_error_mean", ...
    "soft location error", "Tikhonov alpha sensitivity", fullfile(outDir, "beta_sensitivity_softloc.png"), true, "Tikhonov alpha");
plotDictionarySensitivity(dictTable, fullfile(outDir, "dictionary_sensitivity_summary.png"));

%% 6. Save MAT and Markdown summary
save(fullfile(outDir, "plate_reproducibility_sensitivity_results.mat"), ...
    "params", "healthy", "PhiH", ...
    "trainSet", "valSet", "testSet", ...
    "Bscaled", "weightsMain", "evalOptionsBase", ...
    "candidateLambdaListBase", "sensorName", "sensorCoords", ...
    "validationNoiseLevels", "validationNoiseRepeats", ...
    "mainNoiseLevel", "mainNoiseRepeats", ...
    "qList", "betaAlphaList", "dictConfigs", ...
    "qTable", "betaTable", "dictTable");

writeSummaryMarkdown(outDir, qTable, betaTable, dictTable, evalOptionsBase, candidateLambdaListBase);

fprintf("\nReproducibility sensitivity outputs saved to:\n%s\n", outDir);
fprintf("Suggested files:\n");
fprintf("1) q_sensitivity.csv\n");
fprintf("2) beta_sensitivity.csv\n");
fprintf("3) dictionary_sensitivity.csv\n");
fprintf("4) appendix_reproducibility_sensitivity.md\n");

function row = runOneFixedBasisSensitivityConfig( ...
    label, studyName, studyValue, evalOptions, Ubase, rankSelectionList, ...
    weightsMain, Cfocus, valSet, testSet, healthy, PhiH, validationNoiseLevels, ...
    validationNoiseRepeats, mainNoiseLevel, mainNoiseRepeats, seedOffset)
fprintf("  Config: %s\n", label);

validationTable = evaluateValidationRanksCustom( ...
    Ubase, rankSelectionList, Cfocus, healthy, PhiH, valSet, ...
    validationNoiseLevels, validationNoiseRepeats, evalOptions, weightsMain, seedOffset + 20000);
bestRankInfo = selectBestRank(validationTable);
bestRank = bestRankInfo.best_rank;

[stats, ~] = evaluateBasisSparseSensorsPlateRepeatedCustom( ...
    Ubase(:, 1:bestRank), Cfocus, testSet, healthy, PhiH, mainNoiseLevel, ...
    mainNoiseRepeats, evalOptions, seedOffset + 50000);

row.config_label = string(label);
row.study_name = string(studyName);
row.study_value_numeric = double(studyValue);
row.softloc_power_q = evalOptions.softLocPower;
row.tikhonov_alpha = evalOptions.tikhonovAlpha;
row.tikhonov_floor = evalOptions.tikhonovFloor;
row.n_lambda_blocks = NaN;
row.include_residual_block = NaN;
row.raw_dictionary_size = NaN;
row.orth_dictionary_size = size(Ubase, 2);
row.best_rank_validation = bestRank;
row.validation_score = bestRankInfo.validation_score;
row.validation_sparse_di_mean = bestRankInfo.validation_sparse_di_mean;
row.validation_sparse_soft_location_mean = bestRankInfo.validation_sparse_soft_location_mean;
row.validation_sparse_patch_accuracy_mean = bestRankInfo.validation_sparse_patch_accuracy_mean;
row.recon_err_mean = stats.reconErrFullMean;
row.recon_err_std = stats.reconErrFullStd;
row.di_err_mean = stats.diErrMeanMean;
row.di_err_std = stats.diErrMeanStd;
row.soft_location_error_mean = stats.softLocErrorMeanMean;
row.soft_location_error_std = stats.softLocErrorMeanStd;
row.patch_accuracy_mean = stats.locAccuracyMean;
row.patch_accuracy_std = stats.locAccuracyStd;
row.peak_location_error_mean = stats.peakLocErrorMeanMean;
row.peak_location_error_std = stats.peakLocErrorMeanStd;
end

function row = runOneSensitivityConfig( ...
    label, studyName, studyValue, evalOptions, candidateLambdaList, includeResidual, ...
    trainSet, valSet, testSet, healthy, PhiH, Bscaled, maxRank, rankSelectionList, ...
    weightsMain, Cfocus, validationNoiseLevels, validationNoiseRepeats, ...
    mainNoiseLevel, mainNoiseRepeats, seedOffset)
fprintf("  Config: %s\n", label);

[Utask, info] = computeObjectiveDIPODPlateSparseTaskCustom( ...
    trainSet, valSet, healthy, PhiH, Bscaled, maxRank, candidateLambdaList, ...
    includeResidual, weightsMain, Cfocus, validationNoiseLevels, ...
    validationNoiseRepeats, evalOptions, seedOffset);

validationTable = evaluateValidationRanksCustom( ...
    Utask, rankSelectionList, Cfocus, healthy, PhiH, valSet, ...
    validationNoiseLevels, validationNoiseRepeats, evalOptions, weightsMain, seedOffset + 20000);
bestRankInfo = selectBestRank(validationTable);
bestRank = bestRankInfo.best_rank;

[stats, ~] = evaluateBasisSparseSensorsPlateRepeatedCustom( ...
    Utask(:, 1:bestRank), Cfocus, testSet, healthy, PhiH, mainNoiseLevel, ...
    mainNoiseRepeats, evalOptions, seedOffset + 50000);

row.config_label = string(label);
row.study_name = string(studyName);
row.study_value_numeric = double(studyValue);
row.softloc_power_q = evalOptions.softLocPower;
row.tikhonov_alpha = evalOptions.tikhonovAlpha;
row.tikhonov_floor = evalOptions.tikhonovFloor;
row.n_lambda_blocks = numel(candidateLambdaList);
row.include_residual_block = double(includeResidual);
row.raw_dictionary_size = info.rawCandidateSize;
row.orth_dictionary_size = info.orthCandidateSize;
row.best_rank_validation = bestRank;
row.validation_score = bestRankInfo.validation_score;
row.validation_sparse_di_mean = bestRankInfo.validation_sparse_di_mean;
row.validation_sparse_soft_location_mean = bestRankInfo.validation_sparse_soft_location_mean;
row.validation_sparse_patch_accuracy_mean = bestRankInfo.validation_sparse_patch_accuracy_mean;
row.recon_err_mean = stats.reconErrFullMean;
row.recon_err_std = stats.reconErrFullStd;
row.di_err_mean = stats.diErrMeanMean;
row.di_err_std = stats.diErrMeanStd;
row.soft_location_error_mean = stats.softLocErrorMeanMean;
row.soft_location_error_std = stats.softLocErrorMeanStd;
row.patch_accuracy_mean = stats.locAccuracyMean;
row.patch_accuracy_std = stats.locAccuracyStd;
row.peak_location_error_mean = stats.peakLocErrorMeanMean;
row.peak_location_error_std = stats.peakLocErrorMeanStd;
end

function validationTable = evaluateValidationRanksCustom( ...
    Utask, rankList, C, healthy, PhiH, valSet, noiseLevels, noiseRepeats, ...
    evalOptions, weights, seedBase)
rows = struct([]);
rowId = 0;

for iRank = 1:numel(rankList)
    r = rankList(iRank);
    fullMetrics = evaluateBasisFullProjectionPlateCustom(Utask, eye(healthy.nDof), r, ...
        valSet, healthy, PhiH, evalOptions);
    [aggregateStats, perNoiseTable] = evaluateBasisSparseSensorsPlateAcrossNoiseCustom( ...
        Utask(:, 1:r), C, valSet, healthy, PhiH, noiseLevels, noiseRepeats, ...
        evalOptions, seedBase + 100 * r);

    rowId = rowId + 1;
    rows(rowId).rank_r = r; %#ok<AGROW>
    rows(rowId).validation_score = computeRankSelectionScoreCustom(aggregateStats, weights);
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

validationTable = struct2table(rows);
end

function bestInfo = selectBestRank(validationTable)
[bestScore, idx] = min(validationTable.validation_score);
bestInfo.best_rank = validationTable.rank_r(idx);
bestInfo.validation_score = bestScore;
bestInfo.validation_sparse_di_mean = validationTable.validation_sparse_di_mean(idx);
bestInfo.validation_sparse_soft_location_mean = validationTable.validation_sparse_soft_location_mean(idx);
bestInfo.validation_sparse_patch_accuracy_mean = validationTable.validation_sparse_patch_accuracy_mean(idx);
end

function [Uobj, info] = computeObjectiveDIPODPlateSparseTaskCustom( ...
    trainSet, valSet, healthy, PhiH, Bscaled, maxRank, candidateLambdaList, ...
    includeResidual, weights, Ctask, validationNoiseLevels, ...
    validationNoiseRepeats, evalOptions, seedOffset)
nDof = size(trainSet.Xfull, 1);
I = eye(nDof);

Uresp = computeWeightedPODCustom(trainSet.Xfull, I, maxRank);
candidateMatrix = Uresp;

for i = 1:numel(candidateLambdaList)
    lambda = candidateLambdaList(i);
    W = I + lambda * (Bscaled' * Bscaled);
    Uweighted = computeWeightedPODCustom(trainSet.Xfull, W, maxRank);
    candidateMatrix = [candidateMatrix, Uweighted]; %#ok<AGROW>
end

if includeResidual
    Xdelta = buildDamageDeltaMatrixCustom(trainSet, PhiH);
    targetNorm = mean(vecnorm(trainSet.Xfull, 2, 1));
    Xdelta = normalizeSnapshotColumnsCustom(Xdelta, targetNorm);
    Rdelta = Xdelta - Uresp * (Uresp' * Xdelta);
    if norm(Rdelta, "fro") > 1e-12
        [Udelta, ~, ~] = svd(Rdelta, "econ");
        candidateMatrix = [candidateMatrix, Udelta(:, 1:min(maxRank, size(Udelta, 2)))]; %#ok<AGROW>
    end
end

candidateBasis = orthonormalizeColumnsCustom(candidateMatrix, 1e-10);
remaining = 1:size(candidateBasis, 2);

Uobj = zeros(nDof, 0);

info.rawCandidateSize = size(candidateMatrix, 2);
info.orthCandidateSize = size(candidateBasis, 2);
info.selectedCandidate = zeros(maxRank, 1);
info.bestScore = zeros(maxRank, 1);

for k = 1:maxRank
    baseResponseModes = min(trainSet.nModes, maxRank);

    podRefMetrics = evaluateBasisFullProjectionPlateCustom(Uresp, I, k, valSet, healthy, PhiH, evalOptions);
    podRefCurvErr = evaluateFeatureReconstructionErrorCustom(Uresp(:, 1:k), valSet.Xfull, Bscaled);
    [podRefSparseMetrics, ~] = evaluateBasisSparseSensorsPlateAcrossNoiseCustom( ...
        Uresp(:, 1:k), Ctask, valSet, healthy, PhiH, validationNoiseLevels, ...
        validationNoiseRepeats, evalOptions, seedOffset + 10000 + 100 * k);
    normRefs = makeObjectiveNormRefsCustom(podRefMetrics, podRefCurvErr, podRefSparseMetrics);

    if k <= baseResponseModes
        Uobj = Uresp(:, 1:k);
        metrics = evaluateBasisFullProjectionPlateCustom(Uobj, I, k, valSet, healthy, PhiH, evalOptions);
        curvErr = evaluateFeatureReconstructionErrorCustom(Uobj, valSet.Xfull, Bscaled);
        [sparseTaskMetrics, ~] = evaluateBasisSparseSensorsPlateAcrossNoiseCustom( ...
            Uobj, Ctask, valSet, healthy, PhiH, validationNoiseLevels, ...
            validationNoiseRepeats, evalOptions, seedOffset + 10000 + 100 * k);

        score = computeObjectiveScorePlateSparseTaskCustom(metrics, curvErr, sparseTaskMetrics, weights, normRefs);
        info.selectedCandidate(k) = k;
        info.bestScore(k) = score;
        continue;
    end

    reconLimit = max(1.5 * podRefMetrics.reconErrFull, podRefMetrics.reconErrFull + 1e-3);
    bestScore = inf;
    bestCandidate = NaN;
    bestBasis = [];

    for ii = 1:numel(remaining)
        idx = remaining(ii);
        Utry = orthonormalizeColumnsCustom([Uobj, candidateBasis(:, idx)], 1e-12);
        if size(Utry, 2) < k
            continue;
        end

        metrics = evaluateBasisFullProjectionPlateCustom(Utry, I, k, valSet, healthy, PhiH, evalOptions);
        curvErr = evaluateFeatureReconstructionErrorCustom(Utry, valSet.Xfull, Bscaled);
        [sparseTaskMetrics, ~] = evaluateBasisSparseSensorsPlateAcrossNoiseCustom( ...
            Utry, Ctask, valSet, healthy, PhiH, validationNoiseLevels, ...
            validationNoiseRepeats, evalOptions, seedOffset + 10000 + 100 * k);
        score = computeObjectiveScorePlateSparseTaskCustom(metrics, curvErr, sparseTaskMetrics, weights, normRefs);

        if metrics.reconErrFull > reconLimit
            excess = (metrics.reconErrFull - reconLimit) / (reconLimit + eps);
            score = score + 100 * excess^2;
        end

        if score < bestScore
            bestScore = score;
            bestCandidate = idx;
            bestBasis = Utry;
        end
    end

    if isempty(bestBasis)
        error("Custom sparse-task DI-POD failed at rank %d.", k);
    end

    Uobj = bestBasis;
    remaining(remaining == bestCandidate) = [];
    info.selectedCandidate(k) = bestCandidate;
    info.bestScore(k) = bestScore;
end
end

function score = computeRankSelectionScoreCustom(sparseMetrics, weights)
patchPenalty = 1 - sparseMetrics.locAccuracy;
score = weights.wSparseDI * sparseMetrics.diErrMean ...
    + weights.wSparseSoft * sparseMetrics.softLocErrorMean ...
    + weights.wSparsePatch * patchPenalty;
end

function [aggregateStats, perNoiseTable] = evaluateBasisSparseSensorsPlateAcrossNoiseCustom( ...
    Ur, C, setData, healthy, PhiH, noiseLevels, noiseRepeats, evalOptions, seedBase)
rows = struct([]);
rowId = 0;

for iNoise = 1:numel(noiseLevels)
    noiseLevel = noiseLevels(iNoise);
    repeatCount = chooseRepeatCountCustom(noiseLevel, noiseRepeats);
    [stats, ~] = evaluateBasisSparseSensorsPlateRepeatedCustom( ...
        Ur, C, setData, healthy, PhiH, noiseLevel, repeatCount, evalOptions, seedBase + 1000 * iNoise);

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

function refs = makeObjectiveNormRefsCustom(podMetrics, podCurvErr, podSparseMetrics)
refs.diErrMean = podMetrics.diErrMean;
refs.locPenalty = 1 - podMetrics.locAccuracy + podMetrics.peakLocErrorMean;
refs.softLocErrorMean = podMetrics.softLocErrorMean;
refs.reconErrFull = podMetrics.reconErrFull;
refs.curvErr = podCurvErr;
refs.sparseDIErrMean = podSparseMetrics.diErrMean;
refs.sparseSoftLocErrorMean = podSparseMetrics.softLocErrorMean;
refs.sparsePatchPenalty = 1 - podSparseMetrics.locAccuracy;
end

function score = computeObjectiveScorePlateSparseTaskCustom(metrics, curvErr, sparseMetrics, weights, refs)
locPenalty = 1 - metrics.locAccuracy + metrics.peakLocErrorMean;
sparsePatchPenalty = 1 - sparseMetrics.locAccuracy;

score = weights.wDI * normalizeByReferenceCustom(metrics.diErrMean, refs.diErrMean) ...
    + weights.wLoc * normalizeByReferenceCustom(locPenalty, refs.locPenalty) ...
    + weights.wSoftLoc * normalizeByReferenceCustom(metrics.softLocErrorMean, refs.softLocErrorMean) ...
    + weights.wRecon * normalizeByReferenceCustom(metrics.reconErrFull, refs.reconErrFull) ...
    + weights.wCurv * normalizeByReferenceCustom(curvErr, refs.curvErr) ...
    + weights.wSparseDI * normalizeByReferenceCustom(sparseMetrics.diErrMean, refs.sparseDIErrMean) ...
    + weights.wSparseSoft * normalizeByReferenceCustom(sparseMetrics.softLocErrorMean, refs.sparseSoftLocErrorMean) ...
    + weights.wSparsePatch * normalizeByReferenceCustom(sparsePatchPenalty, refs.sparsePatchPenalty);
end

function value = normalizeByReferenceCustom(metricValue, referenceValue)
value = metricValue / max(abs(referenceValue), 1e-12);
end

function U = computeWeightedPODCustom(X, W, maxRank)
R = chol(W);
Z = R * X;
[Uz, ~, ~] = svd(Z, "econ");
maxRank = min(maxRank, size(Uz, 2));
U = R \ Uz(:, 1:maxRank);
end

function Xdelta = buildDamageDeltaMatrixCustom(setData, PhiH)
nModes = setData.nModes;
Xdelta = zeros(size(setData.Xfull));

for caseId = 1:setData.nCases
    cols = (caseId - 1) * nModes + (1:nModes);
    Xdelta(:, cols) = setData.PhiCaseTrue{caseId} - PhiH(:, 1:nModes);
end
end

function Xnorm = normalizeSnapshotColumnsCustom(X, targetNorm)
Xnorm = zeros(size(X));
colNorms = vecnorm(X, 2, 1);

for j = 1:size(X, 2)
    if colNorms(j) > 1e-14
        Xnorm(:, j) = X(:, j) / colNorms(j) * targetNorm;
    end
end
end

function Q = orthonormalizeColumnsCustom(A, tol)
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

function curvErr = evaluateFeatureReconstructionErrorCustom(Ur, X, Bscaled)
Xhat = Ur * (Ur' * X);
curvErr = norm(Bscaled * (X - Xhat), "fro") / (norm(Bscaled * X, "fro") + eps);
end

function metrics = evaluateBasisFullProjectionPlateCustom(U, W, r, setData, healthy, PhiH, evalOptions)
Ur = U(:, 1:r);
Xhat = Ur * (Ur' * W * setData.Xfull);

metrics.reconErrFull = norm(setData.Xfull - Xhat, "fro") / (norm(setData.Xfull, "fro") + eps);
metrics.reconErrDisp = norm(setData.Xdisp - Xhat(setData.wDofs, :), "fro") / ...
    (norm(setData.Xdisp, "fro") + eps);

[metrics.diErrMean, metrics.diErrMax, metrics.locAccuracy, ...
    metrics.peakLocErrorMean, metrics.softLocErrorMean] = ...
    evaluatePlateDamageIndicatorFromSnapshotsCustom(Xhat, setData, healthy, PhiH, evalOptions);
end

function [stats, rawTable] = evaluateBasisSparseSensorsPlateRepeatedCustom( ...
    Ur, C, setData, healthy, PhiH, noiseLevel, nRepeats, evalOptions, seedBase)
rawRows = struct([]);

for iRep = 1:nRepeats
    rng(seedBase + iRep);
    metrics = evaluateBasisSparseSensorsPlateCustom(Ur, C, setData, healthy, PhiH, noiseLevel, evalOptions);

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

function metrics = evaluateBasisSparseSensorsPlateCustom(Ur, C, setData, healthy, PhiH, noiseLevel, evalOptions)
nModes = setData.nModes;
nCases = setData.nCases;
Xhat = zeros(size(setData.Xfull));
A = C * Ur;

alphaBeta = evalOptions.tikhonovAlpha;
floorBeta = evalOptions.tikhonovFloor;
reg = alphaBeta * trace(A' * A) / max(size(A, 2), 1);
if reg <= 0
    reg = floorBeta;
end
reg = max(reg, floorBeta);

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
    evaluatePlateDamageIndicatorFromSnapshotsCustom(Xhat, setData, healthy, PhiH, evalOptions);
end

function [diErrMean, diErrMax, locAccuracy, peakLocErrorMean, softLocErrorMean] = ...
    evaluatePlateDamageIndicatorFromSnapshotsCustom(Xhat, setData, healthy, PhiH, evalOptions)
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

    softCenter = softDamageLocation2DCustom(diHat, healthy, evalOptions.softLocPower);
    softLocError(caseId) = norm(softCenter - trueCenter);
end

diErrMean = mean(diErrCase);
diErrMax = max(diErrCase);
locAccuracy = mean(locHit);
peakLocErrorMean = mean(peakLocError);
softLocErrorMean = mean(softLocError);
end

function centerXY = softDamageLocation2DCustom(diMap, healthy, powerValue)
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

function repeatCount = chooseRepeatCountCustom(noiseLevel, noiseRepeats)
if abs(noiseLevel) < 1e-15
    repeatCount = 1;
else
    repeatCount = noiseRepeats;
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

function plotSensitivity(T, xField, yField, yLabelText, titleText, filePath, useLogX, xLabelText)
if nargin < 7
    useLogX = false;
end
if nargin < 8 || strlength(string(xLabelText)) == 0
    xLabelText = xField;
end

fig = figure("Color", "w", "Name", titleText, "Position", [120, 120, 840, 520]);
x = T.(xField);
y = T.(yField);
plot(x, y, "-o", "LineWidth", 1.4, "MarkerSize", 6);
grid on;
if useLogX
    set(gca, "XScale", "log");
end
xlabel(xLabelText, "Interpreter", "none");
ylabel(yLabelText);
title(titleText);
saveas(fig, filePath);
end

function plotDictionarySensitivity(T, filePath)
fig = figure("Color", "w", "Name", "Dictionary sensitivity", "Position", [100, 100, 960, 420]);
tiledlayout(1, 2, "TileSpacing", "compact", "Padding", "compact");

nexttile;
yyaxis left;
plot(T.raw_dictionary_size, T.patch_accuracy_mean, "-o", "LineWidth", 1.4, "MarkerSize", 6);
ylabel("Patch accuracy");
yyaxis right;
plot(T.raw_dictionary_size, T.soft_location_error_mean, "-s", "LineWidth", 1.4, "MarkerSize", 6);
ylabel("Soft location error");
xlabel("Raw candidate dictionary size");
title("Dictionary size vs localization");
grid on;

nexttile;
yyaxis left;
plot(T.raw_dictionary_size, T.recon_err_mean, "-o", "LineWidth", 1.4, "MarkerSize", 6);
ylabel("Reconstruction error");
yyaxis right;
plot(T.raw_dictionary_size, T.validation_score, "-s", "LineWidth", 1.4, "MarkerSize", 6);
ylabel("Validation score");
xlabel("Raw candidate dictionary size");
title("Dictionary size vs score");
grid on;

saveas(fig, filePath);
end

function writeSummaryMarkdown(outDir, qTable, betaTable, dictTable, evalOptionsBase, candidateLambdaListBase)
fid = fopen(fullfile(outDir, "appendix_reproducibility_sensitivity.md"), "w");
fprintf(fid, "# Reproducibility Sensitivity Summary\n\n");
fprintf(fid, "Primary setting: plate task-oriented DI-POD without patch term, S9 sensors, 3%% noise.\n\n");
fprintf(fid, "Base q = %.2f, base beta alpha = %.2e, base lambda blocks = %d.\n\n", ...
    evalOptionsBase.softLocPower, evalOptionsBase.tikhonovAlpha, numel(candidateLambdaListBase));

fprintf(fid, "## q Sensitivity\n\n");
fprintf(fid, "| q | Best rank | Validation score | DI error | Soft loc. error | Patch accuracy | Recon. error |\n");
fprintf(fid, "|---:|---:|---:|---:|---:|---:|---:|\n");
for i = 1:height(qTable)
    fprintf(fid, "| %.0f | %d | %.4f | %.4f | %.4f | %.4f | %.4f |\n", ...
        qTable.softloc_power_q(i), qTable.best_rank_validation(i), qTable.validation_score(i), ...
        qTable.di_err_mean(i), qTable.soft_location_error_mean(i), ...
        qTable.patch_accuracy_mean(i), qTable.recon_err_mean(i));
end
fprintf(fid, "\n");

fprintf(fid, "## Beta Sensitivity\n\n");
fprintf(fid, "| beta alpha | Best rank | Validation score | DI error | Soft loc. error | Patch accuracy | Recon. error |\n");
fprintf(fid, "|---:|---:|---:|---:|---:|---:|---:|\n");
for i = 1:height(betaTable)
    fprintf(fid, "| %.2e | %d | %.4f | %.4f | %.4f | %.4f | %.4f |\n", ...
        betaTable.tikhonov_alpha(i), betaTable.best_rank_validation(i), betaTable.validation_score(i), ...
        betaTable.di_err_mean(i), betaTable.soft_location_error_mean(i), ...
        betaTable.patch_accuracy_mean(i), betaTable.recon_err_mean(i));
end
fprintf(fid, "\n");

fprintf(fid, "## Candidate Dictionary Sensitivity\n\n");
fprintf(fid, "| Label | Raw size | Orth size | Best rank | Validation score | DI error | Soft loc. error | Patch accuracy |\n");
fprintf(fid, "|---|---:|---:|---:|---:|---:|---:|---:|\n");
for i = 1:height(dictTable)
    fprintf(fid, "| %s | %d | %d | %d | %.4f | %.4f | %.4f | %.4f |\n", ...
        string(dictTable.config_label(i)), dictTable.raw_dictionary_size(i), ...
        dictTable.orth_dictionary_size(i), dictTable.best_rank_validation(i), ...
        dictTable.validation_score(i), dictTable.di_err_mean(i), ...
        dictTable.soft_location_error_mean(i), dictTable.patch_accuracy_mean(i));
end
fclose(fid);
end
