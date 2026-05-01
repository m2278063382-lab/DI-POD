%RUN_BEAM_SPARSE_TASK_OBJECTIVE
% -------------------------------------------------------------------------
% Beam sparse-task objective experiment with:
% 1) validation-based automatic rank selection,
% 2) 20 noisy repeats for sparse sensing,
% 3) 4-way ablation:
%       POD
%       DI-POD sparse-recon
%       DI-POD sparse-task no-patch
%       DI-POD sparse-task full
%
% The beam patch objective uses a DI-weighted local mass score:
%   patchProximity = sum(exp(-((xElem - xTrue) / patchRadius)^2) .* DI) / sum(DI)
% This avoids the all-zero PM2 problem and avoids relying only on the peak element.
% -------------------------------------------------------------------------

clear; clc; close all;
rng(23);

%% 0. Paths and source data
rootDir = fileparts(mfilename("fullpath"));
sourceFile = fullfile(rootDir, "results", "pod_dipod_train_test", ...
    "pod_dipod_train_test_results.mat");
outDir = fullfile(rootDir, "results", "beam_sparse_task_objective");
if ~exist(outDir, "dir")
    mkdir(outDir);
end

if ~exist(sourceFile, "file")
    error("Missing source file: %s. Run run_pod_dipod_train_test.m first.", sourceFile);
end

data = load(sourceFile, ...
    "params", "healthy", "PhiH", ...
    "basisTrainSet", "valSet", "testSet", ...
    "Bscaled", "evalOptions", "UPOD", "UDIPOD", ...
    "candidateLambdaList");

params = data.params;
healthy = data.healthy;
PhiH = data.PhiH;
basisTrainSet = data.basisTrainSet;
valSet = data.valSet;
testSet = data.testSet;
Bscaled = data.Bscaled;
evalOptions = data.evalOptions;
UPOD = data.UPOD;
UDIPOD_sparseRecon = data.UDIPOD;
candidateLambdaList = data.candidateLambdaList;

fprintf("\nBeam sparse-task objective experiment\n");
fprintf("Loaded source: %s\n", sourceFile);
fprintf("Train / val / test cases: %d / %d / %d\n", ...
    basisTrainSet.nCases, valSet.nCases, testSet.nCases);

%% 1. Settings
maxRank = 12;
rankSelectionList = 5:maxRank;
rankPlotList = rankSelectionList;

weights.wDI = 1.0;
weights.wLoc = 0.0;
weights.wSoftLoc = 2.0;
weights.wRecon = 0.05;
weights.wCurv = 0.25;
weights.wSparseDI = 1.0;
weights.wSparseSoft = 1.0;
weights.wSparsePatch = 1.0;

weightsNoPatch = weights;
weightsNoPatch.wSparsePatch = 0.0;
weightsFull = weights;
beamPatchRadius = 0.15;
evalOptions.patchRadius = beamPatchRadius;

sensorName = "S5";
sensorXOverL = [0.15, 0.35, 0.55, 0.75, 0.95];
Cfocus = buildDisplacementSensorMatrix(healthy, sensorXOverL);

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
fprintf("Beam DI-weighted patch radius = %.3f L\n", beamPatchRadius);

%% 2. Build sparse-task DI-POD bases
[UDIPOD_sparseTaskNoPatch, sparseTaskInfoNoPatch] = computeObjectiveDIPODBeamSparseTask( ...
    basisTrainSet, valSet, healthy, PhiH, Bscaled, maxRank, ...
    candidateLambdaList, weightsNoPatch, Cfocus, validationNoiseLevels, ...
    validationNoiseRepeats, evalOptions);

[UDIPOD_sparseTaskFull, sparseTaskInfoFull] = computeObjectiveDIPODBeamSparseTask( ...
    basisTrainSet, valSet, healthy, PhiH, Bscaled, maxRank, ...
    candidateLambdaList, weightsFull, Cfocus, validationNoiseLevels, ...
    validationNoiseRepeats, evalOptions);

%% 3. Evaluate all methods on the test set
methodNames = [ ...
    "POD"; ...
    "DI-POD sparse-recon"; ...
    "DI-POD sparse-task no-patch"; ...
    "DI-POD sparse-task full"];
methodBases = { ...
    UPOD, ...
    UDIPOD_sparseRecon, ...
    UDIPOD_sparseTaskNoPatch, ...
    UDIPOD_sparseTaskFull};

[fullTable, sparseRawTable, sparseSummaryTable] = evaluateMethodsOverRanks( ...
    methodNames, methodBases, rankSelectionList, Cfocus, sensorName, ...
    healthy, PhiH, testSet, testNoiseLevels, testNoiseRepeats, evalOptions);

writetable(fullTable, fullfile(outDir, "beam_sparse_task_full_projection.csv"));
writetable(sparseRawTable, fullfile(outDir, "beam_sparse_task_sensor_repeat_raw.csv"));
writetable(sparseSummaryTable, fullfile(outDir, "beam_sparse_task_sensor_summary.csv"));

%% 4. Validation-based automatic best rank
validationTable = evaluateValidationRanks( ...
    methodNames, methodBases, rankSelectionList, Cfocus, ...
    healthy, PhiH, valSet, validationNoiseLevels, validationNoiseRepeats, ...
    evalOptions, weightsFull);
writetable(validationTable, fullfile(outDir, "validation_rank_scores.csv"));

bestRankTable = selectBestRanks(validationTable);
writetable(bestRankTable, fullfile(outDir, "validation_best_rank_summary.csv"));

%% 5. Main auto-rank comparison
mainTable = buildAutoRankMainTable( ...
    methodNames, bestRankTable, fullTable, sparseSummaryTable, mainNoiseLevel);
writetable(mainTable, fullfile(outDir, "beam_sparse_task_auto_rank_comparison.csv"));
writetable(mainTable, fullfile(outDir, "ablation_auto_rank_comparison.csv"));

%% 6. Save MAT
save(fullfile(outDir, "beam_sparse_task_objective_results.mat"), ...
    "params", "healthy", "PhiH", ...
    "basisTrainSet", "valSet", "testSet", ...
    "Bscaled", "evalOptions", ...
    "weights", "weightsNoPatch", "weightsFull", ...
    "beamPatchRadius", ...
    "maxRank", "rankSelectionList", "rankPlotList", ...
    "sensorName", "sensorXOverL", ...
    "validationNoiseLevels", "validationNoiseRepeats", ...
    "testNoiseLevels", "testNoiseRepeats", "mainNoiseLevel", ...
    "UPOD", "UDIPOD_sparseRecon", ...
    "UDIPOD_sparseTaskNoPatch", "UDIPOD_sparseTaskFull", ...
    "sparseTaskInfoNoPatch", "sparseTaskInfoFull", ...
    "fullTable", "sparseRawTable", "sparseSummaryTable", ...
    "validationTable", "bestRankTable", "mainTable");

%% 7. Figures
plotSparseComparison(sparseSummaryTable, mainNoiseLevel, ...
    fullfile(outDir, "beam_sparse_task_s5_noise3_comparison.png"));
plotFullComparison(fullTable, ...
    fullfile(outDir, "beam_sparse_task_full_projection_comparison.png"));
plotValidationScores(validationTable, ...
    fullfile(outDir, "beam_validation_rank_scores.png"));

writeNotes(outDir, mainTable, bestRankTable, sensorName, ...
    validationNoiseLevels, validationNoiseRepeats, ...
    testNoiseRepeats, mainNoiseLevel, weightsFull);

fprintf("\nBeam sparse-task objective results saved to:\n%s\n", outDir);
fprintf("Suggested outputs to inspect:\n");
fprintf("1) beam_sparse_task_auto_rank_comparison.csv\n");
fprintf("2) validation_best_rank_summary.csv\n");
fprintf("3) beam_sparse_task_s5_noise3_comparison.png\n");

function [fullTable, sparseRawTable, sparseSummaryTable] = evaluateMethodsOverRanks( ...
    methodNames, methodBases, rankList, C, sensorName, healthy, PhiH, ...
    setData, noiseLevels, noiseRepeats, evalOptions)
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
        fullMetrics = evaluateBasisFullProjection(U, eye(nDof), r, ...
            setData, healthy, PhiH, evalOptions);

        fullId = fullId + 1;
        fullRows(fullId).method = methodName; %#ok<AGROW>
        fullRows(fullId).rank_r = r;
        fullRows(fullId).recon_err_full = fullMetrics.reconErrFull;
        fullRows(fullId).recon_err_disp = fullMetrics.reconErrDisp;
        fullRows(fullId).di_err_mean = fullMetrics.diErrMean;
        fullRows(fullId).di_err_max = fullMetrics.diErrMax;
        fullRows(fullId).patch_accuracy_pm2 = fullMetrics.locAccuracyPm2;
        fullRows(fullId).patch_penalty_pm2 = 1 - fullMetrics.locAccuracyPm2;
        fullRows(fullId).patch_proximity = fullMetrics.patchProximity;
        fullRows(fullId).patch_proximity_penalty = 1 - fullMetrics.patchProximity;
        fullRows(fullId).location_error_mean = fullMetrics.locErrorMean;
        fullRows(fullId).soft_location_error_mean = fullMetrics.softLocErrorMean;

        for iNoise = 1:numel(noiseLevels)
            noiseLevel = noiseLevels(iNoise);
            repeatCount = chooseRepeatCount(noiseLevel, noiseRepeats);
            seedBase = 20275000 + 10000 * iMethod + 1000 * iNoise + 100 * r;

            [stats, rawTable] = evaluateBasisSparseSensorsRepeated( ...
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
            sparseSummaryRows(sparseSummaryId).patch_accuracy_pm2_mean = stats.locAccuracyPm2Mean;
            sparseSummaryRows(sparseSummaryId).patch_accuracy_pm2_std = stats.locAccuracyPm2Std;
            sparseSummaryRows(sparseSummaryId).patch_penalty_pm2_mean = 1 - stats.locAccuracyPm2Mean;
            sparseSummaryRows(sparseSummaryId).patch_proximity_mean = stats.patchProximityMean;
            sparseSummaryRows(sparseSummaryId).patch_proximity_std = stats.patchProximityStd;
            sparseSummaryRows(sparseSummaryId).patch_proximity_penalty_mean = 1 - stats.patchProximityMean;
            sparseSummaryRows(sparseSummaryId).location_error_mean = stats.locErrorMeanMean;
            sparseSummaryRows(sparseSummaryId).location_error_std = stats.locErrorMeanStd;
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
                sparseRawRows(sparseRawId).patch_accuracy_pm2 = rawStruct(j).patch_accuracy_pm2;
                sparseRawRows(sparseRawId).patch_penalty_pm2 = 1 - rawStruct(j).patch_accuracy_pm2;
                sparseRawRows(sparseRawId).patch_proximity = rawStruct(j).patch_proximity;
                sparseRawRows(sparseRawId).patch_proximity_penalty = 1 - rawStruct(j).patch_proximity;
                sparseRawRows(sparseRawId).location_error_mean = rawStruct(j).location_error_mean;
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
    noiseLevels, noiseRepeats, evalOptions, weights)
rows = struct([]);
rowId = 0;

for iMethod = 1:numel(methodNames)
    U = methodBases{iMethod};
    methodName = methodNames(iMethod);

    for iRank = 1:numel(rankList)
        r = rankList(iRank);
        seedBase = 20278000 + 10000 * iMethod + 100 * r;

        fullMetrics = evaluateBasisFullProjection(U, eye(healthy.nDof), r, ...
            valSet, healthy, PhiH, evalOptions);
        [aggregateStats, perNoiseTable] = evaluateBasisSparseSensorsAcrossNoise( ...
            U(:, 1:r), C, valSet, healthy, PhiH, noiseLevels, noiseRepeats, ...
            evalOptions, seedBase);

        rowId = rowId + 1;
        rows(rowId).method = methodName; %#ok<AGROW>
        rows(rowId).rank_r = r;
        rows(rowId).validation_score = computeRankSelectionScore(aggregateStats, weights);
        rows(rowId).validation_sparse_di_mean = aggregateStats.diErrMean;
        rows(rowId).validation_sparse_soft_location_mean = aggregateStats.softLocErrorMean;
        rows(rowId).validation_sparse_patch_accuracy_pm2_mean = aggregateStats.locAccuracyPm2;
        rows(rowId).validation_sparse_patch_penalty_pm2_mean = 1 - aggregateStats.locAccuracyPm2;
        rows(rowId).validation_sparse_patch_proximity_mean = aggregateStats.patchProximity;
        rows(rowId).validation_sparse_patch_proximity_penalty_mean = 1 - aggregateStats.patchProximity;
        rows(rowId).validation_sparse_di_std = aggregateStats.diErrStdAcrossNoise;
        rows(rowId).validation_sparse_soft_location_std = aggregateStats.softLocErrorStdAcrossNoise;
        rows(rowId).validation_sparse_patch_accuracy_pm2_std = aggregateStats.locAccuracyPm2StdAcrossNoise;
        rows(rowId).validation_sparse_patch_proximity_std = aggregateStats.patchProximityStdAcrossNoise;
        rows(rowId).validation_full_di_err = fullMetrics.diErrMean;
        rows(rowId).validation_full_soft_location_error = fullMetrics.softLocErrorMean;
        rows(rowId).validation_full_patch_accuracy_pm2 = fullMetrics.locAccuracyPm2;
        rows(rowId).validation_full_patch_proximity = fullMetrics.patchProximity;
        rows(rowId).validation_noisy_rows = height(perNoiseTable);
    end
end

validationTable = struct2table(rows);
end

function bestRankTable = selectBestRanks(validationTable)
methods = unique(string(validationTable.method), "stable");
rows = struct([]);

for i = 1:numel(methods)
    methodMask = string(validationTable.method) == methods(i);
    T = validationTable(methodMask, :);
    [bestScore, idx] = min(T.validation_score);

    rows(i).method = methods(i); %#ok<AGROW>
    rows(i).best_rank = T.rank_r(idx);
    rows(i).validation_score = bestScore;
    rows(i).validation_sparse_di_mean = T.validation_sparse_di_mean(idx);
    rows(i).validation_sparse_soft_location_mean = T.validation_sparse_soft_location_mean(idx);
    rows(i).validation_sparse_patch_accuracy_pm2_mean = T.validation_sparse_patch_accuracy_pm2_mean(idx);
    rows(i).validation_sparse_patch_penalty_pm2_mean = T.validation_sparse_patch_penalty_pm2_mean(idx);
    rows(i).validation_sparse_patch_proximity_mean = T.validation_sparse_patch_proximity_mean(idx);
    rows(i).validation_sparse_patch_proximity_penalty_mean = T.validation_sparse_patch_proximity_penalty_mean(idx);
    rows(i).validation_sparse_di_std = T.validation_sparse_di_std(idx);
    rows(i).validation_sparse_soft_location_std = T.validation_sparse_soft_location_std(idx);
    rows(i).validation_sparse_patch_accuracy_pm2_std = T.validation_sparse_patch_accuracy_pm2_std(idx);
    rows(i).validation_sparse_patch_proximity_std = T.validation_sparse_patch_proximity_std(idx);
end

bestRankTable = struct2table(rows);
end

function mainTable = buildAutoRankMainTable( ...
    methodNames, bestRankTable, fullTable, sparseSummaryTable, mainNoiseLevel)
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
    rows(i).validation_score = bestInfo.validation_score(1);
    rows(i).validation_sparse_di_mean = bestInfo.validation_sparse_di_mean(1);
    rows(i).validation_sparse_soft_location_mean = bestInfo.validation_sparse_soft_location_mean(1);
    rows(i).validation_sparse_patch_accuracy_pm2_mean = bestInfo.validation_sparse_patch_accuracy_pm2_mean(1);
    rows(i).validation_sparse_patch_proximity_mean = bestInfo.validation_sparse_patch_proximity_mean(1);
    rows(i).full_di_err = fullInfo.di_err_mean(1);
    rows(i).full_soft_location_error = fullInfo.soft_location_error_mean(1);
    rows(i).full_patch_accuracy_pm2 = fullInfo.patch_accuracy_pm2(1);
    rows(i).full_patch_proximity = fullInfo.patch_proximity(1);
    rows(i).full_recon_err = fullInfo.recon_err_full(1);
    rows(i).sparse_noise_di_err_mean = sparseInfo.di_err_mean(1);
    rows(i).sparse_noise_di_err_std = sparseInfo.di_err_std(1);
    rows(i).sparse_noise_soft_location_error_mean = sparseInfo.soft_location_error_mean(1);
    rows(i).sparse_noise_soft_location_error_std = sparseInfo.soft_location_error_std(1);
    rows(i).sparse_noise_patch_accuracy_pm2_mean = sparseInfo.patch_accuracy_pm2_mean(1);
    rows(i).sparse_noise_patch_accuracy_pm2_std = sparseInfo.patch_accuracy_pm2_std(1);
    rows(i).sparse_noise_patch_proximity_mean = sparseInfo.patch_proximity_mean(1);
    rows(i).sparse_noise_patch_proximity_std = sparseInfo.patch_proximity_std(1);
    rows(i).sparse_noise_recon_err_mean = sparseInfo.recon_err_full_mean(1);
    rows(i).sparse_noise_recon_err_std = sparseInfo.recon_err_full_std(1);
end

mainTable = struct2table(rows);
end

function [Uobj, info] = computeObjectiveDIPODBeamSparseTask( ...
    trainSet, valSet, healthy, PhiH, Bscaled, maxRank, candidateLambdaList, ...
    weights, Ctask, validationNoiseLevels, validationNoiseRepeats, evalOptions)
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
fprintf("Beam sparse-task DI-POD candidate basis size: %d\n", numel(remaining));

Uobj = zeros(nDof, 0);

info.selectedCandidate = zeros(maxRank, 1);
info.bestScore = zeros(maxRank, 1);
info.validationDIErr = zeros(maxRank, 1);
info.validationSoftLocErrorMean = zeros(maxRank, 1);
info.validationReconErr = zeros(maxRank, 1);
info.validationCurvErr = zeros(maxRank, 1);
info.validationSparseDIErr = zeros(maxRank, 1);
info.validationSparseSoftLocError = zeros(maxRank, 1);
info.validationSparsePatchAccuracyPm2 = zeros(maxRank, 1);
info.validationSparsePatchProximity = zeros(maxRank, 1);

for k = 1:maxRank
    baseResponseModes = min(trainSet.nModes, maxRank);

    podRefMetrics = evaluateBasisFullProjection(Uresp, I, k, valSet, healthy, PhiH, evalOptions);
    podRefCurvErr = evaluateFeatureReconstructionError(Uresp(:, 1:k), valSet.Xfull, Bscaled);
    sparseSeedBase = 20280000 + 100 * k;
    [podRefSparseMetrics, ~] = evaluateBasisSparseSensorsAcrossNoise( ...
        Uresp(:, 1:k), Ctask, valSet, healthy, PhiH, ...
        validationNoiseLevels, validationNoiseRepeats, evalOptions, sparseSeedBase);
    normRefs = makeObjectiveNormRefs(podRefMetrics, podRefCurvErr, podRefSparseMetrics);

    if k <= baseResponseModes
        Uobj = Uresp(:, 1:k);
        metrics = evaluateBasisFullProjection(Uobj, I, k, valSet, healthy, PhiH, evalOptions);
        curvErr = evaluateFeatureReconstructionError(Uobj, valSet.Xfull, Bscaled);
        [sparseTaskMetrics, ~] = evaluateBasisSparseSensorsAcrossNoise( ...
            Uobj, Ctask, valSet, healthy, PhiH, ...
            validationNoiseLevels, validationNoiseRepeats, evalOptions, sparseSeedBase);

        score = computeObjectiveScoreBeam(metrics, curvErr, sparseTaskMetrics, weights, normRefs);

        info.selectedCandidate(k) = k;
        info.bestScore(k) = score;
        info.validationDIErr(k) = metrics.diErrMean;
        info.validationSoftLocErrorMean(k) = metrics.softLocErrorMean;
        info.validationReconErr(k) = metrics.reconErrFull;
        info.validationCurvErr(k) = curvErr;
        info.validationSparseDIErr(k) = sparseTaskMetrics.diErrMean;
        info.validationSparseSoftLocError(k) = sparseTaskMetrics.softLocErrorMean;
        info.validationSparsePatchAccuracyPm2(k) = sparseTaskMetrics.locAccuracyPm2;
        info.validationSparsePatchProximity(k) = sparseTaskMetrics.patchProximity;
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

        metrics = evaluateBasisFullProjection(Utry, I, k, valSet, healthy, PhiH, evalOptions);
        curvErr = evaluateFeatureReconstructionError(Utry, valSet.Xfull, Bscaled);
        [sparseTaskMetrics, ~] = evaluateBasisSparseSensorsAcrossNoise( ...
            Utry, Ctask, valSet, healthy, PhiH, ...
            validationNoiseLevels, validationNoiseRepeats, evalOptions, sparseSeedBase);

        score = computeObjectiveScoreBeam(metrics, curvErr, sparseTaskMetrics, weights, normRefs);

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
        error("Beam sparse-task DI-POD failed at rank %d.", k);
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
    info.validationSparsePatchAccuracyPm2(k) = bestSparseTaskMetrics.locAccuracyPm2;
    info.validationSparsePatchProximity(k) = bestSparseTaskMetrics.patchProximity;

    fprintf("Rank %2d/%2d: score = %.4f, val DI = %.4f, sparse DI = %.4f, sparse soft = %.4f, sparse patch = %.4f\n", ...
        k, maxRank, bestScore, bestMetrics.diErrMean, ...
        bestSparseTaskMetrics.diErrMean, bestSparseTaskMetrics.softLocErrorMean, ...
        bestSparseTaskMetrics.patchProximity);
end
end

function score = computeRankSelectionScore(sparseMetrics, weights)
patchPenalty = 1 - sparseMetrics.patchProximity;
score = weights.wSparseDI * sparseMetrics.diErrMean ...
    + weights.wSparseSoft * sparseMetrics.softLocErrorMean ...
    + weights.wSparsePatch * patchPenalty;
end

function [aggregateStats, perNoiseTable] = evaluateBasisSparseSensorsAcrossNoise( ...
    Ur, C, setData, healthy, PhiH, noiseLevels, noiseRepeats, evalOptions, seedBase)
rows = struct([]);
rowId = 0;

for iNoise = 1:numel(noiseLevels)
    noiseLevel = noiseLevels(iNoise);
    repeatCount = chooseRepeatCount(noiseLevel, noiseRepeats);
    [stats, ~] = evaluateBasisSparseSensorsRepeated( ...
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

function [stats, rawTable] = evaluateBasisSparseSensorsRepeated( ...
    Ur, C, setData, healthy, PhiH, noiseLevel, nRepeats, evalOptions, seedBase)
rawRows = struct([]);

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

function repeatCount = chooseRepeatCount(noiseLevel, noiseRepeats)
if abs(noiseLevel) < 1e-15
    repeatCount = 1;
else
    repeatCount = noiseRepeats;
end
end

function refs = makeObjectiveNormRefs(podMetrics, podCurvErr, podSparseMetrics)
refs.diErrMean = podMetrics.diErrMean;
refs.locPenalty = 1 - podMetrics.locAccuracyPm2 + podMetrics.locErrorMean;
refs.softLocErrorMean = podMetrics.softLocErrorMean;
refs.reconErrFull = podMetrics.reconErrFull;
refs.curvErr = podCurvErr;
refs.sparseDIErrMean = podSparseMetrics.diErrMean;
refs.sparseSoftLocErrorMean = podSparseMetrics.softLocErrorMean;
refs.sparsePatchPenalty = 1 - podSparseMetrics.patchProximity;
end

function score = computeObjectiveScoreBeam(metrics, curvErr, sparseMetrics, weights, refs)
locPenalty = 1 - metrics.locAccuracyPm2 + metrics.locErrorMean;
sparsePatchPenalty = 1 - sparseMetrics.patchProximity;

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
    if setData.caseSummary(caseId, 2) == 0
        Xdelta(:, cols) = zeros(size(PhiH(:, 1:nModes)));
    else
        Xdelta(:, cols) = setData.PhiCaseTrue{caseId} - PhiH(:, 1:nModes);
    end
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

function metrics = evaluateBasisFullProjection(U, W, r, setData, healthy, PhiH, evalOptions)
Ur = U(:, 1:r);
Xhat = Ur * (Ur' * W * setData.Xfull);

metrics.reconErrFull = norm(setData.Xfull - Xhat, "fro") / (norm(setData.Xfull, "fro") + eps);
metrics.reconErrDisp = norm(setData.Xdisp - Xhat(setData.wDofs, :), "fro") / ...
    (norm(setData.Xdisp, "fro") + eps);

[metrics.diErrMean, metrics.diErrMax, metrics.locAccuracy, metrics.locAccuracyPm1, ...
    metrics.locAccuracyPm2, metrics.locAccuracyPm3, metrics.locErrorMean, ...
    metrics.softLocErrorMean, metrics.patchProximity] = evaluateDamageIndicatorFromSnapshots( ...
    Xhat, setData, healthy, PhiH, evalOptions);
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
[metrics.diErrMean, metrics.diErrMax, metrics.locAccuracy, metrics.locAccuracyPm1, ...
    metrics.locAccuracyPm2, metrics.locAccuracyPm3, metrics.locErrorMean, ...
    metrics.softLocErrorMean, metrics.patchProximity] = evaluateDamageIndicatorFromSnapshots( ...
    Xhat, setData, healthy, PhiH, evalOptions);
end

function [diErrMean, diErrMax, locAccuracy, locAccuracyPm1, locAccuracyPm2, ...
    locAccuracyPm3, locErrorMean, softLocErrorMean, patchProximityMean] = evaluateDamageIndicatorFromSnapshots( ...
    Xhat, setData, healthy, PhiH, evalOptions)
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

function C = buildDisplacementSensorMatrix(model, xOverL)
nSensor = numel(xOverL);
C = zeros(nSensor, model.nDof);

for i = 1:nSensor
    [~, nodeId] = min(abs(model.nodeCoords / model.L - xOverL(i)));
    wDof = 2 * nodeId - 1;
    C(i, wDof) = 1;
end
end

function plotSparseComparison(T, noiseLevel, filePath)
maskNoise = abs(T.noise_level - noiseLevel) < 1e-12;
methods = unique(string(T.method), "stable");
colors = lines(numel(methods));

fig = figure("Color", "w", "Name", "Beam sparse comparison", ...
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
title(sprintf("Beam S5 sparse sensors, noise = %.0f%% (mean \\pm std)", 100 * noiseLevel));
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
title("Beam sparse-task soft localization (mean \pm std)");
legend(methods, "Location", "northeast");

saveas(fig, filePath);
end

function plotFullComparison(T, filePath)
methods = unique(string(T.method), "stable");
colors = lines(numel(methods));

fig = figure("Color", "w", "Name", "Beam full comparison", ...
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
title("Beam full-field projection DI error");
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
title("Beam full-field soft localization");
legend(methods, "Location", "northeast");

saveas(fig, filePath);
end

function plotValidationScores(T, filePath)
methods = unique(string(T.method), "stable");
colors = lines(numel(methods));

fig = figure("Color", "w", "Name", "Beam validation rank scores", ...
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
title("Beam automatic best-rank selection on validation set");
legend(methods, "Location", "best");

saveas(fig, filePath);
end

function writeNotes(outDir, mainTable, bestRankTable, sensorName, ...
    validationNoiseLevels, validationNoiseRepeats, ...
    testNoiseRepeats, mainNoiseLevel, weights)
notesFile = fullfile(outDir, "beam_sparse_task_notes.txt");
fid = fopen(notesFile, "w");

fprintf(fid, "Beam sparse-task objective comparison\n");
fprintf(fid, "====================================\n\n");
fprintf(fid, "Sparse sensor layout: %s\n", sensorName);
fprintf(fid, "Beam patch metric: DI-weighted local mass around true damage\n");
fprintf(fid, "Validation sparse noise levels: %s\n", mat2str(validationNoiseLevels, 3));
fprintf(fid, "Validation sparse repeats (for noisy cases): %d\n", validationNoiseRepeats);
fprintf(fid, "Test noisy repeat count: %d\n", testNoiseRepeats);
fprintf(fid, "Main reported noisy case: %.1f%%\n\n", 100 * mainNoiseLevel);

fprintf(fid, "Sparse objective weights\n");
fprintf(fid, "  wSparseDI    = %.3f\n", weights.wSparseDI);
fprintf(fid, "  wSparseSoft  = %.3f\n", weights.wSparseSoft);
fprintf(fid, "  wSparsePatch = %.3f\n\n", weights.wSparsePatch);

fprintf(fid, "Validation best rank summary\n");
fprintf(fid, "----------------------------\n");
for i = 1:height(bestRankTable)
    fprintf(fid, "%s\n", string(bestRankTable.method(i)));
    fprintf(fid, "  best rank                  = %d\n", bestRankTable.best_rank(i));
    fprintf(fid, "  validation score           = %.6f\n", bestRankTable.validation_score(i));
    fprintf(fid, "  validation sparse DI       = %.6f\n", bestRankTable.validation_sparse_di_mean(i));
    fprintf(fid, "  validation sparse soft     = %.6f\n", bestRankTable.validation_sparse_soft_location_mean(i));
    fprintf(fid, "  validation sparse patch proximity = %.6f\n", ...
        bestRankTable.validation_sparse_patch_proximity_mean(i));
    fprintf(fid, "  validation sparse patchPM2        = %.6f\n\n", ...
        bestRankTable.validation_sparse_patch_accuracy_pm2_mean(i));
end

fprintf(fid, "Main comparison at automatic best rank\n");
fprintf(fid, "--------------------------------------\n");
for i = 1:height(mainTable)
    fprintf(fid, "%s\n", string(mainTable.method(i)));
    fprintf(fid, "  best rank                  = %d\n", mainTable.best_rank_validation(i));
    fprintf(fid, "  full DI error              = %.6f\n", mainTable.full_di_err(i));
    fprintf(fid, "  full soft location error   = %.6f\n", mainTable.full_soft_location_error(i));
    fprintf(fid, "  full patch proximity       = %.6f\n", mainTable.full_patch_proximity(i));
    fprintf(fid, "  full patchPM2 accuracy     = %.6f\n", mainTable.full_patch_accuracy_pm2(i));
    fprintf(fid, "  sparse DI error            = %.6f +/- %.6f\n", ...
        mainTable.sparse_noise_di_err_mean(i), mainTable.sparse_noise_di_err_std(i));
    fprintf(fid, "  sparse soft location       = %.6f +/- %.6f\n", ...
        mainTable.sparse_noise_soft_location_error_mean(i), ...
        mainTable.sparse_noise_soft_location_error_std(i));
    fprintf(fid, "  sparse patch proximity     = %.6f +/- %.6f\n", ...
        mainTable.sparse_noise_patch_proximity_mean(i), ...
        mainTable.sparse_noise_patch_proximity_std(i));
    fprintf(fid, "  sparse patchPM2 accuracy   = %.6f +/- %.6f\n\n", ...
        mainTable.sparse_noise_patch_accuracy_pm2_mean(i), ...
        mainTable.sparse_noise_patch_accuracy_pm2_std(i));
end

fclose(fid);
end
