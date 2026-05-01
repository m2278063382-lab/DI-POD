%RUN_PLATE_WEIGHT_SENSITIVITY
% -------------------------------------------------------------------------
% 对二维板算例的 DI-POD 目标函数权重做粗网格敏感性分析。
%
% 目的：
%   不再直接沿用梁算例的参数，而是在矩形薄板上单独扫描：
%       wSoftLoc, wCurv, wSparse
%   看哪些权重区间能够在二维板上形成更稳定、合理的结果。
%
% 扫描对象：
%   1) wSoftLoc : 二维 soft/centroid 连续定位误差权重
%   2) wCurv    : 板曲率特征重构误差权重
%   3) wSparse  : 稀疏传感器重构误差权重
%
% 固定不扫的参数：
%   wDI    = 1.0   (主任务，始终保留)
%   wRecon = 0.05  (避免响应严重失真)
%   wLoc   = 0.0   (二维板先不用离散 patch 命中率直接参与目标函数)
%
% 当前脚本采用“固定主阶数”的 coarse scan：
%   - 主阶数 targetRank = 12
%   - 这样可以把重点放在“目标函数权重本身”对板算例的影响上
%   - 如果粗扫描找到较优区域，后续再围绕局部区域细化
%
% 输出：
%   ./results/plate_weight_sensitivity_normalized/
% -------------------------------------------------------------------------

clear; clc; close all;
rng(19);

%% 0. 路径与输入
rootDir = fileparts(mfilename("fullpath"));
baselineFile = fullfile(rootDir, "results", "pod_baseline", "plate_pod_baseline_results.mat");
outDir = fullfile(rootDir, "results", "plate_weight_sensitivity_normalized");
summaryFile = fullfile(outDir, "plate_weight_sensitivity_summary.csv");
resultMatFile = fullfile(outDir, "plate_weight_sensitivity_results.mat");
if ~exist(outDir, "dir")
    mkdir(outDir);
end

if ~exist(baselineFile, "file")
    error("未找到板 POD 基线结果：%s\n请先运行 run_plate_pod_baseline.m", baselineFile);
end

data = load(baselineFile, "params", "healthy", "PhiH", "setData");
params = data.params;
healthy = data.healthy;
PhiH = data.PhiH;
allSet = data.setData;

%% 1. 与板 DI-POD 主脚本保持一致的 train / val / test 划分
tol = 1e-10;
xVals = allSet.caseSummary(:, 2);
yVals = allSet.caseSummary(:, 3);
sevVals = allSet.caseSummary(:, 4);

trainPositions = [ ...
    0.30, 0.25; ...
    0.30, 0.75; ...
    0.45, 0.50; ...
    0.60, 0.25; ...
    0.60, 0.75; ...
    0.75, 0.50];

valPositions = [ ...
    0.30, 0.50; ...
    0.45, 0.25; ...
    0.45, 0.75];

testPositions = [ ...
    0.60, 0.50; ...
    0.75, 0.25; ...
    0.75, 0.75];

trainMask = matchesAnyPosition(xVals, yVals, trainPositions, tol) & ...
    matchesAny(sevVals, [0.10, 0.20, 0.30], tol);
valMask = matchesAnyPosition(xVals, yVals, valPositions, tol) & ...
    matchesAny(sevVals, [0.10, 0.20, 0.30], tol);
testMask = matchesAnyPosition(xVals, yVals, testPositions, tol) | ...
    matchesAny(sevVals, [0.05], tol);

trainSet = subsetPlateCaseSet(allSet, trainMask);
valSet = subsetPlateCaseSet(allSet, valMask);
testSet = subsetPlateCaseSet(allSet, testMask);

fprintf("\nPlate DI-POD weight sensitivity\n");
fprintf("Train / val / test cases: %d / %d / %d\n", ...
    trainSet.nCases, valSet.nCases, testSet.nCases);

%% 2. 固定实验配置
targetRank = 12;
candidateLambdaList = [0.03, 0.10, 0.30, 1.0, 3.0];
evalOptions.softLocPower = 4;

focusSensorName = "S9";
focusSensorCoords = [ ...
    0.20, 0.20; 0.50, 0.20; 0.80, 0.20; ...
    0.20, 0.50; 0.50, 0.50; 0.80, 0.50; ...
    0.20, 0.80; 0.50, 0.80; 0.80, 0.80];
focusNoise = 0.03;
focusSensorMatrix = buildPlateDisplacementSensorMatrix(healthy, focusSensorCoords);

objectiveSensorLayouts = { ...
    [0.20, 0.20; 0.50, 0.20; 0.80, 0.20; 0.20, 0.50; 0.50, 0.50; 0.80, 0.50; 0.20, 0.80; 0.50, 0.80; 0.80, 0.80], ...
    [0.15, 0.20; 0.38, 0.20; 0.62, 0.20; 0.85, 0.20; ...
     0.15, 0.50; 0.38, 0.50; 0.62, 0.50; 0.85, 0.50; ...
     0.15, 0.80; 0.38, 0.80; 0.62, 0.80; 0.85, 0.80]};

B = buildPlateCurvatureOperator(healthy);
Bscaled = scaleFeatureOperator(B, trainSet.Xfull);

%% 3. POD 参考基线
UPOD = computeWeightedPOD(trainSet.Xfull, eye(healthy.nDof), targetRank);
podFull = evaluateBasisFullProjectionPlate(UPOD, eye(healthy.nDof), targetRank, ...
    testSet, healthy, PhiH, evalOptions);
podSparse = evaluateBasisSparseSensorsPlate(UPOD(:, 1:targetRank), focusSensorMatrix, ...
    testSet, healthy, PhiH, focusNoise, evalOptions);

%% 4. 粗网格扫描设置
% 这是第一轮 coarse scan，故意只取较少点位。
% 如果后面发现某个局部区域明显更优，再围绕该区域细扫。
wSoftLocList = [0.0, 0.25, 0.50, 1.00];
wCurvList = [0.0, 0.05, 0.10, 0.20];
wSparseList = [0.0, 0.05, 0.10, 0.20];

nConfig = numel(wSoftLocList) * numel(wCurvList) * numel(wSparseList);
rows = struct([]);
rowId = 0;

fprintf("Coarse sensitivity grid: %d configs\n", nConfig);
fprintf("targetRank = %d, sensor = %s, noise = %.0f%%\n", ...
    targetRank, focusSensorName, 100 * focusNoise);

%% 5. 开始扫描
reuseExistingSummary = exist(summaryFile, "file") && exist(resultMatFile, "file");

if reuseExistingSummary
    fprintf("Existing sensitivity summary found. Reusing saved results.\n");
    summaryTable = readtable(summaryFile);
    cache = load(resultMatFile, "podFull", "podSparse");
    podFull = cache.podFull;
    podSparse = cache.podSparse;
else
    for iSparse = 1:numel(wSparseList)
        for iCurv = 1:numel(wCurvList)
            for iSoft = 1:numel(wSoftLocList)
                rowId = rowId + 1;

                weights.wDI = 1.0;
                weights.wLoc = 0.0;
                weights.wSoftLoc = wSoftLocList(iSoft);
                weights.wRecon = 0.05;
                weights.wCurv = wCurvList(iCurv);
                weights.wSparse = wSparseList(iSparse);

                fprintf("Config %2d/%2d: wSoftLoc = %.2f, wCurv = %.2f, wSparse = %.2f\n", ...
                    rowId, nConfig, weights.wSoftLoc, weights.wCurv, weights.wSparse);

                [Ucfg, info] = computeObjectiveDIPODPlate( ...
                    trainSet, valSet, healthy, PhiH, Bscaled, targetRank, ...
                    candidateLambdaList, weights, objectiveSensorLayouts, evalOptions);

                fullMetrics = evaluateBasisFullProjectionPlate(Ucfg, eye(healthy.nDof), targetRank, ...
                    testSet, healthy, PhiH, evalOptions);
                sparseMetrics = evaluateBasisSparseSensorsPlate(Ucfg(:, 1:targetRank), focusSensorMatrix, ...
                    testSet, healthy, PhiH, focusNoise, evalOptions);

                rows(rowId).wSoftLoc = weights.wSoftLoc; %#ok<SAGROW>
                rows(rowId).wCurv = weights.wCurv;
                rows(rowId).wSparse = weights.wSparse;
                rows(rowId).targetRank = targetRank;
                rows(rowId).val_objective_score = info.bestScore(targetRank);
                rows(rowId).val_di_err = info.validationDIErr(targetRank);
                rows(rowId).val_patch_accuracy = info.validationLocAcc(targetRank);
                rows(rowId).val_peak_location_error_mean = info.validationPeakLocErrorMean(targetRank);
                rows(rowId).val_soft_location_error_mean = info.validationSoftLocErrorMean(targetRank);
                rows(rowId).val_recon_err = info.validationReconErr(targetRank);
                rows(rowId).val_curv_err = info.validationCurvErr(targetRank);
                rows(rowId).val_sparse_err = info.validationSparseErr(targetRank);

                rows(rowId).test_full_recon_err = fullMetrics.reconErrFull;
                rows(rowId).test_full_di_err = fullMetrics.diErrMean;
                rows(rowId).test_full_patch_accuracy = fullMetrics.locAccuracy;
                rows(rowId).test_full_peak_location_error_mean = fullMetrics.peakLocErrorMean;
                rows(rowId).test_full_soft_location_error_mean = fullMetrics.softLocErrorMean;

                rows(rowId).test_sparse_recon_err = sparseMetrics.reconErrFull;
                rows(rowId).test_sparse_di_err = sparseMetrics.diErrMean;
                rows(rowId).test_sparse_patch_accuracy = sparseMetrics.locAccuracy;
                rows(rowId).test_sparse_peak_location_error_mean = sparseMetrics.peakLocErrorMean;
                rows(rowId).test_sparse_soft_location_error_mean = sparseMetrics.softLocErrorMean;

                rows(rowId).full_di_improvement_vs_pod = ...
                    (podFull.diErrMean - fullMetrics.diErrMean) / (podFull.diErrMean + eps);
                rows(rowId).full_softloc_improvement_vs_pod = ...
                    (podFull.softLocErrorMean - fullMetrics.softLocErrorMean) / (podFull.softLocErrorMean + eps);
                rows(rowId).full_patch_accuracy_gain_vs_pod = ...
                    fullMetrics.locAccuracy - podFull.locAccuracy;

                rows(rowId).sparse_di_improvement_vs_pod = ...
                    (podSparse.diErrMean - sparseMetrics.diErrMean) / (podSparse.diErrMean + eps);
                rows(rowId).sparse_softloc_improvement_vs_pod = ...
                    (podSparse.softLocErrorMean - sparseMetrics.softLocErrorMean) / (podSparse.softLocErrorMean + eps);
                rows(rowId).sparse_patch_accuracy_gain_vs_pod = ...
                    sparseMetrics.locAccuracy - podSparse.locAccuracy;
            end
        end
    end

    summaryTable = struct2table(rows);

    %% 6. 计算综合评分，用于自动找“有效区间”
    combinedScore = buildCombinedScore(summaryTable);
    summaryTable.combined_score = combinedScore;

    summaryTable = sortrows(summaryTable, "combined_score", "ascend");
    writetable(summaryTable, summaryFile);
    writetable(summaryTable(1:min(12, height(summaryTable)), :), ...
        fullfile(outDir, "plate_weight_sensitivity_top12.csv"));

    topCount = max(ceil(0.20 * height(summaryTable)), 1);
    topRegion = summaryTable(1:topCount, :);

    %% 7. 保存 MAT
    save(resultMatFile, ...
        "params", "healthy", "PhiH", ...
        "trainSet", "valSet", "testSet", ...
        "targetRank", "focusSensorName", "focusNoise", ...
        "wSoftLocList", "wCurvList", "wSparseList", ...
        "podFull", "podSparse", "summaryTable", "topRegion");
end

if ~ismember("combined_score", string(summaryTable.Properties.VariableNames))
    summaryTable.combined_score = buildCombinedScore(summaryTable);
    summaryTable = sortrows(summaryTable, "combined_score", "ascend");
    writetable(summaryTable, summaryFile);
end

topCount = max(ceil(0.20 * height(summaryTable)), 1);
topRegion = summaryTable(1:topCount, :);
writetable(summaryTable(1:min(12, height(summaryTable)), :), ...
    fullfile(outDir, "plate_weight_sensitivity_top12.csv"));

%% 8. 画图
plotCombinedHeatmaps(summaryTable, wSoftLocList, wCurvList, wSparseList, ...
    "combined_score", "Combined score", ...
    fullfile(outDir, "plate_weight_sensitivity_combined_score.png"));

plotCombinedHeatmaps(summaryTable, wSoftLocList, wCurvList, wSparseList, ...
    "test_full_di_err", "Test full-field DI error", ...
    fullfile(outDir, "plate_weight_sensitivity_full_di.png"));

plotCombinedHeatmaps(summaryTable, wSoftLocList, wCurvList, wSparseList, ...
    "test_sparse_di_err", sprintf("Test sparse DI error (%s, %.0f%% noise)", ...
    focusSensorName, 100 * focusNoise), ...
    fullfile(outDir, "plate_weight_sensitivity_sparse_di.png"));

plotCombinedHeatmaps(summaryTable, wSoftLocList, wCurvList, wSparseList, ...
    "test_sparse_soft_location_error_mean", ...
    sprintf("Test sparse soft location error (%s, %.0f%% noise)", ...
    focusSensorName, 100 * focusNoise), ...
    fullfile(outDir, "plate_weight_sensitivity_sparse_softloc.png"));

plotTradeoff(summaryTable, ...
    fullfile(outDir, "plate_weight_sensitivity_tradeoff.png"));

%% 9. 输出文字总结
bestRow = summaryTable(1, :);
notesFile = fullfile(outDir, "plate_weight_sensitivity_notes.txt");
fid = fopen(notesFile, "w");
fprintf(fid, "Plate DI-POD weight sensitivity summary\n");
fprintf(fid, "======================================\n\n");
fprintf(fid, "Fixed settings:\n");
fprintf(fid, "  targetRank = %d\n", targetRank);
fprintf(fid, "  softLocPower = %g\n", evalOptions.softLocPower);
fprintf(fid, "  focus sensor layout = %s\n", focusSensorName);
fprintf(fid, "  focus noise = %.0f%%\n\n", 100 * focusNoise);

fprintf(fid, "Best config by combined score:\n");
fprintf(fid, "  wSoftLoc = %.3f\n", bestRow.wSoftLoc);
fprintf(fid, "  wCurv    = %.3f\n", bestRow.wCurv);
fprintf(fid, "  wSparse  = %.3f\n", bestRow.wSparse);
fprintf(fid, "  combined score = %.6f\n\n", bestRow.combined_score);

fprintf(fid, "Best config test metrics:\n");
fprintf(fid, "  full DI error                = %.6f\n", bestRow.test_full_di_err);
fprintf(fid, "  full soft location error     = %.6f\n", bestRow.test_full_soft_location_error_mean);
fprintf(fid, "  full patch accuracy          = %.6f\n", bestRow.test_full_patch_accuracy);
fprintf(fid, "  sparse DI error              = %.6f\n", bestRow.test_sparse_di_err);
fprintf(fid, "  sparse soft location error   = %.6f\n", bestRow.test_sparse_soft_location_error_mean);
fprintf(fid, "  sparse patch accuracy        = %.6f\n\n", bestRow.test_sparse_patch_accuracy);

fprintf(fid, "Improvement vs POD at targetRank = %d:\n", targetRank);
fprintf(fid, "  full DI improvement          = %.2f%%\n", 100 * bestRow.full_di_improvement_vs_pod);
fprintf(fid, "  full softLoc improvement     = %.2f%%\n", 100 * bestRow.full_softloc_improvement_vs_pod);
fprintf(fid, "  sparse DI improvement        = %.2f%%\n", 100 * bestRow.sparse_di_improvement_vs_pod);
fprintf(fid, "  sparse softLoc improvement   = %.2f%%\n\n", 100 * bestRow.sparse_softloc_improvement_vs_pod);

fprintf(fid, "Effective interval from top %.0f%% configs:\n", 100 * topCount / height(summaryTable));
fprintf(fid, "  wSoftLoc in [%.3f, %.3f]\n", min(topRegion.wSoftLoc), max(topRegion.wSoftLoc));
fprintf(fid, "  wCurv    in [%.3f, %.3f]\n", min(topRegion.wCurv), max(topRegion.wCurv));
fprintf(fid, "  wSparse  in [%.3f, %.3f]\n", min(topRegion.wSparse), max(topRegion.wSparse));
fclose(fid);

fprintf("\nWeight sensitivity results saved to:\n%s\n", outDir);
fprintf("建议先看：\n");
fprintf("1) plate_weight_sensitivity_top12.csv\n");
fprintf("2) plate_weight_sensitivity_combined_score.png\n");
fprintf("3) plate_weight_sensitivity_tradeoff.png\n");
fprintf("4) plate_weight_sensitivity_notes.txt\n");

function subset = subsetPlateCaseSet(fullSet, caseMask)
%SUBSETPLATECASESET 从完整板数据集中抽取指定工况。
caseIds = find(caseMask(:).');
nModes = fullSet.nModes;

cols = zeros(1, numel(caseIds) * nModes);
for i = 1:numel(caseIds)
    cols((i - 1) * nModes + (1:nModes)) = (caseIds(i) - 1) * nModes + (1:nModes);
end

subset = fullSet;
subset.Xfull = fullSet.Xfull(:, cols);
subset.Xdisp = fullSet.Xdisp(:, cols);
subset.PhiCaseTrue = fullSet.PhiCaseTrue(caseIds);
subset.damageIndicators = fullSet.damageIndicators(:, caseIds);
subset.damageMasks = fullSet.damageMasks(:, caseIds);
subset.caseSummary = fullSet.caseSummary(caseIds, :);
subset.caseSummary(:, 1) = (1:numel(caseIds)).';
subset.trueCenters = fullSet.trueCenters(caseIds, :);
subset.nCases = numel(caseIds);
end

function tf = matchesAny(values, targets, tol)
%MATCHESANY 判断一组数值是否匹配任意目标值。
tf = false(size(values));
for i = 1:numel(targets)
    tf = tf | abs(values - targets(i)) <= tol;
end
end

function tf = matchesAnyPosition(xVals, yVals, positionList, tol)
%MATCHESANYPOSITION 判断二维位置是否匹配任意目标坐标。
tf = false(size(xVals));
for i = 1:size(positionList, 1)
    tf = tf | (abs(xVals - positionList(i, 1)) <= tol & ...
        abs(yVals - positionList(i, 2)) <= tol);
end
end

function B = buildPlateCurvatureOperator(model)
%BUILDPLATECURVATUREOPERATOR 构造板单元中心曲率特征算子。
B = zeros(3 * model.nElem, model.nDof);

for e = 1:model.nElem
    dofs = model.elemDofs{e};
    nodes = model.elemConnectivity(e, :);
    coords = model.nodeCoords(nodes, :);
    Bb = plateCenterBendingMatrix(coords);
    rows = (3 * e - 2):(3 * e);
    B(rows, dofs) = Bb;
end
end

function Bb = plateCenterBendingMatrix(coords)
%PLATECENTERBENDINGMATRIX Q4 Mindlin 板单元中心点弯曲曲率矩阵。
[~, dNdx, dNdy] = shapeQ4AtPoint(0.0, 0.0, coords);

Bb = zeros(3, 12);
for iNode = 1:4
    cols = (iNode - 1) * 3 + (1:3);
    Bb(:, cols) = [ ...
        0,         dNdx(iNode), 0;
        0,         0,           dNdy(iNode);
        0,         dNdy(iNode), dNdx(iNode)];
end
end

function [N, dNdx, dNdy] = shapeQ4AtPoint(xi, eta, coords)
%SHAPEQ4ATPOINT Q4 双线性形函数与物理坐标导数。
N = 0.25 * [ ...
    (1 - xi) * (1 - eta), ...
    (1 + xi) * (1 - eta), ...
    (1 + xi) * (1 + eta), ...
    (1 - xi) * (1 + eta)];

dNdxi = 0.25 * [ ...
    -(1 - eta), ...
     (1 - eta), ...
     (1 + eta), ...
    -(1 + eta)];

dNdeta = 0.25 * [ ...
    -(1 - xi), ...
    -(1 + xi), ...
     (1 + xi), ...
     (1 - xi)];

J = [dNdxi; dNdeta] * coords;
gradN = J \ [dNdxi; dNdeta];
dNdx = gradN(1, :);
dNdy = gradN(2, :);
end

function Bscaled = scaleFeatureOperator(B, X)
%SCALEFEATUREOPERATOR 把特征算子输出缩放到和原始快照同量级。
featureNorm = norm(B * X, "fro");
stateNorm = norm(X, "fro");
if featureNorm > 0
    Bscaled = B * (stateNorm / featureNorm);
else
    Bscaled = B;
end
end

function U = computeWeightedPOD(X, W, maxRank)
%COMPUTEWEIGHTEDPOD 计算加权 POD 基。
R = chol(W);
Z = R * X;
[Uz, ~, ~] = svd(Z, "econ");
maxRank = min(maxRank, size(Uz, 2));
U = R \ Uz(:, 1:maxRank);
end

function [Uobj, info] = computeObjectiveDIPODPlate( ...
    trainSet, valSet, healthy, PhiH, Bscaled, maxRank, candidateLambdaList, weights, objectiveSensorLayouts, evalOptions)
%COMPUTEOBJECTIVEDIPODPLATE 目标函数驱动的二维板 DI-POD 贪婪选基。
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

Uobj = zeros(nDof, 0);

info.selectedCandidate = zeros(maxRank, 1);
info.bestScore = zeros(maxRank, 1);
info.validationDIErr = zeros(maxRank, 1);
info.validationLocAcc = zeros(maxRank, 1);
info.validationPeakLocErrorMean = zeros(maxRank, 1);
info.validationSoftLocErrorMean = zeros(maxRank, 1);
info.validationReconErr = zeros(maxRank, 1);
info.validationCurvErr = zeros(maxRank, 1);
info.validationSparseErr = zeros(maxRank, 1);

for k = 1:maxRank
    baseResponseModes = min(trainSet.nModes, maxRank);
    podRefMetrics = evaluateBasisFullProjectionPlate(Uresp, I, k, valSet, healthy, PhiH, evalOptions);
    podRefCurvErr = evaluateFeatureReconstructionError(Uresp(:, 1:k), valSet.Xfull, Bscaled);
    podRefSparseErr = evaluateSparseObjectiveErrorPlate(Uresp(:, 1:k), valSet, healthy, objectiveSensorLayouts);
    normRefs = makeObjectiveNormRefs(podRefMetrics, podRefCurvErr, podRefSparseErr);

    if k <= baseResponseModes
        Uobj = Uresp(:, 1:k);
        metrics = evaluateBasisFullProjectionPlate(Uobj, I, k, valSet, healthy, PhiH, evalOptions);
        curvErr = evaluateFeatureReconstructionError(Uobj, valSet.Xfull, Bscaled);
        sparseErr = evaluateSparseObjectiveErrorPlate(Uobj, valSet, healthy, objectiveSensorLayouts);

        info.selectedCandidate(k) = k;
        info.bestScore(k) = computeObjectiveScorePlate(metrics, curvErr, sparseErr, weights, normRefs);
        info.validationDIErr(k) = metrics.diErrMean;
        info.validationLocAcc(k) = metrics.locAccuracy;
        info.validationPeakLocErrorMean(k) = metrics.peakLocErrorMean;
        info.validationSoftLocErrorMean(k) = metrics.softLocErrorMean;
        info.validationReconErr(k) = metrics.reconErrFull;
        info.validationCurvErr(k) = curvErr;
        info.validationSparseErr(k) = sparseErr;
        continue;
    end

    reconLimit = max(1.5 * podRefMetrics.reconErrFull, podRefMetrics.reconErrFull + 1e-3);

    bestScore = inf;
    bestCandidate = NaN;
    bestBasis = [];
    bestMetrics = [];
    bestCurvErr = NaN;
    bestSparseErr = NaN;

    for ii = 1:numel(remaining)
        idx = remaining(ii);
        Utry = orthonormalizeColumns([Uobj, candidateBasis(:, idx)], 1e-12);
        if size(Utry, 2) < k
            continue;
        end

        metrics = evaluateBasisFullProjectionPlate(Utry, I, k, valSet, healthy, PhiH, evalOptions);
        curvErr = evaluateFeatureReconstructionError(Utry, valSet.Xfull, Bscaled);
        sparseErr = evaluateSparseObjectiveErrorPlate(Utry, valSet, healthy, objectiveSensorLayouts);
        score = computeObjectiveScorePlate(metrics, curvErr, sparseErr, weights, normRefs);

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
            bestSparseErr = sparseErr;
        end
    end

    if isempty(bestBasis)
        error("二维板 DI-POD 选基失败：第 %d 阶没有可用候选基。", k);
    end

    Uobj = bestBasis;
    remaining(remaining == bestCandidate) = [];

    info.selectedCandidate(k) = bestCandidate;
    info.bestScore(k) = bestScore;
    info.validationDIErr(k) = bestMetrics.diErrMean;
    info.validationLocAcc(k) = bestMetrics.locAccuracy;
    info.validationPeakLocErrorMean(k) = bestMetrics.peakLocErrorMean;
    info.validationSoftLocErrorMean(k) = bestMetrics.softLocErrorMean;
    info.validationReconErr(k) = bestMetrics.reconErrFull;
    info.validationCurvErr(k) = bestCurvErr;
    info.validationSparseErr(k) = bestSparseErr;
end
end

function refs = makeObjectiveNormRefs(podMetrics, podCurvErr, podSparseErr)
%MAKEOBJECTIVENORMREFS 用同阶 POD 验证集结果作为目标函数归一化基准。
refs.diErrMean = podMetrics.diErrMean;
refs.locPenalty = 1 - podMetrics.locAccuracy + podMetrics.peakLocErrorMean;
refs.softLocErrorMean = podMetrics.softLocErrorMean;
refs.reconErrFull = podMetrics.reconErrFull;
refs.curvErr = podCurvErr;
refs.sparseErr = podSparseErr;
end

function score = computeObjectiveScorePlate(metrics, curvErr, sparseErr, weights, refs)
%COMPUTEOBJECTIVESCOREPLATE 计算相对 POD 基线归一化后的二维板 DI-POD 目标。
locPenalty = 1 - metrics.locAccuracy + metrics.peakLocErrorMean;
score = weights.wDI * normalizeByReference(metrics.diErrMean, refs.diErrMean) ...
    + weights.wLoc * normalizeByReference(locPenalty, refs.locPenalty) ...
    + weights.wSoftLoc * normalizeByReference(metrics.softLocErrorMean, refs.softLocErrorMean) ...
    + weights.wRecon * normalizeByReference(metrics.reconErrFull, refs.reconErrFull) ...
    + weights.wCurv * normalizeByReference(curvErr, refs.curvErr) ...
    + weights.wSparse * normalizeByReference(sparseErr, refs.sparseErr);
end

function value = normalizeByReference(metricValue, referenceValue)
%NORMALIZEBYREFERENCE 将目标项变成“相对同阶 POD”的无量纲量。
value = metricValue / max(abs(referenceValue), 1e-12);
end

function Xdelta = buildDamageDeltaMatrix(setData, PhiH)
%BUILDDAMAGEDELTAMATRIX 构造损伤诱导模态扰动快照。
nModes = setData.nModes;
Xdelta = zeros(size(setData.Xfull));

for caseId = 1:setData.nCases
    cols = (caseId - 1) * nModes + (1:nModes);
    Xdelta(:, cols) = setData.PhiCaseTrue{caseId} - PhiH(:, 1:nModes);
end
end

function Xnorm = normalizeSnapshotColumns(X, targetNorm)
%NORMALIZESNAPSHOTCOLUMNS 按列归一化再缩放到统一范数。
Xnorm = zeros(size(X));
colNorms = vecnorm(X, 2, 1);
for j = 1:size(X, 2)
    if colNorms(j) > 1e-14
        Xnorm(:, j) = X(:, j) / colNorms(j) * targetNorm;
    end
end
end

function Q = orthonormalizeColumns(A, tol)
%ORTHONORMALIZECOLUMNS 按列正交化并剔除线性相关列。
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
%EVALUATEFEATURERECONSTRUCTIONERROR 计算二维板曲率特征重构误差。
Xhat = Ur * (Ur' * X);
curvErr = norm(Bscaled * (X - Xhat), "fro") / (norm(Bscaled * X, "fro") + eps);
end

function sparseErr = evaluateSparseObjectiveErrorPlate(Ur, setData, healthy, objectiveSensorLayouts)
%EVALUATESPARSEOBJECTIVEERRORPLATE 计算目标函数中的稀疏传感器重构误差。
errs = zeros(numel(objectiveSensorLayouts), 1);
for i = 1:numel(objectiveSensorLayouts)
    C = buildPlateDisplacementSensorMatrix(healthy, objectiveSensorLayouts{i});
    errs(i) = sparseReconstructionErrorOnly(Ur, C, setData);
end
sparseErr = mean(errs);
end

function err = sparseReconstructionErrorOnly(Ur, C, setData)
%SPARSERECONSTRUCTIONERRORONLY 稀疏传感器下的全场重构误差。
Xhat = zeros(size(setData.Xfull));
A = C * Ur;
reg = 1e-8 * trace(A' * A) / max(size(A, 2), 1);
if reg <= 0
    reg = 1e-10;
end

for col = 1:size(setData.Xfull, 2)
    y = C * setData.Xfull(:, col);
    coeff = (A' * A + reg * eye(size(A, 2))) \ (A' * y);
    Xhat(:, col) = Ur * coeff;
end

err = norm(setData.Xfull - Xhat, "fro") / (norm(setData.Xfull, "fro") + eps);
end

function metrics = evaluateBasisFullProjectionPlate(U, W, r, setData, healthy, PhiH, evalOptions)
%EVALUATEBASISFULLPROJECTIONPLATE 全场投影评估。
Ur = U(:, 1:r);
Xhat = Ur * (Ur' * W * setData.Xfull);

metrics.reconErrFull = norm(setData.Xfull - Xhat, "fro") / (norm(setData.Xfull, "fro") + eps);
metrics.reconErrDisp = norm(setData.Xdisp - Xhat(setData.wDofs, :), "fro") / (norm(setData.Xdisp, "fro") + eps);

[metrics.diErrMean, metrics.diErrMax, metrics.locAccuracy, ...
    metrics.peakLocErrorMean, metrics.softLocErrorMean] = ...
    evaluatePlateDamageIndicatorFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions);
end

function metrics = evaluateBasisSparseSensorsPlate(Ur, C, setData, healthy, PhiH, noiseLevel, evalOptions)
%EVALUATEBASISSPARSESENSORSPLATE 稀疏传感器重构评估。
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
%EVALUATEPLATEDAMAGEINDICATORFROMSNAPSHOTS 根据重构模态计算二维板 SHM 指标。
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
%SOFTDAMAGELOCATION2D 根据二维 DI 热图计算连续损伤位置。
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
%BUILDPLATEDISPLACEMENTSENSORMATRIX 构造板挠度传感器选取矩阵。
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

function score = buildCombinedScore(T)
%BUILDCOMBINEDSCORE 构造自动排序用的综合分数。
%
% 分数越小越好。
% 主要关注：
%   - 全场 DI
%   - 全场 soft 定位
%   - 稀疏 DI
%   - 稀疏 soft 定位
%   - patch accuracy 作为辅助项
metrics = [ ...
    T.test_full_di_err, ...
    T.test_full_soft_location_error_mean, ...
    1 - T.test_full_patch_accuracy, ...
    T.test_sparse_di_err, ...
    T.test_sparse_soft_location_error_mean, ...
    1 - T.test_sparse_patch_accuracy];

normMetrics = zeros(size(metrics));
for i = 1:size(metrics, 2)
    col = metrics(:, i);
    cmin = min(col);
    cmax = max(col);
    if abs(cmax - cmin) <= eps
        normMetrics(:, i) = zeros(size(col));
    else
        normMetrics(:, i) = (col - cmin) / (cmax - cmin);
    end
end

weights = [0.28, 0.18, 0.08, 0.24, 0.16, 0.06];
score = normMetrics * weights(:);
end

function plotCombinedHeatmaps(T, wSoftLocList, wCurvList, wSparseList, fieldName, titleText, filePath)
%PLOTCOMBINEDHEATMAPS 对每个 wSparse 画一张 wSoftLoc-wCurv 热图。
nSparse = numel(wSparseList);
nCol = 2;
nRow = ceil(nSparse / nCol);
fig = figure("Color", "w", "Name", titleText, ...
    "Position", [100, 100, 1200, 700]);

for iSparse = 1:nSparse
    subplot(nRow, nCol, iSparse);
    M = nan(numel(wCurvList), numel(wSoftLocList));
    for iCurv = 1:numel(wCurvList)
        for iSoft = 1:numel(wSoftLocList)
            mask = abs(T.wSparse - wSparseList(iSparse)) <= 1e-12 & ...
                abs(T.wCurv - wCurvList(iCurv)) <= 1e-12 & ...
                abs(T.wSoftLoc - wSoftLocList(iSoft)) <= 1e-12;
            if any(mask)
                M(iCurv, iSoft) = T{find(mask, 1), fieldName};
            end
        end
    end

    imagesc(wSoftLocList, wCurvList, M);
    set(gca, "YDir", "normal");
    xlabel("wSoftLoc");
    ylabel("wCurv");
    title(sprintf("wSparse = %.2f", wSparseList(iSparse)));
    colorbar;

    for iCurv = 1:numel(wCurvList)
        for iSoft = 1:numel(wSoftLocList)
            if ~isnan(M(iCurv, iSoft))
                text(wSoftLocList(iSoft), wCurvList(iCurv), ...
                    sprintf("%.3f", M(iCurv, iSoft)), ...
                    "HorizontalAlignment", "center", ...
                    "Color", "k", "FontSize", 9);
            end
        end
    end
end

sgtitle(titleText);
saveas(fig, filePath);
end

function plotTradeoff(T, filePath)
%PLOTTRADEOFF 画 DI 与 soft 定位之间的 trade-off。
fig = figure("Color", "w", "Name", "Plate weight sensitivity tradeoff");
hold on;
groupValues = unique(T.wSparse);
colors = lines(numel(groupValues));
for i = 1:numel(groupValues)
    mask = abs(T.wSparse - groupValues(i)) <= 1e-12;
    scatter(T.test_sparse_di_err(mask), T.test_sparse_soft_location_error_mean(mask), ...
        50, colors(i, :), "filled", "DisplayName", sprintf("wSparse = %.2f", groupValues(i)));
end
grid on;
xlabel("Sparse DI error");
ylabel("Sparse soft location error");
title("Weight sensitivity trade-off on sparse sensing");
legend("Location", "best");
saveas(fig, filePath);
end
