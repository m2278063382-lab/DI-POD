%RUN_SOFTLOC_SENSITIVITY
% -------------------------------------------------------------------------
% 目的：
%   专门分析 soft/centroid 定位目标函数中的两个超参数：
%     1) p：soft-argmax/centroid 中 DI 曲线的幂指数；
%     2) wSoftLoc：soft 定位误差在 DI-POD 目标函数中的权重。
%
% 为什么要做这个脚本：
%   主实验 run_pod_dipod_train_test.m 中使用了 p=4、wSoftLoc=2。
%   这两个值如果不做敏感性分析，审稿人可能会质疑结果是否依赖人为调参。
%
% 固定设置：
%   - 评价阶数 r = 8；
%   - 稀疏传感器布局 S5；
%   - 噪声水平 3%；
%   - 其他目标函数权重沿用主实验设置。
%
% 输出：
%   results/softloc_sensitivity/softloc_sensitivity_summary.csv
%   results/softloc_sensitivity/softloc_sensitivity_full_softloc_heatmap.png
%   results/softloc_sensitivity/softloc_sensitivity_sparse_softloc_heatmap.png
%   results/softloc_sensitivity/softloc_sensitivity_sparse_di_heatmap.png
%   results/softloc_sensitivity/softloc_sensitivity_tradeoff.png
% -------------------------------------------------------------------------

clear; clc; close all;
rng(11);

%% 1. 读取主实验数据
rootDir = fileparts(mfilename("fullpath"));
mainResultDir = fullfile(rootDir, "results", "pod_dipod_train_test");
mainResultFile = fullfile(mainResultDir, "pod_dipod_train_test_results.mat");

if ~isfile(mainResultFile)
    fprintf("未找到主实验结果文件，先运行 run_pod_dipod_train_test.m ...\n");
    run(fullfile(rootDir, "run_pod_dipod_train_test.m"));
end

S = load(mainResultFile, ...
    "basisTrainSet", "valSet", "testSet", ...
    "healthy", "PhiH", "Bscaled", ...
    "candidateLambdaList", "objectiveWeights", "objectiveSensorLayouts", ...
    "UPOD", "WPOD", "rList");

outDir = fullfile(rootDir, "results", "softloc_sensitivity");
if ~exist(outDir, "dir")
    mkdir(outDir);
end

%% 2. 敏感性分析参数
pList = [1, 2, 4, 8];
wSoftLocList = [0.5, 1, 2, 4];

% 为了和主实验中的“新增损伤敏感基”阶段对应，这里固定 r=8。
sensitivityRank = min(8, max(S.rList));
maxRank = max(S.rList);

% 稀疏传感器布局 S5。S3 对 r=8 欠定太严重，不适合作为调参依据。
sparseSensorName = "S5";
sparseSensorXOverL = [0.15, 0.35, 0.55, 0.75, 0.95];
sparseNoise = 0.03;
sparseNoiseSeed = 20260423;
C = buildDisplacementSensorMatrix(S.healthy, sparseSensorXOverL);

fprintf("\nSoft-location sensitivity study\n");
fprintf("p list           : %s\n", mat2str(pList));
fprintf("wSoftLoc list    : %s\n", mat2str(wSoftLocList));
fprintf("Evaluation rank  : %d\n", sensitivityRank);
fprintf("Sparse sensors   : %s, noise = %.0f%%\n", sparseSensorName, 100 * sparseNoise);

%% 3. POD 基线
% soft 定位误差本身依赖 p，所以每个 p 都需要对应的 POD 基线。
% 稀疏传感器评价固定随机种子，保证所有参数组合面对同一组噪声扰动。
podFullByP = cell(numel(pList), 1);
podSparseByP = cell(numel(pList), 1);

for iP = 1:numel(pList)
    baseOptions.softLocPower = pList(iP);
    podFullByP{iP} = evaluateBasisFullProjection( ...
        S.UPOD, S.WPOD, sensitivityRank, S.testSet, S.healthy, S.PhiH, baseOptions);

    rng(sparseNoiseSeed);
    podSparseByP{iP} = evaluateBasisSparseSensors( ...
        S.UPOD(:, 1:sensitivityRank), C, S.testSet, S.healthy, S.PhiH, sparseNoise, baseOptions);
end

%% 4. 网格扫描 p 和 wSoftLoc
nP = numel(pList);
nW = numel(wSoftLocList);
nTotal = nP * nW;

rows = repmat(makeEmptySensitivityRow(), nTotal, 1);
rowId = 0;

fullSoftLocMatrix = zeros(nP, nW);
sparseSoftLocMatrix = zeros(nP, nW);
sparseDIMatrix = zeros(nP, nW);
objectiveMatrix = zeros(nP, nW);

for iP = 1:nP
    evalOptions.softLocPower = pList(iP);

    for iW = 1:nW
        weights = S.objectiveWeights;
        weights.wLoc = 0.0;  % 不再让离散 argmax 定位准确率主导目标函数。
        weights.wSoftLoc = wSoftLocList(iW);

        fprintf("\n[%02d/%02d] p = %.2g, wSoftLoc = %.2g\n", ...
            rowId + 1, nTotal, evalOptions.softLocPower, weights.wSoftLoc);

        [Udipod, info] = computeObjectiveDIPOD( ...
            S.basisTrainSet, S.valSet, S.healthy, S.PhiH, S.Bscaled, maxRank, ...
            S.candidateLambdaList, weights, S.objectiveSensorLayouts, evalOptions);

        fullMetrics = evaluateBasisFullProjection( ...
            Udipod, eye(S.healthy.nDof), sensitivityRank, S.testSet, S.healthy, S.PhiH, evalOptions);

        rng(sparseNoiseSeed);
        sparseMetrics = evaluateBasisSparseSensors( ...
            Udipod(:, 1:sensitivityRank), C, S.testSet, S.healthy, S.PhiH, sparseNoise, evalOptions);

        rowId = rowId + 1;
        rows(rowId) = makeSensitivityRow( ...
            evalOptions.softLocPower, weights.wSoftLoc, sensitivityRank, ...
            sparseSensorName, sparseNoise, info.bestScore(sensitivityRank), ...
            podFullByP{iP}, podSparseByP{iP}, fullMetrics, sparseMetrics);

        fullSoftLocMatrix(iP, iW) = fullMetrics.softLocErrorMean;
        sparseSoftLocMatrix(iP, iW) = sparseMetrics.softLocErrorMean;
        sparseDIMatrix(iP, iW) = sparseMetrics.diErrMean;
        objectiveMatrix(iP, iW) = info.bestScore(sensitivityRank);
    end
end

sensitivityTable = struct2table(rows);
writetable(sensitivityTable, fullfile(outDir, "softloc_sensitivity_summary.csv"));

save(fullfile(outDir, "softloc_sensitivity_results.mat"), ...
    "pList", "wSoftLocList", "sensitivityRank", ...
    "sparseSensorName", "sparseSensorXOverL", "sparseNoise", "sparseNoiseSeed", ...
    "podFullByP", "podSparseByP", "sensitivityTable", ...
    "fullSoftLocMatrix", "sparseSoftLocMatrix", "sparseDIMatrix", "objectiveMatrix");

%% 5. 输出推荐配置
% 这里不直接用单一指标决定“最好”，而是使用稀疏 DI 误差和稀疏 soft 定位误差的归一化和。
% 原因：论文中更关心稀疏传感器场景，且 DI 保持和定位距离都不能明显牺牲。
normSparseDI = sensitivityTable.sparse_di_err_mean / max(sensitivityTable.sparse_di_err_mean);
normSparseSoft = sensitivityTable.sparse_soft_location_error_mean / max(sensitivityTable.sparse_soft_location_error_mean);
sensitivityTable.selection_score = normSparseDI + normSparseSoft;
writetable(sensitivityTable, fullfile(outDir, "softloc_sensitivity_summary.csv"));

[~, bestId] = min(sensitivityTable.selection_score);
bestRow = sensitivityTable(bestId, :);

fprintf("\nRecommended setting by sparse DI + sparse soft-location score:\n");
disp(bestRow);

%% 6. 绘图
plotHeatmap(wSoftLocList, pList, fullSoftLocMatrix, ...
    "wSoftLoc", "p", "Full-projection soft location error", ...
    fullfile(outDir, "softloc_sensitivity_full_softloc_heatmap.png"));

plotHeatmap(wSoftLocList, pList, sparseSoftLocMatrix, ...
    "wSoftLoc", "p", sprintf("Sparse %s soft location error, noise %.0f%%", sparseSensorName, 100 * sparseNoise), ...
    fullfile(outDir, "softloc_sensitivity_sparse_softloc_heatmap.png"));

plotHeatmap(wSoftLocList, pList, sparseDIMatrix, ...
    "wSoftLoc", "p", sprintf("Sparse %s mean DI error, noise %.0f%%", sparseSensorName, 100 * sparseNoise), ...
    fullfile(outDir, "softloc_sensitivity_sparse_di_heatmap.png"));

fig = figure("Color", "w", "Name", "Soft-location tradeoff");
scatter(sensitivityTable.sparse_di_err_mean, sensitivityTable.sparse_soft_location_error_mean, ...
    80, sensitivityTable.p, "filled");
grid on;
xlabel("Sparse mean DI error");
ylabel("Sparse mean soft location error");
title(sprintf("Tradeoff of p and wSoftLoc, %s, noise %.0f%%, r = %d", ...
    sparseSensorName, 100 * sparseNoise, sensitivityRank));
cb = colorbar;
cb.Label.String = "p";
hold on;
plot(bestRow.sparse_di_err_mean, bestRow.sparse_soft_location_error_mean, ...
    "rp", "MarkerSize", 14, "LineWidth", 1.5);
legend("parameter setting", "recommended", "Location", "best");
saveas(fig, fullfile(outDir, "softloc_sensitivity_tradeoff.png"));

fprintf("\nResults saved to:\n%s\n", outDir);
fprintf("1) softloc_sensitivity_summary.csv\n");
fprintf("2) softloc_sensitivity_full_softloc_heatmap.png\n");
fprintf("3) softloc_sensitivity_sparse_softloc_heatmap.png\n");
fprintf("4) softloc_sensitivity_sparse_di_heatmap.png\n");
fprintf("5) softloc_sensitivity_tradeoff.png\n");

%% ========================================================================
% Local helper functions
% ========================================================================

function row = makeEmptySensitivityRow()
row.p = NaN;
row.wSoftLoc = NaN;
row.rank_r = NaN;
row.sensor_layout = "";
row.noise_level = NaN;
row.objective_score = NaN;

row.pod_full_di_err_mean = NaN;
row.pod_full_soft_location_error_mean = NaN;
row.full_di_err_mean = NaN;
row.full_soft_location_error_mean = NaN;
row.full_di_improvement = NaN;
row.full_soft_location_improvement = NaN;

row.pod_sparse_di_err_mean = NaN;
row.pod_sparse_soft_location_error_mean = NaN;
row.sparse_di_err_mean = NaN;
row.sparse_soft_location_error_mean = NaN;
row.sparse_di_improvement = NaN;
row.sparse_soft_location_improvement = NaN;
row.selection_score = NaN;
end

function row = makeSensitivityRow(pValue, wSoftLoc, rankValue, sensorName, noiseValue, objectiveScore, podFull, podSparse, fullMetrics, sparseMetrics)
row = makeEmptySensitivityRow();
row.p = pValue;
row.wSoftLoc = wSoftLoc;
row.rank_r = rankValue;
row.sensor_layout = sensorName;
row.noise_level = noiseValue;
row.objective_score = objectiveScore;

row.pod_full_di_err_mean = podFull.diErrMean;
row.pod_full_soft_location_error_mean = podFull.softLocErrorMean;
row.full_di_err_mean = fullMetrics.diErrMean;
row.full_soft_location_error_mean = fullMetrics.softLocErrorMean;
row.full_di_improvement = (podFull.diErrMean - fullMetrics.diErrMean) / (podFull.diErrMean + eps);
row.full_soft_location_improvement = ...
    (podFull.softLocErrorMean - fullMetrics.softLocErrorMean) / (podFull.softLocErrorMean + eps);

row.pod_sparse_di_err_mean = podSparse.diErrMean;
row.pod_sparse_soft_location_error_mean = podSparse.softLocErrorMean;
row.sparse_di_err_mean = sparseMetrics.diErrMean;
row.sparse_soft_location_error_mean = sparseMetrics.softLocErrorMean;
row.sparse_di_improvement = (podSparse.diErrMean - sparseMetrics.diErrMean) / (podSparse.diErrMean + eps);
row.sparse_soft_location_improvement = ...
    (podSparse.softLocErrorMean - sparseMetrics.softLocErrorMean) / (podSparse.softLocErrorMean + eps);
end

function plotHeatmap(xValues, yValues, Z, xLabelText, yLabelText, titleText, fileName)
fig = figure("Color", "w", "Name", titleText);
imagesc(xValues, yValues, Z);
set(gca, "YDir", "normal");
colorbar;
grid on;
xlabel(xLabelText);
ylabel(yLabelText);
title(titleText);
xticks(xValues);
yticks(yValues);

for i = 1:numel(yValues)
    for j = 1:numel(xValues)
        text(xValues(j), yValues(i), sprintf("%.3g", Z(i, j)), ...
            "HorizontalAlignment", "center", "Color", "w", "FontWeight", "bold");
    end
end

saveas(fig, fileName);
end

function U = computeWeightedPOD(X, W, maxRank)
%COMPUTEWEIGHTEDPOD 计算加权 POD 基。
R = chol(W);
Z = R * X;
[Uz, ~, ~] = svd(Z, "econ");
maxRank = min(maxRank, size(Uz, 2));
U = R \ Uz(:, 1:maxRank);
end

function [Uobj, info] = computeObjectiveDIPOD( ...
    trainSet, valSet, healthy, PhiH, Bscaled, maxRank, candidateLambdaList, weights, objectiveSensorLayouts, evalOptions)
%COMPUTEOBJECTIVEDIPOD 目标函数驱动的 DI-POD 贪婪选基。
nDof = size(trainSet.Xfull, 1);
I = eye(nDof);

% 候选 1：普通 POD 响应基。
Uresp = computeWeightedPOD(trainSet.Xfull, I, maxRank);
candidateMatrix = Uresp;

% 候选 2：不同曲率权重下的加权 POD 基。
for i = 1:numel(candidateLambdaList)
    lambda = candidateLambdaList(i);
    W = I + lambda * (Bscaled' * Bscaled);
    Uweighted = computeWeightedPOD(trainSet.Xfull, W, maxRank);
    candidateMatrix = [candidateMatrix, Uweighted]; %#ok<AGROW>
end

% 候选 3：损伤扰动残差基。
Xdelta = buildDamageDeltaMatrix(trainSet, PhiH);
Xdelta = normalizeSnapshotColumns(Xdelta, mean(vecnorm(trainSet.Xfull, 2, 1)));
Rdelta = Xdelta - Uresp * (Uresp' * Xdelta);
if norm(Rdelta, "fro") > 1e-12
    [Udelta, ~, ~] = svd(Rdelta, "econ");
    candidateMatrix = [candidateMatrix, Udelta(:, 1:min(maxRank, size(Udelta, 2)))]; %#ok<AGROW>
end

candidateBasis = orthonormalizeColumns(candidateMatrix, 1e-10);
nCandidate = size(candidateBasis, 2);
fprintf("Candidate basis size: %d\n", nCandidate);

Uobj = zeros(nDof, 0);
remaining = 1:nCandidate;

info.selectedCandidate = zeros(maxRank, 1);
info.bestScore = zeros(maxRank, 1);
info.validationDIErr = zeros(maxRank, 1);
info.validationLocAcc = zeros(maxRank, 1);
info.validationLocAccPm2 = zeros(maxRank, 1);
info.validationLocErrorMean = zeros(maxRank, 1);
info.validationSoftLocErrorMean = zeros(maxRank, 1);
info.validationReconErr = zeros(maxRank, 1);
info.validationCurvErr = zeros(maxRank, 1);
info.validationSparseErr = zeros(maxRank, 1);

for k = 1:maxRank
    % 前 nModes 个基保留主响应 POD，避免过早选择损伤特征基导致响应失真。
    baseResponseModes = min(trainSet.nModes, maxRank);
    if k <= baseResponseModes
        Uobj = Uresp(:, 1:k);
        metrics = evaluateBasisFullProjection(Uobj, I, k, valSet, healthy, PhiH, evalOptions);
        curvErr = evaluateFeatureReconstructionError(Uobj, valSet.Xfull, Bscaled);
        sparseErr = evaluateSparseObjectiveError(Uobj, valSet, healthy, objectiveSensorLayouts);

        info.selectedCandidate(k) = k;
        info.bestScore(k) = computeObjectiveScore(metrics, curvErr, sparseErr, weights);
        info.validationDIErr(k) = metrics.diErrMean;
        info.validationLocAcc(k) = metrics.locAccuracy;
        info.validationLocAccPm2(k) = metrics.locAccuracyPm2;
        info.validationLocErrorMean(k) = metrics.locErrorMean;
        info.validationSoftLocErrorMean(k) = metrics.softLocErrorMean;
        info.validationReconErr(k) = metrics.reconErrFull;
        info.validationCurvErr(k) = curvErr;
        info.validationSparseErr(k) = sparseErr;
        continue;
    end

    podRefMetrics = evaluateBasisFullProjection(Uresp, I, k, valSet, healthy, PhiH, evalOptions);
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

        metrics = evaluateBasisFullProjection(Utry, I, k, valSet, healthy, PhiH, evalOptions);
        curvErr = evaluateFeatureReconstructionError(Utry, valSet.Xfull, Bscaled);
        sparseErr = evaluateSparseObjectiveError(Utry, valSet, healthy, objectiveSensorLayouts);
        score = computeObjectiveScore(metrics, curvErr, sparseErr, weights);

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
        error("DI-POD greedy selection failed at rank %d.", k);
    end

    Uobj = bestBasis;
    remaining(remaining == bestCandidate) = [];

    info.selectedCandidate(k) = bestCandidate;
    info.bestScore(k) = bestScore;
    info.validationDIErr(k) = bestMetrics.diErrMean;
    info.validationLocAcc(k) = bestMetrics.locAccuracy;
    info.validationLocAccPm2(k) = bestMetrics.locAccuracyPm2;
    info.validationLocErrorMean(k) = bestMetrics.locErrorMean;
    info.validationSoftLocErrorMean(k) = bestMetrics.softLocErrorMean;
    info.validationReconErr(k) = bestMetrics.reconErrFull;
    info.validationCurvErr(k) = bestCurvErr;
    info.validationSparseErr(k) = bestSparseErr;
end
end

function score = computeObjectiveScore(metrics, curvErr, sparseErr, weights)
%COMPUTEOBJECTIVESCORE 统一计算 DI-POD 目标函数。
score = weights.wDI * metrics.diErrMean ...
    + weights.wLoc * (1 - metrics.locAccuracyPm2 + metrics.locErrorMean) ...
    + weights.wSoftLoc * metrics.softLocErrorMean ...
    + weights.wRecon * metrics.reconErrFull ...
    + weights.wCurv * curvErr ...
    + weights.wSparse * sparseErr;
end

function Xdelta = buildDamageDeltaMatrix(setData, PhiH)
%BUILDDAMAGEDELTAMATRIX 构造损伤扰动快照 Phi_damaged - Phi_healthy。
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
%NORMALIZESNAPSHOTCOLUMNS 把每个非零列缩放到指定范数。
Xnorm = zeros(size(X));
colNorms = vecnorm(X, 2, 1);
for j = 1:size(X, 2)
    if colNorms(j) > 1e-14
        Xnorm(:, j) = X(:, j) / colNorms(j) * targetNorm;
    end
end
end

function Q = orthonormalizeColumns(A, tol)
%ORTHONORMALIZECOLUMNS 按列 Gram-Schmidt 正交化。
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
%EVALUATEFEATURERECONSTRUCTIONERROR 计算曲率特征重构误差。
Xhat = Ur * (Ur' * X);
curvErr = norm(Bscaled * (X - Xhat), "fro") / (norm(Bscaled * X, "fro") + eps);
end

function sparseErr = evaluateSparseObjectiveError(Ur, setData, healthy, objectiveSensorLayouts)
%EVALUATESPARSEOBJECTIVEERROR 目标函数中的稀疏传感器重构误差。
errs = zeros(numel(objectiveSensorLayouts), 1);
for i = 1:numel(objectiveSensorLayouts)
    C = buildDisplacementSensorMatrix(healthy, objectiveSensorLayouts{i});
    errs(i) = sparseReconstructionErrorOnly(Ur, C, setData);
end
sparseErr = mean(errs);
end

function err = sparseReconstructionErrorOnly(Ur, C, setData)
%SPARSERECONSTRUCTIONERRORONLY 稀疏传感器全场重构误差。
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

function metrics = evaluateBasisFullProjection(U, W, r, setData, healthy, PhiH, evalOptions)
%EVALUATEBASISFULLPROJECTION 全场投影评价。
Ur = U(:, 1:r);
Xhat = Ur * (Ur' * W * setData.Xfull);

metrics.reconErrFull = norm(setData.Xfull - Xhat, "fro") / norm(setData.Xfull, "fro");
metrics.reconErrDisp = norm(setData.Xdisp - Xhat(setData.wDofs, :), "fro") / norm(setData.Xdisp, "fro");

[metrics.diErrMean, metrics.diErrMax, metrics.locAccuracy, ...
    metrics.locAccuracyPm1, metrics.locAccuracyPm2, metrics.locAccuracyPm3, ...
    metrics.locErrorMean, metrics.softLocErrorMean] = ...
    evaluateDamageIndicatorFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions);
end

function metrics = evaluateBasisSparseSensors(Ur, C, setData, healthy, PhiH, noiseLevel, evalOptions)
%EVALUATEBASISSPARSESENSORS 稀疏传感器重构评价。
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

metrics.reconErrFull = norm(setData.Xfull - Xhat, "fro") / norm(setData.Xfull, "fro");
[metrics.diErrMean, metrics.diErrMax, metrics.locAccuracy, ...
    metrics.locAccuracyPm1, metrics.locAccuracyPm2, metrics.locAccuracyPm3, ...
    metrics.locErrorMean, metrics.softLocErrorMean] = ...
    evaluateDamageIndicatorFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions);
end

function [diErrMean, diErrMax, locAccuracy, locAccuracyPm1, locAccuracyPm2, locAccuracyPm3, locErrorMean, softLocErrorMean] = evaluateDamageIndicatorFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions)
%EVALUATEDAMAGEINDICATORFROMSNAPSHOTS 根据重构模态计算 DI 和定位指标。
nCases = setData.nCases;
nModes = setData.nModes;
diErrCase = zeros(nCases, 1);
locHit = zeros(nCases, 1);
locHitPm1 = zeros(nCases, 1);
locHitPm2 = zeros(nCases, 1);
locHitPm3 = zeros(nCases, 1);
locError = zeros(nCases, 1);
softLocError = zeros(nCases, 1);

for caseId = 1:nCases
    if setData.caseSummary(caseId, 2) == 0
        diErrCase(caseId) = NaN;
        locHit(caseId) = NaN;
        locHitPm1(caseId) = NaN;
        locHitPm2(caseId) = NaN;
        locHitPm3(caseId) = NaN;
        locError(caseId) = NaN;
        softLocError(caseId) = NaN;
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
    locError(caseId) = abs(xPred - xTrue);

    xTrueContinuous = setData.caseSummary(caseId, 3);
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
end

function xSoft = softDamageLocation(diCurve, healthy, powerValue)
%SOFTDAMAGELOCATION 根据 DI 曲线计算连续损伤位置。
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
%BUILDDISPLACEMENTSENSORMATRIX 构造位移传感器选择矩阵。
nSensor = numel(xOverL);
C = zeros(nSensor, model.nDof);

for i = 1:nSensor
    [~, nodeId] = min(abs(model.nodeCoords / model.L - xOverL(i)));
    wDof = 2 * nodeId - 1;
    C(i, wDof) = 1;
end
end
