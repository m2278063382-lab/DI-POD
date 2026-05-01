%RUN_PLATE_POD_DIPOD_TRAIN_TEST
% -------------------------------------------------------------------------
% 这个脚本把矩形薄板算例正式接到 “POD vs DI-POD” 主线里。
%
% 目标：
%   1) Reuse the stiffened-panel POD baseline setData;
%   2) 将二维损伤工况划分为 train / validation / test；
%   3) 用训练集构造普通 POD 基线；
%   4) 用 “曲率特征 + 损伤诱导残差 + 稀疏传感器可重构性 +
%      二维 soft/centroid 连续定位误差” 驱动 DI-POD 选基；
%   5) 在测试集上比较 POD 和 DI-POD 的：
%        - 重构误差
%        - DI 误差
%        - patch 内定位准确率
%        - 峰值定位距离误差
%        - 二维 soft/centroid 定位误差
%   6) 给出一个基础的稀疏传感器对比结果。
%
% 与梁算例相比，这个二维板脚本最关键的变化有三点：
%   1) 位置评价从一维 x 坐标扩展到二维 (x, y)；
%   2) 损伤不是单元点，而是一个矩形 patch；
%   3) 曲率敏感特征不再是一维梁曲率，而是板的二维弯曲曲率。
%
% 使用方法：
%   先运行：
%       run_generate_cross_stiffened_plate_dataset
%       run_cross_stiffened_plate_pod_baseline
%   再运行：
%       run_plate_pod_dipod_train_test
%
% 输出目录：
%   ./results/cross_stiffened_plate_pod_dipod_train_test/
% -------------------------------------------------------------------------

clear; clc; close all;
rng(11);

%% 0. 路径与输入文件
rootDir = fileparts(mfilename("fullpath"));
baselineFile = fullfile(rootDir, "results", "cross_stiffened_plate_pod_baseline", ...
    "cross_stiffened_plate_pod_baseline_results.mat");
outDir = fullfile(rootDir, "results", "cross_stiffened_plate_pod_dipod_train_test");
if ~exist(outDir, "dir")
    mkdir(outDir);
end

if ~exist(baselineFile, "file")
    error("Missing stiffened-panel POD baseline: %s. Run run_cross_stiffened_plate_pod_baseline.m first.", ...
        baselineFile);
end

data = load(baselineFile, "params", "healthy", "PhiH", "setData");
params = data.params;
healthy = data.healthy;
PhiH = data.PhiH;
allSet = data.setData;

fprintf("\nCross-stiffened panel train/test POD vs DI-POD experiment\n");
fprintf("Baseline file : %s\n", baselineFile);
fprintf("Total cases    : %d\n", allSet.nCases);
fprintf("Modes per case : %d\n", allSet.nModes);
fprintf("Total DOFs     : %d\n", healthy.nDof);

%% 1. 构造 train / validation / test 划分
% 二维板不适合像梁那样只沿一个方向切开训练/测试，
% 否则 DI-POD 很容易退化成“只会对少数 x 位置有效”的外推问题。
%
% 这里改成棋盘式位置划分：
%   train 位置：覆盖整个板面，但只取其中一半位置
%   val   位置：再取一部分位置做验证
%   test 位置：剩余未见位置 + 所有位置上的 5% 小损伤
%
% 这样可以同时保证：
%   1) 训练集见过整个板面的基本空间分布；
%   2) 测试集仍然包含未见位置；
%   3) 5% 小损伤继续保留在测试中，检验方法对弱损伤的泛化。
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
finalTrainSet = mergeCaseSets(trainSet, valSet);

fprintf("Training cases   : %d\n", trainSet.nCases);
fprintf("Validation cases : %d\n", valSet.nCases);
fprintf("Test cases       : %d\n", testSet.nCases);
fprintf("Train x/Lx       : %s\n", mat2str(unique(trainSet.caseSummary(:, 2)).', 3));
fprintf("Val x/Lx         : %s\n", mat2str(unique(valSet.caseSummary(:, 2)).', 3));
fprintf("Test x/Lx        : %s\n", mat2str(unique(testSet.caseSummary(:, 2)).', 3));

%% 2. 构造二维板曲率特征算子 B
% 梁算例里 B 是一维曲率算子。
% 板算例里 B 对应元素中心的弯曲曲率：
%   [kappa_x, kappa_y, kappa_xy]
%
% 作用：
%   让 DI-POD 在选基时不仅看位移重构，还显式看对局部损伤敏感的
%   板曲率特征是否能被保留。
B = buildPlateCurvatureOperator(healthy);
Bscaled = scaleFeatureOperator(B, trainSet.Xfull);

%% 3. 目标函数驱动的二维板 DI-POD
% 创新核心不是“又做一次 POD”，而是把选基准则从
%   最小化全场重构误差
% 改成
%   最小化 SHM 任务误差：
%       DI 误差 + 二维连续定位误差 + 稀疏传感器重构误差 + 曲率误差
rList = [6, 8, 10, 12, 15, 20];
rList = rList(rList <= size(finalTrainSet.Xfull, 2));
maxRank = max(rList);

candidateLambdaList = [0.03, 0.10, 0.30, 1.0, 3.0];

objectiveWeights.wDI = 1.0;
objectiveWeights.wLoc = 0.0;
objectiveWeights.wSoftLoc = 1.0;
objectiveWeights.wRecon = 0.05;
objectiveWeights.wCurv = 0.05;
objectiveWeights.wSparse = 0.10;

evalOptions.softLocPower = 4;

% 用少量板面挠度传感器近似真实监测场景。
objectiveSensorLayouts = { ...
    [0.20, 0.20; 0.50, 0.20; 0.80, 0.20; 0.20, 0.50; 0.50, 0.50; 0.80, 0.50; 0.20, 0.80; 0.50, 0.80; 0.80, 0.80], ...
    [0.15, 0.20; 0.38, 0.20; 0.62, 0.20; 0.85, 0.20; ...
     0.15, 0.50; 0.38, 0.50; 0.62, 0.50; 0.85, 0.50; ...
     0.15, 0.80; 0.38, 0.80; 0.62, 0.80; 0.85, 0.80]};

UPOD = computeWeightedPOD(trainSet.Xfull, eye(healthy.nDof), maxRank);

[UDIPOD, objectiveInfo] = computeObjectiveDIPODPlate( ...
    trainSet, valSet, healthy, PhiH, Bscaled, maxRank, ...
    candidateLambdaList, objectiveWeights, objectiveSensorLayouts, evalOptions);

objectiveTable = table( ...
    (1:maxRank).', ...
    objectiveInfo.selectedCandidate(:), ...
    objectiveInfo.bestScore(:), ...
    objectiveInfo.validationDIErr(:), ...
    objectiveInfo.validationLocAcc(:), ...
    objectiveInfo.validationPeakLocErrorMean(:), ...
    objectiveInfo.validationSoftLocErrorMean(:), ...
    objectiveInfo.validationReconErr(:), ...
    objectiveInfo.validationCurvErr(:), ...
    objectiveInfo.validationSparseErr(:), ...
    'VariableNames', {'rank_r', 'selected_candidate', 'objective_score', ...
    'validation_di_err', 'validation_patch_accuracy', ...
    'validation_peak_location_error_mean', ...
    'validation_soft_location_error_mean', ...
    'validation_recon_err', 'validation_curvature_err', ...
    'validation_sparse_sensor_recon_err'});
writetable(objectiveTable, fullfile(outDir, "objective_dipod_selection.csv"));

%% 4. 全场投影测试：只看基本身是否能泛化到未见损伤
podFull = evaluateBasisOverRanksPlate(UPOD, eye(healthy.nDof), rList, ...
    testSet, healthy, PhiH, evalOptions);
dipodFull = evaluateBasisOverRanksPlate(UDIPOD, eye(healthy.nDof), rList, ...
    testSet, healthy, PhiH, evalOptions);

fullProjectionTable = table( ...
    rList(:), ...
    podFull.reconErrFull(:), dipodFull.reconErrFull(:), ...
    podFull.reconErrDisp(:), dipodFull.reconErrDisp(:), ...
    podFull.diErrMean(:), dipodFull.diErrMean(:), ...
    (podFull.diErrMean(:) - dipodFull.diErrMean(:)) ./ (podFull.diErrMean(:) + eps), ...
    podFull.locAccuracy(:), dipodFull.locAccuracy(:), ...
    podFull.peakLocErrorMean(:), dipodFull.peakLocErrorMean(:), ...
    podFull.softLocErrorMean(:), dipodFull.softLocErrorMean(:), ...
    'VariableNames', { ...
    'rank_r', ...
    'pod_recon_err_full', 'dipod_recon_err_full', ...
    'pod_recon_err_disp', 'dipod_recon_err_disp', ...
    'pod_di_err_mean', 'dipod_di_err_mean', ...
    'di_err_improvement', ...
    'pod_patch_accuracy', 'dipod_patch_accuracy', ...
    'pod_peak_location_error_mean', 'dipod_peak_location_error_mean', ...
    'pod_soft_location_error_mean', 'dipod_soft_location_error_mean'});
writetable(fullProjectionTable, fullfile(outDir, "pod_vs_dipod_full_projection.csv"));

%% 5. 稀疏传感器测试
sensorLayouts = struct();
sensorLayouts(1).name = "S6";
sensorLayouts(1).coords = [ ...
    0.25, 0.25; 0.50, 0.25; 0.75, 0.25; ...
    0.25, 0.70; 0.50, 0.70; 0.75, 0.70];
sensorLayouts(2).name = "S9";
sensorLayouts(2).coords = [ ...
    0.20, 0.20; 0.50, 0.20; 0.80, 0.20; ...
    0.20, 0.50; 0.50, 0.50; 0.80, 0.50; ...
    0.20, 0.80; 0.50, 0.80; 0.80, 0.80];
sensorLayouts(3).name = "S12";
sensorLayouts(3).coords = [ ...
    0.15, 0.20; 0.38, 0.20; 0.62, 0.20; 0.85, 0.20; ...
    0.15, 0.50; 0.38, 0.50; 0.62, 0.50; 0.85, 0.50; ...
    0.15, 0.80; 0.38, 0.80; 0.62, 0.80; 0.85, 0.80];

noiseLevels = [0, 0.03];
rSparseList = rList;

rows = struct([]);
rowId = 0;

for iSensor = 1:numel(sensorLayouts)
    C = buildPlateDisplacementSensorMatrix(healthy, sensorLayouts(iSensor).coords);

    for iNoise = 1:numel(noiseLevels)
        noiseLevel = noiseLevels(iNoise);

        for iRank = 1:numel(rSparseList)
            r = rSparseList(iRank);

            podSparse = evaluateBasisSparseSensorsPlate( ...
                UPOD(:, 1:r), C, testSet, healthy, PhiH, noiseLevel, evalOptions);
            dipodSparse = evaluateBasisSparseSensorsPlate( ...
                UDIPOD(:, 1:r), C, testSet, healthy, PhiH, noiseLevel, evalOptions);

            rowId = rowId + 1;
            rows(rowId).sensor_layout = sensorLayouts(iSensor).name; %#ok<SAGROW>
            rows(rowId).n_sensors = size(C, 1);
            rows(rowId).noise_level = noiseLevel;
            rows(rowId).rank_r = r;
            rows(rowId).pod_recon_err_full = podSparse.reconErrFull;
            rows(rowId).dipod_recon_err_full = dipodSparse.reconErrFull;
            rows(rowId).pod_di_err_mean = podSparse.diErrMean;
            rows(rowId).dipod_di_err_mean = dipodSparse.diErrMean;
            rows(rowId).pod_patch_accuracy = podSparse.locAccuracy;
            rows(rowId).dipod_patch_accuracy = dipodSparse.locAccuracy;
            rows(rowId).pod_peak_location_error_mean = podSparse.peakLocErrorMean;
            rows(rowId).dipod_peak_location_error_mean = dipodSparse.peakLocErrorMean;
            rows(rowId).pod_soft_location_error_mean = podSparse.softLocErrorMean;
            rows(rowId).dipod_soft_location_error_mean = dipodSparse.softLocErrorMean;
        end
    end
end

sparseTable = struct2table(rows);
writetable(sparseTable, fullfile(outDir, "sparse_sensor_summary.csv"));

%% 6. 代表性测试工况
demoCaseId = selectRepresentativePlateCase(testSet.caseSummary, [0.75, 0.75], 0.20);
mainRank = rList(find(rList >= 10, 1));
if isempty(mainRank)
    mainRank = rList(end);
end
mainRankIdx = find(rList == mainRank, 1);

demoTrueDI = testSet.damageIndicators(:, demoCaseId);
demoMask = testSet.damageMasks(:, demoCaseId);
demoPODDI = reconstructAndComputePlateDI(UPOD(:, 1:mainRank), testSet, healthy, PhiH, demoCaseId);
demoDIPODDI = reconstructAndComputePlateDI(UDIPOD(:, 1:mainRank), testSet, healthy, PhiH, demoCaseId);

%% 7. 保存 MAT 结果
save(fullfile(outDir, "cross_stiffened_plate_pod_dipod_train_test_results.mat"), ...
    "params", "healthy", "PhiH", ...
    "trainSet", "valSet", "testSet", "finalTrainSet", ...
    "Bscaled", "objectiveWeights", "evalOptions", ...
    "rList", "UPOD", "UDIPOD", "objectiveInfo", ...
    "podFull", "dipodFull", ...
    "fullProjectionTable", "sparseTable", ...
    "mainRank", "demoCaseId", "demoTrueDI", "demoMask", "demoPODDI", "demoDIPODDI");

%% 8. 图 1：验证集选基目标函数
fig = figure("Color", "w", "Name", "Plate DI-POD objective selection");
subplot(2, 1, 1);
plot(1:maxRank, objectiveInfo.bestScore, "-o", "LineWidth", 1.2);
grid on;
xlabel("Rank r");
ylabel("Objective score");
title("Validation objective score during greedy basis selection");

subplot(2, 1, 2);
plot(1:maxRank, objectiveInfo.validationDIErr, "-o", "LineWidth", 1.2); hold on;
plot(1:maxRank, objectiveInfo.validationSoftLocErrorMean, "-s", "LineWidth", 1.2);
grid on;
xlabel("Rank r");
ylabel("Validation metric");
title("Validation DI and soft-location metrics");
legend("DI error", "Soft location error", "Location", "best");
saveas(fig, fullfile(outDir, "objective_selection_metrics.png"));

%% 9. 图 2：全场 DI 误差对比
fig = figure("Color", "w", "Name", "Plate full-field DI error");
plot(rList, podFull.diErrMean, "-o", "LineWidth", 1.2); hold on;
plot(rList, dipodFull.diErrMean, "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Mean DI error");
title("Full-field projection: POD vs DI-POD");
legend("POD", "DI-POD", "Location", "northeast");
saveas(fig, fullfile(outDir, "full_projection_di_error.png"));

%% 10. 图 3：全场 soft/centroid 连续定位误差
fig = figure("Color", "w", "Name", "Plate full-field soft location error");
plot(rList, podFull.softLocErrorMean, "-o", "LineWidth", 1.2); hold on;
plot(rList, dipodFull.softLocErrorMean, "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Mean soft/centroid location error");
title(sprintf("Full-field projection soft location error (p = %g)", ...
    evalOptions.softLocPower));
legend("POD", "DI-POD", "Location", "northeast");
saveas(fig, fullfile(outDir, "full_projection_soft_location_error.png"));

%% 11. 图 4：全场 patch 命中率
fig = figure("Color", "w", "Name", "Plate full-field patch accuracy");
plot(rList, podFull.locAccuracy, "-o", "LineWidth", 1.2); hold on;
plot(rList, dipodFull.locAccuracy, "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Patch accuracy");
title("Full-field patch-hit accuracy");
ylim([0, 1.05]);
legend("POD", "DI-POD", "Location", "southeast");
saveas(fig, fullfile(outDir, "full_projection_patch_accuracy.png"));

%% 12. 图 5：稀疏传感器下的对比
focusSensor = "S9";
focusNoise = 0.03;
maskFocus = string(sparseTable.sensor_layout) == focusSensor & ...
    abs(sparseTable.noise_level - focusNoise) < 1e-12;

fig = figure("Color", "w", "Name", "Plate sparse-sensor comparison");
subplot(2, 1, 1);
plot(sparseTable.rank_r(maskFocus), sparseTable.pod_di_err_mean(maskFocus), ...
    "-o", "LineWidth", 1.2); hold on;
plot(sparseTable.rank_r(maskFocus), sparseTable.dipod_di_err_mean(maskFocus), ...
    "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Mean DI error");
title(sprintf("Sparse sensors %s, noise = %.0f%%", focusSensor, 100 * focusNoise));
legend("POD", "DI-POD", "Location", "northeast");

subplot(2, 1, 2);
plot(sparseTable.rank_r(maskFocus), sparseTable.pod_soft_location_error_mean(maskFocus), ...
    "-o", "LineWidth", 1.2); hold on;
plot(sparseTable.rank_r(maskFocus), sparseTable.dipod_soft_location_error_mean(maskFocus), ...
    "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Mean soft location error");
title("Sparse-sensor soft/centroid location error");
legend("POD", "DI-POD", "Location", "northeast");
saveas(fig, fullfile(outDir, "sparse_sensor_comparison_s9_noise3.png"));

%% 13. 图 6：代表性测试工况的二维 DI 热图
fig = figure("Color", "w", "Name", "Representative plate DI comparison", ...
    "Position", [150, 150, 1100, 700]);

subplot(2, 2, 1);
plotPlateElementMap(healthy, demoMask, "True damage patch");

subplot(2, 2, 2);
plotPlateElementMap(healthy, demoTrueDI, "True damage indicator");

subplot(2, 2, 3);
plotPlateElementMap(healthy, demoPODDI, sprintf("POD, r = %d", mainRank));

subplot(2, 2, 4);
plotPlateElementMap(healthy, demoDIPODDI, sprintf("DI-POD, r = %d", mainRank));
saveas(fig, fullfile(outDir, "representative_case_di_maps.png"));

fprintf("\nCross-stiffened panel POD vs DI-POD results saved to:\n%s\n", outDir);
fprintf("建议你先看：\n");
fprintf("1) pod_vs_dipod_full_projection.csv\n");
fprintf("2) full_projection_soft_location_error.png\n");
fprintf("3) sparse_sensor_comparison_s9_noise3.png\n");
fprintf("4) representative_case_di_maps.png\n");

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

function merged = mergeCaseSets(a, b)
%MERGECASESETS 合并两个工况集合。
merged = a;
offset = a.nCases;
merged.Xfull = [a.Xfull, b.Xfull];
merged.Xdisp = [a.Xdisp, b.Xdisp];
merged.PhiCaseTrue = [a.PhiCaseTrue; b.PhiCaseTrue];
merged.damageIndicators = [a.damageIndicators, b.damageIndicators];
merged.damageMasks = [a.damageMasks, b.damageMasks];
merged.caseSummary = [a.caseSummary; b.caseSummary];
merged.caseSummary(offset + 1:end, 1) = (offset + 1):(offset + b.nCases);
merged.trueCenters = [a.trueCenters; b.trueCenters];
merged.nCases = a.nCases + b.nCases;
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
%
% 对每个单元输出 3 个弯曲曲率分量：
%   [kappa_x, kappa_y, kappa_xy]
%
% 因而 B 的尺寸为：
%   (3 * nElem) x nDof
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
%
% 候选基字典包括：
%   1) 普通 POD 响应基
%   2) 多个曲率加权 POD 基
%   3) 损伤诱导模态残差基
%
% 贪婪选基的目标函数直接面向 SHM：
%   J = wDI    * DI_error
%     + wSoft  * soft_location_error
%     + wRec   * reconstruction_error
%     + wCurv  * curvature_feature_error
%     + wSparse* sparse_sensor_reconstruction_error
%     + wLoc   * patch_accuracy / peak distance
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

fprintf("Objective DI-POD candidate basis size: %d\n", numel(remaining));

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

    fprintf("Rank %2d/%2d: score = %.4f, val DI = %.4f, val softLoc = %.4f\n", ...
        k, maxRank, bestScore, bestMetrics.diErrMean, bestMetrics.softLocErrorMean);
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

function allMetrics = evaluateBasisOverRanksPlate(U, W, rList, setData, healthy, PhiH, evalOptions)
%EVALUATEBASISOVERRANKSPLATE 对多个 r 逐一评估。
nRanks = numel(rList);
allMetrics.reconErrFull = zeros(nRanks, 1);
allMetrics.reconErrDisp = zeros(nRanks, 1);
allMetrics.diErrMean = zeros(nRanks, 1);
allMetrics.diErrMax = zeros(nRanks, 1);
allMetrics.locAccuracy = zeros(nRanks, 1);
allMetrics.peakLocErrorMean = zeros(nRanks, 1);
allMetrics.softLocErrorMean = zeros(nRanks, 1);

for i = 1:nRanks
    m = evaluateBasisFullProjectionPlate(U, W, rList(i), setData, healthy, PhiH, evalOptions);
    allMetrics.reconErrFull(i) = m.reconErrFull;
    allMetrics.reconErrDisp(i) = m.reconErrDisp;
    allMetrics.diErrMean(i) = m.diErrMean;
    allMetrics.diErrMax(i) = m.diErrMax;
    allMetrics.locAccuracy(i) = m.locAccuracy;
    allMetrics.peakLocErrorMean(i) = m.peakLocErrorMean;
    allMetrics.softLocErrorMean(i) = m.softLocErrorMean;
end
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

function diHat = reconstructAndComputePlateDI(Ur, setData, healthy, PhiH, caseId)
%RECONSTRUCTANDCOMPUTEPLATEDI 用全场投影重构某一测试工况并计算 DI。
nModes = setData.nModes;
cols = (caseId - 1) * nModes + (1:nModes);
PhiHat = Ur * (Ur' * setData.Xfull(:, cols));
PhiHat = alignModeSigns(setData.PhiCaseTrue{caseId}, PhiHat);
[~, ~, diHat] = modalStrainEnergyIndex(healthy, PhiH, PhiHat, nModes);
end

function caseId = selectRepresentativePlateCase(caseSummary, targetCenter, targetSeverity)
%SELECTREPRESENTATIVEPLATECASE 选一个代表性测试工况。
centerDiff = caseSummary(:, 2:3) - targetCenter;
severityDiff = caseSummary(:, 4) - targetSeverity;
score = vecnorm(centerDiff, 2, 2) + 0.2 * abs(severityDiff);
[~, caseId] = min(score);
end

function plotPlateElementMap(model, values, titleText)
%PLOTPLATEELEMENTMAP 把元素级标量场画成二维热图。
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
