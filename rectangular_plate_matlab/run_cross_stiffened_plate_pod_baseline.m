%RUN_PLATE_POD_BASELINE
% -------------------------------------------------------------------------
% 作用：
%   1) 读取矩形薄板损伤模态数据集；
%   2) 重建“全自由度”的板模态快照矩阵；
%   3) 对快照矩阵做普通 POD（直接 SVD 截断）；
%   4) 在不同降阶维数 r 下，评估：
%        - 全自由度重构误差
%        - 挠度自由度重构误差
%        - 损伤指标 DI 误差
%        - 峰值是否落在真实损伤 patch 内的定位准确率
%        - 峰值位置到真实损伤中心的平均距离误差
%        - soft/centroid 连续定位误差
%   5) 保存结果图、汇总表和后续可复用的 setData 结构。
%
% 为什么板算例也要先做这个 POD 基线：
%   你的论文不能只在梁上说明“POD 对 SHM 不够友好”，
%   还要在二维结构上再次验证：
%       普通 POD 虽然能较快压缩模态响应，
%       但并不一定能最优保留损伤定位所需的局部特征。
%
% 与梁算例相比，板算例在定位评价上有两个重要差别：
%   1) 真实损伤不是单个单元，而是一块矩形 patch；
%   2) 连续定位不再是一维 x 坐标，而是二维 (x, y) 质心。
%
% 使用方法：
%   先运行：
%       run_generate_cross_stiffened_plate_dataset
%   再运行：
%       run_plate_pod_baseline
%
% 输出目录：
%   ./results/pod_baseline/
% -------------------------------------------------------------------------

clear; clc; close all;

%% 0. 路径设置与数据读取
rootDir = fileparts(mfilename("fullpath"));
datasetFile = fullfile(rootDir, "results", "cross_stiffened_plate", ...
    "cross_stiffened_plate_modal_dataset.mat");
outDir = fullfile(rootDir, "results", "cross_stiffened_plate_pod_baseline");
if ~exist(outDir, "dir")
    mkdir(outDir);
end

if ~exist(datasetFile, "file")
    error("Missing stiffened-panel dataset: %s. Run run_generate_cross_stiffened_plate_dataset.m first.", ...
        datasetFile);
end

data = load(datasetFile);

params = data.params;
healthy = data.healthy;
PhiH = data.PhiH;
caseSummary = data.caseSummary;
damageIndicatorsTrue = data.damageIndicators;
damageMasksTrue = data.damageMasks;

nCases = size(caseSummary, 1);
nModes = params.nModes;
nDof = healthy.nDof;
wDofs = healthy.wDofs;

fprintf("\nCross-stiffened panel POD baseline analysis\n");
fprintf("Loaded dataset     : %s\n", datasetFile);
fprintf("Damage cases       : %d\n", nCases);
fprintf("Modes per case     : %d\n", nModes);
fprintf("Total DOFs         : %d\n", nDof);
fprintf("Displacement DOFs  : %d\n", numel(wDofs));
fprintf("Elements           : %d x %d = %d\n", ...
    healthy.nElemX, healthy.nElemY, healthy.nElem);

%% 1. 重建全自由度快照矩阵 Xfull
% 数据集里只保存了挠度快照 X，
% 但 MSE 损伤指标计算需要完整板单元自由度 [w, theta_x, theta_y]。
% 所以这里根据 caseSummary 重新装配每个损伤工况，恢复全自由度模态。
%
% 这样做还有一个好处：
%   后续 DI-POD 需要用到完全相同的 setData 结构，
%   所以这里顺手把二维板的 POD/DI-POD 公共输入准备好。
fprintf("\nRebuilding full-order plate modal snapshots...\n");

Xfull = zeros(nDof, nCases * nModes);
Xdisp = zeros(numel(wDofs), nCases * nModes);
PhiCaseTrue = cell(nCases, 1);

for caseId = 1:nCases
    damage.xOverLx = caseSummary(caseId, 2);
    damage.yOverLy = caseSummary(caseId, 3);
    damage.severity = caseSummary(caseId, 4);
    damage.elements = findPlatePatchElements( ...
        params.nElemX, params.nElemY, ...
        damage.xOverLx, damage.yOverLy, ...
        data.patchSpanXOverLx, data.patchSpanYOverLy);

    damaged = assembleRectangularPlateMindlin(params, damage);
    [PhiDFree, ~] = solveModes(damaged.Kff, damaged.Mff, nModes);
    PhiD = expandFreeModes(PhiDFree, damaged.freeDofs, damaged.nDof);
    PhiD = alignModeSigns(PhiH, PhiD);

    PhiCaseTrue{caseId} = PhiD;

    cols = (caseId - 1) * nModes + (1:nModes);
    Xfull(:, cols) = PhiD;
    Xdisp(:, cols) = PhiD(wDofs, :);
end

fprintf("Full snapshot matrix Xfull size: %d x %d\n", size(Xfull, 1), size(Xfull, 2));

% 把后面会反复用到的信息收集成 setData，便于后续板算例 DI-POD 直接复用。
setData = struct();
setData.Xfull = Xfull;
setData.Xdisp = Xdisp;
setData.wDofs = wDofs;
setData.nCases = nCases;
setData.nModes = nModes;
setData.PhiCaseTrue = PhiCaseTrue;
setData.caseSummary = caseSummary;
setData.damageIndicators = damageIndicatorsTrue;
setData.damageMasks = damageMasksTrue;
setData.trueCenters = caseSummary(:, 2:3);

%% 2. 普通 POD：对全自由度快照矩阵做 SVD
[U, S, ~] = svd(Xfull, "econ");
singularValues = diag(S);
cumEnergy = cumsum(singularValues .^ 2) ./ sum(singularValues .^ 2);

candidateRanks = [1:10, 12, 15, 20, 25, 30, 40, 50];
rList = candidateRanks(candidateRanks <= size(U, 2));
nRanks = numel(rList);

fprintf("Candidate POD ranks: ");
fprintf("%d ", rList);
fprintf("\n");

%% 3. 在不同 r 下做重构并评估 SHM 指标
% 板算例的定位评价说明：
%   location_accuracy
%       = DI 峰值单元是否落在真实损伤 patch 内
%   peak_location_error_mean
%       = DI 峰值单元中心到真实损伤 patch 几何中心的欧氏距离
%   soft_location_error_mean
%       = DI 加权质心到真实损伤 patch 几何中心的欧氏距离
evalOptions.softLocPower = 4;

reconErrFull = zeros(nRanks, 1);
reconErrDisp = zeros(nRanks, 1);
diErrMean = zeros(nRanks, 1);
diErrMax = zeros(nRanks, 1);
locAccuracy = zeros(nRanks, 1);
peakLocErrorMean = zeros(nRanks, 1);
softLocErrorMean = zeros(nRanks, 1);

% 选一个代表性工况，用来画二维 DI 热图对比。
targetCenter = [0.60, 0.50];
targetSeverity = 0.20;
demoCaseId = selectRepresentativePlateCase(caseSummary, targetCenter, targetSeverity);
demoCase = struct();
demoCase.caseId = demoCaseId;
demoCase.trueCenter = caseSummary(demoCaseId, 2:3);
demoCase.trueSeverity = caseSummary(demoCaseId, 4);
demoCase.trueMask = damageMasksTrue(:, demoCaseId);
demoCase.trueDI = damageIndicatorsTrue(:, demoCaseId);
demoCase.predDI = cell(nRanks, 1);

for iRank = 1:nRanks
    r = rList(iRank);
    Ur = U(:, 1:r);
    Xhat = Ur * (Ur' * Xfull);

    reconErrFull(iRank) = norm(Xfull - Xhat, "fro") / (norm(Xfull, "fro") + eps);
    reconErrDisp(iRank) = norm(Xdisp - Xhat(wDofs, :), "fro") / (norm(Xdisp, "fro") + eps);

    [diErrMean(iRank), diErrMax(iRank), locAccuracy(iRank), ...
        peakLocErrorMean(iRank), softLocErrorMean(iRank)] = ...
        evaluatePlateDamageIndicatorFromSnapshots( ...
        Xhat, setData, healthy, PhiH, evalOptions);

    demoCase.predDI{iRank} = reconstructAndComputePlateDI( ...
        Ur, setData, healthy, PhiH, demoCaseId);
end

%% 4. 汇总结果并保存
resultTable = table( ...
    rList(:), ...
    reconErrFull(:), ...
    reconErrDisp(:), ...
    diErrMean(:), ...
    diErrMax(:), ...
    locAccuracy(:), ...
    peakLocErrorMean(:), ...
    softLocErrorMean(:), ...
    'VariableNames', { ...
    'rank_r', ...
    'recon_err_full', ...
    'recon_err_disp', ...
    'damage_indicator_err_mean', ...
    'damage_indicator_err_max', ...
    'location_accuracy_in_patch', ...
    'peak_location_error_mean', ...
    'soft_location_error_mean'});

save(fullfile(outDir, "cross_stiffened_plate_pod_baseline_results.mat"), ...
    "params", "healthy", "PhiH", "setData", ...
    "U", "S", "singularValues", "cumEnergy", "rList", ...
    "reconErrFull", "reconErrDisp", "diErrMean", "diErrMax", ...
    "locAccuracy", "peakLocErrorMean", "softLocErrorMean", ...
    "resultTable", "demoCase", "evalOptions");

writetable(resultTable, fullfile(outDir, "cross_stiffened_plate_pod_baseline_summary.csv"));

fprintf("\nPlate POD baseline summary\n");
disp(resultTable);

%% 5. 图 1：奇异值衰减
fig = figure("Color", "w", "Name", "Plate singular value decay");
semilogy(1:numel(singularValues), singularValues, "o-", "LineWidth", 1.2);
grid on;
xlabel("POD mode index");
ylabel("Singular value (log scale)");
title("Cross-stiffened panel: singular value decay");
saveas(fig, fullfile(outDir, "singular_value_decay.png"));

%% 6. 图 2：累计能量
fig = figure("Color", "w", "Name", "Plate cumulative energy");
plot(1:numel(cumEnergy), cumEnergy, "o-", "LineWidth", 1.2);
grid on;
xlabel("Number of retained POD modes");
ylabel("Cumulative energy ratio");
title("Cross-stiffened panel: cumulative POD energy");
ylim([0, 1.01]);
saveas(fig, fullfile(outDir, "cumulative_energy.png"));

%% 7. 图 3：重构误差 vs r
fig = figure("Color", "w", "Name", "Plate reconstruction error");
plot(rList, reconErrFull, "-o", "LineWidth", 1.2); hold on;
plot(rList, reconErrDisp, "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Relative reconstruction error");
title("Cross-stiffened panel: POD reconstruction error");
legend("Full DOFs", "Displacement DOFs", "Location", "northeast");
saveas(fig, fullfile(outDir, "reconstruction_error_vs_rank.png"));

%% 8. 图 4：DI 误差 vs r
fig = figure("Color", "w", "Name", "Plate damage indicator error");
plot(rList, diErrMean, "-o", "LineWidth", 1.2); hold on;
plot(rList, diErrMax, "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Relative error");
title("Cross-stiffened panel: damage-indicator error under standard POD");
legend("Mean error", "Max error", "Location", "northeast");
saveas(fig, fullfile(outDir, "damage_indicator_error_vs_rank.png"));

%% 9. 图 5：定位指标 vs r
fig = figure("Color", "w", "Name", "Plate localization metrics");
yyaxis left;
plot(rList, locAccuracy, "-o", "LineWidth", 1.2);
ylabel("Accuracy in patch");
ylim([0, 1.05]);

yyaxis right;
plot(rList, peakLocErrorMean, "-s", "LineWidth", 1.2); hold on;
plot(rList, softLocErrorMean, "-^", "LineWidth", 1.2);
ylabel("Mean normalized distance error");

grid on;
xlabel("Retained rank r");
title(sprintf("Cross-stiffened panel localization metrics (soft p = %g)", ...
    evalOptions.softLocPower));
legend("Peak in patch accuracy", "Peak location error", ...
    "Soft location error", "Location", "best");
saveas(fig, fullfile(outDir, "localization_metrics_vs_rank.png"));

%% 10. 图 6：代表性工况二维 DI 热图
fig = figure("Color", "w", "Name", "Representative plate DI maps", ...
    "Position", [120, 120, 1200, 780]);

subplot(2, 3, 1);
plotPlateElementMap(healthy, demoCase.trueMask, "True damage patch");

subplot(2, 3, 2);
plotPlateElementMap(healthy, demoCase.trueDI, "True damage indicator");

showRanks = [3, 8, 15, 30];
showRanks = showRanks(ismember(showRanks, rList));
for i = 1:numel(showRanks)
    subplot(2, 3, i + 2);
    idx = find(rList == showRanks(i), 1);
    plotPlateElementMap(healthy, demoCase.predDI{idx}, ...
        sprintf("POD reconstruction, r = %d", showRanks(i)));
end
saveas(fig, fullfile(outDir, "representative_case_damage_maps.png"));

fprintf("\nPlate POD baseline results saved to:\n%s\n", outDir);
fprintf("建议先重点看：\n");
fprintf("1) damage_indicator_error_vs_rank.png\n");
fprintf("2) localization_metrics_vs_rank.png\n");
fprintf("3) representative_case_damage_maps.png\n");
fprintf("如果你看到普通 POD 的重构误差下降很快，但 DI 误差和连续定位误差下降更慢，\n");
fprintf("那就说明二维板上也存在同样的问题：普通 POD 并不天然服务于 SHM 识别任务。\n");

function caseId = selectRepresentativePlateCase(caseSummary, targetCenter, targetSeverity)
%SELECTREPRESENTATIVEPLATECASE 选一个代表性工况用于画图。
centerDiff = caseSummary(:, 2:3) - targetCenter;
severityDiff = caseSummary(:, 4) - targetSeverity;
score = vecnorm(centerDiff, 2, 2) + 0.2 * abs(severityDiff);
[~, caseId] = min(score);
end

function [diErrMean, diErrMax, locAccuracy, peakLocErrorMean, softLocErrorMean] = ...
    evaluatePlateDamageIndicatorFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions)
%EVALUATEPLATEDAMAGEINDICATORFROMSNAPSHOTS 根据重构模态计算板算例 SHM 指标。
%
% 与梁不同的地方：
%   1) 损伤是 patch，不是单一单元；
%   2) 连续定位是二维 (x, y)；
%   3) 离散准确率用“峰值是否落入真实 patch”来定义更合理。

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
%SOFTDAMAGELOCATION2D 根据 DI 热图计算二维连续损伤位置。
%
% 二维 soft/centroid 定位：
%   x = sum(x_e * DI_e^p) / sum(DI_e^p)
%   y = sum(y_e * DI_e^p) / sum(DI_e^p)
%
% 这样得到的是“损伤敏感区域的加权质心”，
% 比直接用单个 argmax 单元更稳定，也更适合后续 DI-POD 做目标函数。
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

function diHat = reconstructAndComputePlateDI(Ur, setData, healthy, PhiH, caseId)
%RECONSTRUCTANDCOMPUTEPLATEDI 用全场投影重构某一工况并计算 DI 热图。
nModes = setData.nModes;
cols = (caseId - 1) * nModes + (1:nModes);
PhiHat = Ur * (Ur' * setData.Xfull(:, cols));
PhiHat = alignModeSigns(setData.PhiCaseTrue{caseId}, PhiHat);
[~, ~, diHat] = modalStrainEnergyIndex(healthy, PhiH, PhiHat, nModes);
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
