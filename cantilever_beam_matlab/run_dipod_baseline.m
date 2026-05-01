%RUN_DIPOD_BASELINE
% -------------------------------------------------------------------------
% 作用：
%   实现并验证一个改进的 DI-POD 方法：
%
%       DI-POD = Damage-Indicator-Preserving POD
%
% 核心思想：
%   普通 POD 只根据原始响应快照 X 构造基，因此优先保留能量大的全局模态。
%   但结构健康监测 SHM 关心的是损伤导致的“小变化”，例如模态曲率、
%   模态应变能分布、损伤指标峰值位置等。这些信息往往能量很小，
%   容易被普通 POD 的低阶截断丢掉。
%
% 本脚本采用一种稳健的 DI-POD 实现：
%
%   1) 先用普通 POD 从 Xfull 中提取“主响应模态”；
%   2) 再计算损伤诱导扰动：
%
%          DeltaX = Phi_damaged - Phi_healthy
%
%   3) 将 DeltaX 对主响应模态做正交残差，得到普通 POD 没有解释掉的
%      “损伤扰动残差”；
%   4) DI-POD 基由两部分组成：
%
%          DI-POD basis = [主响应 POD 基, 损伤扰动残差基]
%
%   5) 对每个降阶维数 r，自动搜索：
%
%          r = r_response + r_damage
%
%      即保留多少个主响应基、多少个损伤扰动基。
%
% 为什么不再使用简单拼接 SVD：
%   简单 X_aug = [X, sqrt(lambda)*DeltaX] 可能过度强调损伤扰动，
%   导致原始响应重构变差、损伤峰值位置不稳定。
%   本脚本的残差组合式基更稳定，也更符合论文里“响应保持 + 损伤指标保持”
%   的双目标思想。
%
% 使用方法：
%   先运行：
%       run_generate_cantilever_dataset
%   再运行：
%       run_dipod_baseline
%
% 输出目录：
%   ./results/dipod_baseline/
% -------------------------------------------------------------------------

clear; clc; close all;

%% 0. 路径设置与数据读取
rootDir = fileparts(mfilename("fullpath"));
datasetFile = fullfile(rootDir, "results", "cantilever_modal_dataset.mat");
outDir = fullfile(rootDir, "results", "dipod_baseline");

if ~exist(outDir, "dir")
    mkdir(outDir);
end

if ~exist(datasetFile, "file")
    error("未找到数据集文件：%s\n请先运行 run_generate_cantilever_dataset.m", datasetFile);
end

data = load(datasetFile);

params = data.params;
healthy = data.healthy;
PhiH = data.PhiH;
caseSummary = data.caseSummary;
damageIndicatorsTrue = data.damageIndicators;

nCases = size(caseSummary, 1);
nModes = params.nModes;
nDof = healthy.nDof;
wDofs = 1:2:nDof;

fprintf("\nDI-POD baseline analysis\n");
fprintf("Loaded dataset: %s\n", datasetFile);
fprintf("Damage cases      : %d\n", nCases);
fprintf("Modes per case    : %d\n", nModes);
fprintf("Total DOFs        : %d\n", nDof);
fprintf("Displacement DOFs : %d\n", numel(wDofs));

%% 1. 重建全自由度快照矩阵 Xfull 和损伤扰动矩阵 Xdelta
% Xfull:
%   所有损伤工况下的模态快照。
%
% Xdelta:
%   损伤模态相对健康模态的变化量。
%   这是 DI-POD 中用于保留损伤特征的核心信息。

Xfull = zeros(nDof, nCases * nModes);
Xdisp = zeros(numel(wDofs), nCases * nModes);
Xdelta = zeros(nDof, nCases * nModes);
PhiCaseTrue = cell(nCases, 1);

for caseId = 1:nCases
    damage.element = round(caseSummary(caseId, 2));
    damage.elements = damage.element;
    damage.xOverL = caseSummary(caseId, 3);
    damage.severity = caseSummary(caseId, 4);

    damaged = assembleCantileverEB(params, damage);
    [PhiDFree, ~] = solveModes(damaged.Kff, damaged.Mff, nModes);
    PhiD = expandFreeModes(PhiDFree, damaged.freeDofs, damaged.nDof);
    PhiD = alignModeSigns(PhiH, PhiD);

    PhiCaseTrue{caseId} = PhiD;

    cols = (caseId - 1) * nModes + (1:nModes);
    Xfull(:, cols) = PhiD;
    Xdisp(:, cols) = PhiD(wDofs, :);
    Xdelta(:, cols) = PhiD - PhiH(:, 1:nModes);
end

fprintf("Full snapshot matrix size : %d x %d\n", size(Xfull, 1), size(Xfull, 2));
fprintf("Delta snapshot matrix size: %d x %d\n", size(Xdelta, 1), size(Xdelta, 2));

%% 2. 损伤扰动快照归一化
% 小损伤的 DeltaX 幅值很小，如果不归一化，SVD 很难提取这些方向。
% 这里把每个损伤扰动列向量归一化到和普通模态快照相近的范数。
% 归一化只用于“基构造”，不用于误差评价。

targetNorm = mean(vecnorm(Xfull, 2, 1));
deltaNorms = vecnorm(Xdelta, 2, 1);
XdeltaNorm = zeros(size(Xdelta));

for j = 1:size(Xdelta, 2)
    if deltaNorms(j) > 1e-14
        XdeltaNorm(:, j) = Xdelta(:, j) / deltaNorms(j) * targetNorm;
    end
end

%% 3. 普通 POD 基线
[UPOD, SPOD, ~] = svd(Xfull, "econ");
singularValuesPOD = diag(SPOD);
cumEnergyPOD = cumsum(singularValuesPOD .^ 2) ./ sum(singularValuesPOD .^ 2);

candidateRanks = [1:10, 12, 15, 20, 25, 30];
rList = candidateRanks(candidateRanks <= size(UPOD, 2));
nRanks = numel(rList);

podMetrics = evaluateNestedBasis( ...
    UPOD, rList, Xfull, Xdisp, wDofs, ...
    PhiCaseTrue, healthy, PhiH, damageIndicatorsTrue, caseSummary, nModes);

%% 4. 构造 DI-POD：主响应基 + 损伤扰动残差基
% 对每一个 r，搜索 r_response 和 r_damage 的组合：
%
%   r_response + r_damage = r
%
% r_response:
%   从普通 POD 中取前 r_response 个主响应基。
%
% r_damage:
%   从损伤扰动残差中取前 r_damage 个损伤特征基。
%
% 评价准则：
%   score = 损伤指标平均误差
%           + beta_recon * 全自由度重构误差
%           + beta_loc * (1 - 损伤定位准确率)
%
% 这个准则体现论文思想：
%   不是只追求全场重构误差最低，而是要服务于 SHM 损伤诊断。

betaRecon = 0.05;

% 定位准确率权重。
% 这里故意给得比较高，因为 SHM 里“损伤峰值位置正确”比单纯的
% damage indicator 曲线 L2 误差更重要。否则算法可能出现：
%   DI 曲线整体误差变小，但最大峰值跑到错误单元。
betaLoc = 2.00;

dipodBasis = cell(nRanks, 1);
selectedResponseModes = zeros(nRanks, 1);
selectedDamageModes = zeros(nRanks, 1);
selectedScores = zeros(nRanks, 1);

dipodMetrics = initMetrics(nRanks, nCases);

for iRank = 1:nRanks
    r = rList(iRank);

    bestScore = inf;
    bestBasis = [];
    bestMetricsOne = [];
    bestResponseModes = 0;
    bestDamageModes = 0;

    % 搜索 r_response。
    % 约束说明：
    %   本算例每个工况保留前 nModes 阶模态。
    %   如果 r <= nModes，说明连主响应模态都没有保留完整，
    %   此时强行加入损伤扰动基会让响应重构明显变差，物理意义也不强。
    %   因此：
    %       r <= nModes 时，DI-POD 退化为普通 POD；
    %       r >  nModes 时，至少保留 nModes 个主响应基，再用额外维度补充损伤基。
    if r <= nModes
        responseCandidates = r;
    else
        responseCandidates = nModes:r;
    end

    % r_damage = 0 时，DI-POD 退化为普通 POD。
    for rResponse = responseCandidates
        rDamage = r - rResponse;

        Ucandidate = buildDIPODBasis(UPOD, XdeltaNorm, rResponse, rDamage);

        metricsOne = evaluateSingleBasis( ...
            Ucandidate, Xfull, Xdisp, wDofs, ...
            PhiCaseTrue, healthy, PhiH, damageIndicatorsTrue, caseSummary, nModes);

        score = metricsOne.diErrMean ...
            + betaRecon * metricsOne.reconErrFull ...
            + betaLoc * (1 - metricsOne.locAccuracy);

        if score < bestScore
            bestScore = score;
            bestBasis = Ucandidate;
            bestMetricsOne = metricsOne;
            bestResponseModes = rResponse;
            bestDamageModes = rDamage;
        end
    end

    dipodBasis{iRank} = bestBasis;
    selectedResponseModes(iRank) = bestResponseModes;
    selectedDamageModes(iRank) = bestDamageModes;
    selectedScores(iRank) = bestScore;

    dipodMetrics.reconErrFull(iRank) = bestMetricsOne.reconErrFull;
    dipodMetrics.reconErrDisp(iRank) = bestMetricsOne.reconErrDisp;
    dipodMetrics.diErrMean(iRank) = bestMetricsOne.diErrMean;
    dipodMetrics.diErrMax(iRank) = bestMetricsOne.diErrMax;
    dipodMetrics.locAccuracy(iRank) = bestMetricsOne.locAccuracy;
    dipodMetrics.diCurves(:, iRank) = bestMetricsOne.diCurves(:, 1);
end

%% 5. 整理 POD vs DI-POD 对比表
diErrImprove = (podMetrics.diErrMean - dipodMetrics.diErrMean) ./ ...
    (podMetrics.diErrMean + eps);
locImprove = dipodMetrics.locAccuracy - podMetrics.locAccuracy;
reconPenalty = dipodMetrics.reconErrFull - podMetrics.reconErrFull;

resultTable = table( ...
    rList(:), ...
    selectedResponseModes(:), ...
    selectedDamageModes(:), ...
    podMetrics.reconErrFull(:), ...
    dipodMetrics.reconErrFull(:), ...
    reconPenalty(:), ...
    podMetrics.reconErrDisp(:), ...
    dipodMetrics.reconErrDisp(:), ...
    podMetrics.diErrMean(:), ...
    dipodMetrics.diErrMean(:), ...
    diErrImprove(:), ...
    podMetrics.locAccuracy(:), ...
    dipodMetrics.locAccuracy(:), ...
    locImprove(:), ...
    'VariableNames', { ...
    'rank_r', ...
    'dipod_response_modes', ...
    'dipod_damage_modes', ...
    'pod_recon_err_full', ...
    'dipod_recon_err_full', ...
    'recon_error_penalty', ...
    'pod_recon_err_disp', ...
    'dipod_recon_err_disp', ...
    'pod_di_err_mean', ...
    'dipod_di_err_mean', ...
    'di_err_improvement', ...
    'pod_location_accuracy', ...
    'dipod_location_accuracy', ...
    'location_accuracy_improvement'});

save(fullfile(outDir, "dipod_baseline_results.mat"), ...
    "params", "healthy", "PhiH", "caseSummary", "Xfull", "Xdisp", ...
    "Xdelta", "XdeltaNorm", "UPOD", "SPOD", "singularValuesPOD", ...
    "cumEnergyPOD", "rList", "podMetrics", "dipodMetrics", ...
    "dipodBasis", "selectedResponseModes", "selectedDamageModes", ...
    "selectedScores", "betaRecon", "betaLoc", "resultTable");

writetable(resultTable, fullfile(outDir, "pod_vs_dipod_summary.csv"));

fprintf("\nPOD vs DI-POD summary\n");
disp(resultTable);

%% 6. 图 1：普通 POD 奇异值衰减
fig = figure("Color", "w", "Name", "POD singular value decay");
semilogy(1:numel(singularValuesPOD), singularValuesPOD, "o-", "LineWidth", 1.2);
grid on;
xlabel("POD mode index");
ylabel("Singular value (log scale)");
title("Singular value decay of original modal snapshots");
saveas(fig, fullfile(outDir, "pod_singular_value_decay.png"));

%% 7. 图 2：重构误差对比
fig = figure("Color", "w", "Name", "Reconstruction error comparison");
plot(rList, podMetrics.reconErrFull, "-o", "LineWidth", 1.2); hold on;
plot(rList, dipodMetrics.reconErrFull, "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Relative full-DOF reconstruction error");
title("Reconstruction error: POD vs DI-POD");
legend("POD", "DI-POD", "Location", "northeast");
saveas(fig, fullfile(outDir, "reconstruction_error_pod_vs_dipod.png"));

%% 8. 图 3：损伤指标误差对比
fig = figure("Color", "w", "Name", "Damage-indicator error comparison");
plot(rList, podMetrics.diErrMean, "-o", "LineWidth", 1.2); hold on;
plot(rList, dipodMetrics.diErrMean, "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Mean relative damage-indicator error");
title("Damage-indicator error: POD vs DI-POD");
legend("POD", "DI-POD", "Location", "northeast");
saveas(fig, fullfile(outDir, "damage_indicator_error_pod_vs_dipod.png"));

%% 9. 图 4：损伤定位准确率对比
fig = figure("Color", "w", "Name", "Localization accuracy comparison");
plot(rList, podMetrics.locAccuracy, "-o", "LineWidth", 1.2); hold on;
plot(rList, dipodMetrics.locAccuracy, "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Localization accuracy");
title("Damage localization accuracy: POD vs DI-POD");
ylim([0, 1.05]);
legend("POD", "DI-POD", "Location", "southeast");
saveas(fig, fullfile(outDir, "location_accuracy_pod_vs_dipod.png"));

%% 10. 图 5：DI-POD 中响应基和损伤基的数量
fig = figure("Color", "w", "Name", "DI-POD basis composition");
bar(rList, [selectedResponseModes, selectedDamageModes], "stacked");
grid on;
xlabel("Retained rank r");
ylabel("Number of basis vectors");
title("DI-POD basis composition");
legend("Response POD modes", "Damage-residual modes", "Location", "northwest");
saveas(fig, fullfile(outDir, "dipod_basis_composition.png"));

%% 11. 图 6：代表性小损伤工况下的 damage indicator 曲线
demoCaseId = find(abs(caseSummary(:, 3) - 0.45) == min(abs(caseSummary(:, 3) - 0.45)) ...
    & abs(caseSummary(:, 4) - 0.01) == min(abs(caseSummary(:, 4) - 0.01)), 1);
if isempty(demoCaseId)
    demoCaseId = 1;
end

demoRanks = [6, 8, 10];
demoRanks = demoRanks(ismember(demoRanks, rList));

fig = figure("Color", "w", "Name", "Representative DI curves");
tiledlayout(numel(demoRanks), 1, "TileSpacing", "compact");

for i = 1:numel(demoRanks)
    r = demoRanks(i);
    iRank = find(rList == r, 1);

    diTrue = damageIndicatorsTrue(:, demoCaseId);
    diPOD = podMetrics.diCurves{demoCaseId, iRank};
    diDIPOD = dipodMetrics.diCurves{demoCaseId, iRank};

    nexttile;
    plot(healthy.elemCenters / params.L, diTrue, "k-", "LineWidth", 1.8); hold on;
    plot(healthy.elemCenters / params.L, diPOD, "b--", "LineWidth", 1.2);
    plot(healthy.elemCenters / params.L, diDIPOD, "r-.", "LineWidth", 1.2);
    xline(caseSummary(demoCaseId, 3), "m:", "LineWidth", 1.2);
    grid on;
    ylabel(sprintf("r = %d", r));
    if i == 1
        title(sprintf("Representative small-damage case: element %d, severity %.1f%%", ...
            round(caseSummary(demoCaseId, 2)), 100 * caseSummary(demoCaseId, 4)));
        legend("True DI", "POD", "DI-POD", "True damage", "Location", "best");
    end
end
xlabel("Element center x/L");
saveas(fig, fullfile(outDir, "representative_damage_indicator_pod_vs_dipod.png"));

fprintf("\nDI-POD baseline results saved to:\n%s\n", outDir);
fprintf("建议优先查看：\n");
fprintf("1) pod_vs_dipod_summary.csv\n");
fprintf("2) damage_indicator_error_pod_vs_dipod.png\n");
fprintf("3) location_accuracy_pod_vs_dipod.png\n");
fprintf("4) dipod_basis_composition.png\n");

%% ------------------------------------------------------------------------
% 局部函数 1：构造 DI-POD 基
% -------------------------------------------------------------------------
function Udi = buildDIPODBasis(UPOD, XdeltaNorm, rResponse, rDamage)
%BUILDDIPODBASIS 构造“主响应基 + 损伤扰动残差基”。

Uresponse = UPOD(:, 1:rResponse);

if rDamage == 0
    Udi = Uresponse;
    return;
end

% 先把损伤扰动中已被主响应基解释的部分去掉。
% 剩余部分才是真正需要额外补充的损伤特征方向。
Rdelta = XdeltaNorm - Uresponse * (Uresponse' * XdeltaNorm);

[UdamageAll, ~, ~] = svd(Rdelta, "econ");
Udamage = UdamageAll(:, 1:rDamage);

% QR 正交化，避免数值上不完全正交。
[Udi, ~] = qr([Uresponse, Udamage], 0);
Udi = Udi(:, 1:(rResponse + rDamage));
end

%% ------------------------------------------------------------------------
% 局部函数 2：评价嵌套基，例如普通 POD 的前 r 个基
% -------------------------------------------------------------------------
function metrics = evaluateNestedBasis( ...
    U, rList, Xfull, Xdisp, wDofs, ...
    PhiCaseTrue, healthy, PhiH, damageIndicatorsTrue, caseSummary, nModes)

nRanks = numel(rList);
nCases = numel(PhiCaseTrue);
metrics = initMetrics(nRanks, nCases);

for iRank = 1:nRanks
    Ur = U(:, 1:rList(iRank));
    one = evaluateSingleBasis( ...
        Ur, Xfull, Xdisp, wDofs, ...
        PhiCaseTrue, healthy, PhiH, damageIndicatorsTrue, caseSummary, nModes);

    metrics.reconErrFull(iRank) = one.reconErrFull;
    metrics.reconErrDisp(iRank) = one.reconErrDisp;
    metrics.diErrMean(iRank) = one.diErrMean;
    metrics.diErrMax(iRank) = one.diErrMax;
    metrics.locAccuracy(iRank) = one.locAccuracy;
    metrics.diCurves(:, iRank) = one.diCurves(:, 1);
end
end

%% ------------------------------------------------------------------------
% 局部函数 3：评价一个给定的 r 维基
% -------------------------------------------------------------------------
function metrics = evaluateSingleBasis( ...
    Ur, Xfull, Xdisp, wDofs, ...
    PhiCaseTrue, healthy, PhiH, damageIndicatorsTrue, caseSummary, nModes)

nCases = numel(PhiCaseTrue);
metrics = initMetrics(1, nCases);

Xhat = Ur * (Ur' * Xfull);

metrics.reconErrFull(1) = norm(Xfull - Xhat, "fro") / norm(Xfull, "fro");

XhatDisp = Xhat(wDofs, :);
metrics.reconErrDisp(1) = norm(Xdisp - XhatDisp, "fro") / norm(Xdisp, "fro");

diErrCase = zeros(nCases, 1);
locHitCase = zeros(nCases, 1);

for caseId = 1:nCases
    cols = (caseId - 1) * nModes + (1:nModes);

    PhiTrue = PhiCaseTrue{caseId};
    PhiHat = Xhat(:, cols);
    PhiHat = alignModeSigns(PhiTrue, PhiHat);

    [~, ~, diHat] = modalStrainEnergyIndex(healthy, PhiH, PhiHat, nModes);
    diTrue = damageIndicatorsTrue(:, caseId);

    metrics.diCurves{caseId, 1} = diHat;
    diErrCase(caseId) = norm(diTrue - diHat) / (norm(diTrue) + eps);

    [~, predElem] = max(diHat);
    trueElem = round(caseSummary(caseId, 2));
    locHitCase(caseId) = double(predElem == trueElem);
end

metrics.diErrMean(1) = mean(diErrCase);
metrics.diErrMax(1) = max(diErrCase);
metrics.locAccuracy(1) = mean(locHitCase);
end

%% ------------------------------------------------------------------------
% 局部函数 4：初始化评价指标结构体
% -------------------------------------------------------------------------
function metrics = initMetrics(nRanks, nCases)
metrics.reconErrFull = zeros(nRanks, 1);
metrics.reconErrDisp = zeros(nRanks, 1);
metrics.diErrMean = zeros(nRanks, 1);
metrics.diErrMax = zeros(nRanks, 1);
metrics.locAccuracy = zeros(nRanks, 1);
metrics.diCurves = cell(nCases, nRanks);
end
