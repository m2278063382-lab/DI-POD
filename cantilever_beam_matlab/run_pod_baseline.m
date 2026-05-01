%RUN_POD_BASELINE
% -------------------------------------------------------------------------
% 作用：
%   1) 读取前一步已经生成好的悬臂梁模态数据集；
%   2) 重建“全自由度”的模态快照矩阵；
%   3) 对快照矩阵做普通 POD（即直接 SVD 截断）；
%   4) 在不同降阶维数 r 下，评估：
%        - 模态快照重构误差
%        - 位移自由度重构误差
%        - 损伤指标（模态应变能 damage indicator）误差
%        - 基于 damage indicator 峰值位置的损伤定位准确率
%   5) 保存结果图和汇总表，为后续 DI-POD 提供基线。
%
% 为什么要先做这个脚本：
%   你的论文核心问题不是“POD 能不能重构位移”，
%   而是“POD 在低阶截断时，会不会丢失损伤识别需要的特征信息”。
%   所以这个脚本最重要的输出是：
%       普通 POD 的重构误差 vs 损伤指标误差
%
% 使用方法：
%   先运行：
%       run_generate_cantilever_dataset
%   再运行：
%       run_pod_baseline
%
% 输出目录：
%   ./results/pod_baseline/
% -------------------------------------------------------------------------

clear; clc; close all;

%% 0. 路径设置与数据读取
% 当前脚本所在文件夹
rootDir = fileparts(mfilename("fullpath"));

% 上一步生成的数据集文件
datasetFile = fullfile(rootDir, "results", "cantilever_modal_dataset.mat");

% 本脚本自己的输出文件夹
outDir = fullfile(rootDir, "results", "pod_baseline");
if ~exist(outDir, "dir")
    mkdir(outDir);
end

% 如果没有找到数据集，直接报错并提示先运行哪个脚本
if ~exist(datasetFile, "file")
    error("未找到数据集文件：%s\n请先运行 run_generate_cantilever_dataset.m", datasetFile);
end

% 读取数据集
data = load(datasetFile);

% 从数据集中取出后面要用到的变量
params = data.params;
healthy = data.healthy;
PhiH = data.PhiH;                         % 健康结构的全自由度模态
caseSummary = data.caseSummary;           % 每个损伤工况的信息
damageIndicatorsTrue = data.damageIndicators; % 每个工况的真实损伤指标

% 说明：
% caseSummary 每一行对应一个损伤工况，列含义是：
%   1: caseId
%   2: damage element（损伤单元编号）
%   3: damage x/L（损伤位置归一化）
%   4: damage severity（刚度折减比例）
%   5: max(damageIndex)（该工况损伤指标最大值）

nCases = size(caseSummary, 1);      % 损伤工况总数
nModes = params.nModes;             % 每个工况保留的模态数
nDof = healthy.nDof;                % 全系统自由度数（梁：位移+转角）
wDofs = 1:2:nDof;                   % 位移自由度索引（奇数号 DOF）

fprintf("\nPOD baseline analysis\n");
fprintf("Loaded dataset: %s\n", datasetFile);
fprintf("Damage cases      : %d\n", nCases);
fprintf("Modes per case    : %d\n", nModes);
fprintf("Total DOFs        : %d\n", nDof);
fprintf("Displacement DOFs : %d\n", numel(wDofs));

%% 1. 重建全自由度快照矩阵 Xfull
% 为什么要重建：
%   数据集里保存的 X 是“位移自由度下的模态快照”，
%   但是模态应变能损伤指标的计算需要“全自由度模态”（含转角自由度）。
%   因此这里用损伤位置和损伤程度重新装配损伤梁，再求模态，得到 Xfull。
%
% 快照矩阵定义：
%   Xfull(:, k) = 第 k 个模态快照（全自由度）
%   其中所有损伤工况、所有模态依次排成列。

Xfull = zeros(nDof, nCases * nModes);
Xdisp = zeros(numel(wDofs), nCases * nModes);

% 保存每个工况对应的全自由度模态矩阵，后面做损伤指标误差时要按工况取回
PhiCaseTrue = cell(nCases, 1);

for caseId = 1:nCases
    % 从 caseSummary 里取出当前工况的损伤信息
    damage.element = round(caseSummary(caseId, 2));
    damage.elements = damage.element;
    damage.xOverL = caseSummary(caseId, 3);
    damage.severity = caseSummary(caseId, 4);

    % 重新装配当前损伤工况对应的有限元模型
    damaged = assembleCantileverEB(params, damage);

    % 求前 nModes 阶模态
    [PhiDFree, ~] = solveModes(damaged.Kff, damaged.Mff, nModes);

    % 将“自由自由度模态”扩展回“全自由度模态”
    PhiD = expandFreeModes(PhiDFree, damaged.freeDofs, damaged.nDof);

    % 对齐模态符号
    % 说明：
    %   模态本身存在正负号不唯一的问题，+phi 和 -phi 是同一个模态。
    %   为了让不同工况的模态快照方向一致，需要和健康模态做符号对齐。
    PhiD = alignModeSigns(PhiH, PhiD);

    % 保存当前工况的完整模态矩阵（后面评估 damage indicator 时要用）
    PhiCaseTrue{caseId} = PhiD;

    % 将当前工况的模态写入总快照矩阵
    cols = (caseId - 1) * nModes + (1:nModes);
    Xfull(:, cols) = PhiD;
    Xdisp(:, cols) = PhiD(wDofs, :);
end

fprintf("Reconstructed full snapshot matrix size: %d x %d\n", size(Xfull, 1), size(Xfull, 2));

%% 2. 对全自由度快照矩阵做普通 POD（SVD）
% 普通 POD 的核心就是：
%   Xfull = U * S * V'
% 如果只保留前 r 个奇异向量，那么 POD 基就是 U(:,1:r)
%
% 这里不做均值中心化，直接使用经典快照 POD。
% 对于当前问题，快照本身就是各工况下的模态向量，直接 SVD 是合理的。
[U, S, ~] = svd(Xfull, "econ");
singularValues = diag(S);

% 累积能量，用于观察前几个 POD 模态能量占比
cumEnergy = cumsum(singularValues .^ 2) ./ sum(singularValues .^ 2);

% 选取要测试的降阶维数 r
candidateRanks = [1:10, 12, 15, 20, 25, 30];
rList = candidateRanks(candidateRanks <= size(U, 2));
nRanks = numel(rList);

%% 3. 在不同 r 下做重构，并评估误差
% 需要评估的量：
%   (1) 全自由度快照重构误差
%   (2) 位移自由度快照重构误差
%   (3) damage indicator 平均误差
%   (4) damage indicator 最大误差
%   (5) 由 damage indicator 峰值位置得到的定位准确率

reconErrFull = zeros(nRanks, 1);
reconErrDisp = zeros(nRanks, 1);
diErrMean = zeros(nRanks, 1);
diErrMax = zeros(nRanks, 1);
locAccuracy = zeros(nRanks, 1);

% 为了后面画“不同 r 下某一工况的 damage indicator 曲线”，
% 这里额外保存一个代表性工况的结果。
demoCaseId = find(abs(caseSummary(:, 3) - 0.45) == min(abs(caseSummary(:, 3) - 0.45)), 1);
demoCase = struct();
demoCase.caseId = demoCaseId;
demoCase.trueElement = round(caseSummary(demoCaseId, 2));
demoCase.severity = caseSummary(demoCaseId, 4);
demoCase.trueDI = damageIndicatorsTrue(:, demoCaseId);
demoCase.predDI = cell(nRanks, 1);

for iRank = 1:nRanks
    r = rList(iRank);

    % 取前 r 个 POD 基
    Ur = U(:, 1:r);

    % 将所有快照投影到 r 维 POD 子空间，再重构回来
    % 这一步就是普通 POD 的截断重构
    Xhat = Ur * (Ur' * Xfull);

    % ------------------------
    % (1) 计算全自由度重构误差
    % ------------------------
    reconErrFull(iRank) = norm(Xfull - Xhat, "fro") / norm(Xfull, "fro");

    % ------------------------
    % (2) 计算位移自由度重构误差
    % ------------------------
    XhatDisp = Xhat(wDofs, :);
    reconErrDisp(iRank) = norm(Xdisp - XhatDisp, "fro") / norm(Xdisp, "fro");

    % ------------------------
    % (3)(4)(5) 对每个损伤工况计算 damage indicator 误差与定位准确率
    % ------------------------
    diErrCase = zeros(nCases, 1);
    locHitCase = zeros(nCases, 1);

    for caseId = 1:nCases
        cols = (caseId - 1) * nModes + (1:nModes);

        % 取出当前工况真实模态与 POD 重构模态
        PhiTrue = PhiCaseTrue{caseId};
        PhiHat = Xhat(:, cols);

        % 再做一次符号对齐，让投影后的模态和真实模态方向一致。
        % 说明：
        %   虽然模态应变能本身对正负号不敏感，但为了后续扩展分析，
        %   这里仍然统一做一下对齐。
        PhiHat = alignModeSigns(PhiTrue, PhiHat);

        % 用“健康模型 + 健康模态 + 重构模态”重新计算 damage indicator
        [~, ~, diHat] = modalStrainEnergyIndex(healthy, PhiH, PhiHat, nModes);

        % 真实 damage indicator 已经在数据集中存好了，直接读取
        diTrue = damageIndicatorsTrue(:, caseId);

        % 相对误差
        diErrCase(caseId) = norm(diTrue - diHat) / (norm(diTrue) + eps);

        % 损伤定位是否命中：
        % 这里使用最简单的规则：damage indicator 最大的单元，作为预测损伤单元
        [~, predElem] = max(diHat);
        trueElem = round(caseSummary(caseId, 2));
        locHitCase(caseId) = double(predElem == trueElem);

        % 保存代表性工况的曲线，后面作图
        if caseId == demoCaseId
            demoCase.predDI{iRank} = diHat;
        end
    end

    diErrMean(iRank) = mean(diErrCase);
    diErrMax(iRank) = max(diErrCase);
    locAccuracy(iRank) = mean(locHitCase);
end

%% 4. 结果整理成表格，并保存
resultTable = table( ...
    rList(:), ...
    reconErrFull(:), ...
    reconErrDisp(:), ...
    diErrMean(:), ...
    diErrMax(:), ...
    locAccuracy(:), ...
    'VariableNames', { ...
    'rank_r', ...
    'recon_err_full', ...
    'recon_err_disp', ...
    'damage_indicator_err_mean', ...
    'damage_indicator_err_max', ...
    'location_accuracy'});

save(fullfile(outDir, "pod_baseline_results.mat"), ...
    "params", "healthy", "PhiH", "caseSummary", "Xfull", "Xdisp", ...
    "U", "S", "singularValues", "cumEnergy", "rList", ...
    "reconErrFull", "reconErrDisp", "diErrMean", "diErrMax", ...
    "locAccuracy", "resultTable", "demoCase");

writetable(resultTable, fullfile(outDir, "pod_baseline_summary.csv"));

%% 5. 结果打印到命令行，方便你快速看
fprintf("\nPOD baseline summary\n");
disp(resultTable);

%% 6. 画图 1：奇异值衰减
fig = figure("Color", "w", "Name", "Singular value decay");
semilogy(1:numel(singularValues), singularValues, "o-", "LineWidth", 1.2);
grid on;
xlabel("POD mode index");
ylabel("Singular value (log scale)");
title("Singular value decay of full modal snapshot matrix");
saveas(fig, fullfile(outDir, "singular_value_decay.png"));

%% 7. 画图 2：累积能量曲线
fig = figure("Color", "w", "Name", "Cumulative energy");
plot(1:numel(cumEnergy), cumEnergy, "o-", "LineWidth", 1.2);
grid on;
xlabel("Number of retained POD modes");
ylabel("Cumulative energy ratio");
title("Cumulative POD energy");
ylim([0, 1.01]);
saveas(fig, fullfile(outDir, "cumulative_energy.png"));

%% 8. 画图 3：重构误差 vs r
fig = figure("Color", "w", "Name", "Reconstruction error");
plot(rList, reconErrFull, "-o", "LineWidth", 1.2); hold on;
plot(rList, reconErrDisp, "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Relative reconstruction error");
title("POD reconstruction error");
legend("Full DOFs", "Displacement DOFs", "Location", "northeast");
saveas(fig, fullfile(outDir, "reconstruction_error_vs_rank.png"));

%% 9. 画图 4：损伤指标误差 vs r
fig = figure("Color", "w", "Name", "Damage indicator error");
plot(rList, diErrMean, "-o", "LineWidth", 1.2); hold on;
plot(rList, diErrMax, "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Relative error");
title("Damage-indicator error under standard POD");
legend("Mean error", "Max error", "Location", "northeast");
saveas(fig, fullfile(outDir, "damage_indicator_error_vs_rank.png"));

%% 10. 画图 5：定位准确率 vs r
fig = figure("Color", "w", "Name", "Localization accuracy");
plot(rList, locAccuracy, "-o", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Accuracy");
title("Damage localization accuracy based on max DI element");
ylim([0, 1.05]);
saveas(fig, fullfile(outDir, "location_accuracy_vs_rank.png"));

%% 11. 画图 6：代表性工况下的 DI 曲线对比
fig = figure("Color", "w", "Name", "Representative case DI");
plot(healthy.elemCenters / params.L, demoCase.trueDI, "k-", "LineWidth", 2.0); hold on;

% 只挑几个典型 r 画出来，避免图太乱
showRanks = [3, 5, 8, 15];
showRanks = showRanks(ismember(showRanks, rList));
colors = lines(numel(showRanks));

for i = 1:numel(showRanks)
    idx = find(rList == showRanks(i), 1);
    plot(healthy.elemCenters / params.L, demoCase.predDI{idx}, "--", ...
        "Color", colors(i, :), "LineWidth", 1.2);
end

xline(caseSummary(demoCase.caseId, 3), "r:", "LineWidth", 1.4);
grid on;
xlabel("Element center x/L");
ylabel("Normalized damage indicator");
title(sprintf("Representative case: element %d, severity %.1f%%", ...
    demoCase.trueElement, 100 * demoCase.severity));

legendEntries = ["True DI"];
for i = 1:numel(showRanks)
    legendEntries(end + 1) = sprintf("POD reconstruction, r = %d", showRanks(i));
end
legendEntries(end + 1) = "True damage location";
legend(legendEntries, "Location", "best");
saveas(fig, fullfile(outDir, "representative_case_damage_indicator.png"));

fprintf("\nPOD baseline results saved to:\n%s\n", outDir);
fprintf("建议你先重点看这两个图：\n");
fprintf("1) reconstruction_error_vs_rank.png\n");
fprintf("2) damage_indicator_error_vs_rank.png\n");
fprintf("如果发现重构误差下降很快，但损伤指标误差下降较慢，\n");
fprintf("那就说明普通 POD 确实不一定适合 SHM 任务，这正是你论文的动机。\n");
