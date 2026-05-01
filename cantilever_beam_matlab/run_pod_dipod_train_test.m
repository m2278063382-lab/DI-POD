%RUN_POD_DIPOD_TRAIN_TEST
% -------------------------------------------------------------------------
% 这个脚本比前两个 baseline 更接近“论文实验”。
%
% 前面的问题：
%   run_pod_baseline.m 和 run_dipod_baseline.m 基本是在同一批损伤工况上
%   训练和评价，所以普通 POD 占了很大便宜。结果里 DI-POD 和 POD 很接近，
%   这是合理的，但论文说服力不足。
%
% 本脚本做了三个更严格的改动：
%
%   1) 训练/验证/测试分离
%      - 训练集：只包含部分损伤位置和中等/较大损伤程度；
%      - 测试集：使用训练中没有见过的损伤位置，并包含 1%、3%、7% 小损伤。
%
%   2) DI-POD 改为“曲率增强加权 POD”
%      普通 POD 目标：
%          min ||X - X_hat||^2
%
%      DI-POD 目标：
%          min ||X - X_hat||^2 + lambda * ||B X - B X_hat||^2
%
%      其中 B 是梁单元中心曲率算子。曲率/应变能对局部损伤更敏感，
%      因此这个版本比“简单加入模态差值”的 DI-POD 更符合论文创新点。
%
%   3) 加入稀疏传感器重构
%      真实 SHM 不可能测全场模态，所以本脚本还比较：
%          全场投影评价
%          3/5/8 个位移传感器下的全场重构与损伤定位
%
% 你应该重点看：
%   results/pod_dipod_train_test/pod_vs_dipod_full_projection.csv
%   results/pod_dipod_train_test/sparse_sensor_summary.csv
%   results/pod_dipod_train_test/di_error_full_projection.png
%   results/pod_dipod_train_test/sparse_sensor_di_error.png
% -------------------------------------------------------------------------

clear; clc; close all;
rng(7); % 固定随机种子，保证噪声实验可重复

%% 0. 路径和输出文件夹
rootDir = fileparts(mfilename("fullpath"));
outDir = fullfile(rootDir, "results", "pod_dipod_train_test");
if ~exist(outDir, "dir")
    mkdir(outDir);
end

%% 1. 悬臂梁有限元参数
% 这些参数和前面脚本保持一致，方便对比。
params.L = 1.0;          % 梁长 [m]
params.b = 0.02;         % 截面宽度 [m]
params.h = 0.005;        % 截面高度 [m]
params.E = 70e9;         % 杨氏模量 [Pa]
params.rho = 2700;       % 密度 [kg/m^3]
params.nElem = 60;       % 单元数
params.nModes = 6;       % 每个工况提取前 6 阶模态

% 健康结构
healthy = assembleCantileverEB(params, []);
[PhiHFree, freqH] = solveModes(healthy.Kff, healthy.Mff, params.nModes);
PhiH = expandFreeModes(PhiHFree, healthy.freeDofs, healthy.nDof);

%% 2. 训练/验证/测试损伤工况设计
% 训练集：
%   只包含部分损伤位置，且不包含很小损伤。
% 验证集：
%   用来选择 DI-POD 中 lambda 的值。
% 测试集：
%   损伤位置与训练集错开，同时包含小损伤。
%
% 这样设计的目的：
%   不让普通 POD 在测试时“见过所有损伤情况”，更接近真实 SHM 场景。

trainLocations = [0.15, 0.35, 0.55];
valLocations = [0.75];
testLocations = [0.25, 0.45, 0.65, 0.85];

trainSeverities = [0.05, 0.10, 0.20, 0.30];
valSeverities = [0.05, 0.10, 0.20, 0.30];
testSeverities = [0.01, 0.03, 0.07, 0.15, 0.25];

% 生成训练、验证、测试工况。
% includeHealthy = true 表示把健康模态也放进基构造数据中。
trainSet = buildBeamCaseSet(params, healthy, PhiH, trainLocations, trainSeverities, true);
valSet = buildBeamCaseSet(params, healthy, PhiH, valLocations, valSeverities, false);
testSet = buildBeamCaseSet(params, healthy, PhiH, testLocations, testSeverities, false);

% 最终训练集 = 训练集 + 验证集。
% 先用训练集选择 lambda，再用训练+验证重建最终 POD/DI-POD 基。
finalTrainSet = mergeCaseSets(trainSet, valSet);

fprintf("\nTrain/test POD vs DI-POD experiment\n");
fprintf("Training cases   : %d\n", trainSet.nCases);
fprintf("Validation cases : %d\n", valSet.nCases);
fprintf("Test cases       : %d\n", testSet.nCases);
fprintf("Modes per case   : %d\n", params.nModes);
fprintf("Full DOFs        : %d\n", healthy.nDof);

%% 3. 构造曲率算子 B
% 对 Euler-Bernoulli 梁，单元中心曲率可以近似写为：
%
%   kappa_e = (theta_{e+1} - theta_e) / le
%
% 因此 B * phi 可以得到每个单元中心的曲率。
% 损伤会改变局部曲率/应变能分布，所以 B 是一个损伤敏感算子。
B = buildCurvatureOperator(healthy);

% 对 B 做尺度归一化：
%   直接使用 B 时，曲率量纲和位移/转角不同，数值尺度也不同。
%   这里把 ||B X||_F 缩放到和 ||X||_F 同量级，方便 lambda 有明确意义。
Bscaled = scaleFeatureOperator(B, trainSet.Xfull);

%% 4. 目标函数驱动的 DI-POD
% 旧版本只是固定一个加权内积：
%     ||X-Xhat||^2 + lambda ||BX-BXhat||^2
% 这个目标仍然偏“重构”，没有直接把损伤定位和 DI 误差放进目标函数。
%
% 新版本改成“候选基字典 + 贪婪目标函数选基”：
%   候选基来源：
%     1) 普通 POD 响应基；
%     2) 多个 lambda 下的曲率增强加权 POD 基；
%     3) 损伤扰动残差基 Phi_damaged - Phi_healthy。
%
%   每一步选入一个候选基，使验证集上的目标函数最小：
%     J = w_DI * DI_error
%       + w_loc * (1 - localization_accuracy)
%       + w_rec * reconstruction_error
%       + w_curv * curvature_error
%
% 这样 DI-POD 的目标函数就直接服务于 SHM，而不是只服务于全场重构。
%% 5. 用训练集构造 POD 和目标函数 DI-POD 基
rList = [3, 5, 6, 7, 8, 10, 12, 15, 20];
rList = rList(rList <= size(finalTrainSet.Xfull, 2));
maxRank = max(rList);

% 严格训练/验证/测试分离：
%   basisTrainSet 用来构造候选基；
%   valSet 用来按目标函数选基；
%   testSet 只用于最终报告。
basisTrainSet = trainSet;

% ========================= 方法对比说明 =========================
% 普通 POD 和本文 DI-POD 的根本区别不在“是否做降阶”，而在“降阶基到底为谁服务”：
%
%   普通 POD：
%       目标是最小化全场响应重构误差，谁能更好重构 X，就保留谁。
%       它更像“压缩响应信息”，并不保证对损伤识别最敏感。
%
%   DI-POD：
%       目标是面向结构健康监测任务来选基。
%       除了响应重构，还把损伤指标误差、曲率特征、稀疏传感器重构、
%       soft/centroid 连续定位误差都纳入选基目标。
%
% 因此，本文创新点不是“又做了一次 POD”，而是把 POD 的选基准则
% 从“面向重构”改成了“面向损伤识别任务”。
% ===============================================================

% 普通 POD：只用训练集构造，作为公平基线。
WPOD = eye(healthy.nDof);
UPOD = computeWeightedPOD(basisTrainSet.Xfull, WPOD, maxRank);

% 目标函数 DI-POD：用验证集上的 SHM 目标函数贪婪选基。
candidateLambdaList = [0.03, 0.1, 0.3, 1, 3, 10, 30];

% 创新点 1：
%   普通 POD 只有一个目标：响应重构误差最小。
%   这里的 DI-POD 改成“多目标任务驱动选基”：
%       wDI      -> 关注损伤指标 DI 的保持能力；
%       wSoftLoc -> 关注连续损伤定位误差；
%       wCurv    -> 关注曲率/应变能等局部损伤敏感特征；
%       wSparse  -> 关注稀疏传感器条件下的可重构性；
%       wRecon   -> 保证基本响应重构不过度失真。
objectiveWeights.wDI = 1.0;
objectiveWeights.wLoc = 0.0;
objectiveWeights.wSoftLoc = 2.0;
objectiveWeights.wRecon = 0.05;
objectiveWeights.wCurv = 0.25;
objectiveWeights.wSparse = 0.30;

% soft/centroid 定位参数：
%   p 越大，soft-argmax 越接近传统 argmax；
%   p 越小，越接近整条 DI 曲线的质心。
% 这里取 p=4，兼顾局部峰值敏感性和连续稳定性。
%
% 创新点 2：
%   普通 POD 不显式优化损伤位置。
%   本文不再只看离散 argmax 命中，而是引入 soft/centroid 连续定位，
%   让选基过程直接对“损伤位置是否靠近真实位置”负责。
evalOptions.softLocPower = 4;

% 目标函数中加入稀疏传感器重构误差。
% 这里不用 S3，因为 3 个传感器对 6 阶以上 ROM 天然欠定，容易让目标函数
% 过度偏向传感器反演而牺牲物理响应。S5/S8 更适合作为选基约束。
%
% 创新点 3：
%   普通 POD 默认假设能看到完整场信息。
%   本文把“稀疏传感器下是否还能重构出有效损伤信息”提前写进选基目标，
%   这是更贴近真实 SHM 场景的一步。
objectiveSensorLayouts = { ...
    [0.15, 0.35, 0.55, 0.75, 0.95], ...
    [0.10, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95]};

[UDIPOD, objectiveInfo] = computeObjectiveDIPOD( ...
    basisTrainSet, valSet, healthy, PhiH, Bscaled, maxRank, ...
    candidateLambdaList, objectiveWeights, objectiveSensorLayouts, evalOptions);

% 目标函数选出来的 UDIPOD 已经是欧氏正交基，后续用普通正交投影。
WDIPOD = eye(healthy.nDof);

objectiveTable = table( ...
    (1:maxRank).', ...
    objectiveInfo.selectedCandidate(:), ...
    objectiveInfo.bestScore(:), ...
    objectiveInfo.validationDIErr(:), ...
    objectiveInfo.validationLocAcc(:), ...
    objectiveInfo.validationLocAccPm2(:), ...
    objectiveInfo.validationLocErrorMean(:), ...
    objectiveInfo.validationSoftLocErrorMean(:), ...
    objectiveInfo.validationReconErr(:), ...
    objectiveInfo.validationCurvErr(:), ...
    objectiveInfo.validationSparseErr(:), ...
    'VariableNames', {'rank_r', 'selected_candidate', 'objective_score', ...
    'validation_di_err', 'validation_location_accuracy', ...
    'validation_location_accuracy_pm2', 'validation_location_error_mean', ...
    'validation_soft_location_error_mean', ...
    'validation_recon_err', 'validation_curvature_err', ...
    'validation_sparse_sensor_recon_err'});
writetable(objectiveTable, fullfile(outDir, "objective_dipod_selection.csv"));

%% 6. 全场投影测试：只看基本身是否能泛化到未见损伤
podFull = evaluateBasisOverRanks(UPOD, WPOD, rList, testSet, healthy, PhiH, evalOptions);
dipodFull = evaluateBasisOverRanks(UDIPOD, WDIPOD, rList, testSet, healthy, PhiH, evalOptions);

fullProjectionTable = table( ...
    rList(:), ...
    podFull.reconErrFull(:), dipodFull.reconErrFull(:), ...
    podFull.reconErrDisp(:), dipodFull.reconErrDisp(:), ...
    podFull.diErrMean(:), dipodFull.diErrMean(:), ...
    (podFull.diErrMean(:) - dipodFull.diErrMean(:)) ./ (podFull.diErrMean(:) + eps), ...
    podFull.locAccuracy(:), dipodFull.locAccuracy(:), ...
    dipodFull.locAccuracy(:) - podFull.locAccuracy(:), ...
    podFull.locAccuracyPm1(:), dipodFull.locAccuracyPm1(:), ...
    podFull.locAccuracyPm2(:), dipodFull.locAccuracyPm2(:), ...
    podFull.locAccuracyPm3(:), dipodFull.locAccuracyPm3(:), ...
    podFull.locErrorMean(:), dipodFull.locErrorMean(:), ...
    podFull.softLocErrorMean(:), dipodFull.softLocErrorMean(:), ...
    'VariableNames', { ...
    'rank_r', ...
    'pod_recon_err_full', 'dipod_recon_err_full', ...
    'pod_recon_err_disp', 'dipod_recon_err_disp', ...
    'pod_di_err_mean', 'dipod_di_err_mean', ...
    'di_err_improvement', ...
    'pod_location_accuracy', 'dipod_location_accuracy', ...
    'location_accuracy_improvement', ...
    'pod_location_accuracy_pm1', 'dipod_location_accuracy_pm1', ...
    'pod_location_accuracy_pm2', 'dipod_location_accuracy_pm2', ...
    'pod_location_accuracy_pm3', 'dipod_location_accuracy_pm3', ...
    'pod_location_error_mean', 'dipod_location_error_mean', ...
    'pod_soft_location_error_mean', 'dipod_soft_location_error_mean'});

writetable(fullProjectionTable, fullfile(outDir, "pod_vs_dipod_full_projection.csv"));

%% 7. 稀疏传感器测试
% 真实 SHM 中只有少量测点。这里用 3/5/8 个位移传感器从测试模态中
% 反演 POD/DI-POD 系数，再重构全场模态并计算损伤指标。
sensorLayouts = struct();
sensorLayouts(1).name = "S3";
sensorLayouts(1).xOverL = [0.25, 0.50, 0.75];
sensorLayouts(2).name = "S5";
sensorLayouts(2).xOverL = [0.15, 0.35, 0.55, 0.75, 0.95];
sensorLayouts(3).name = "S8";
sensorLayouts(3).xOverL = [0.10, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95];

noiseLevels = [0, 0.01, 0.03, 0.05];
rSparseList = [5, 6, 8, 10, 12];
rSparseList = rSparseList(rSparseList <= maxRank);

rows = [];
rowId = 0;

for iSensor = 1:numel(sensorLayouts)
    C = buildDisplacementSensorMatrix(healthy, sensorLayouts(iSensor).xOverL);

    for iNoise = 1:numel(noiseLevels)
        noiseLevel = noiseLevels(iNoise);

        for iRank = 1:numel(rSparseList)
            r = rSparseList(iRank);

            podSparse = evaluateBasisSparseSensors( ...
                UPOD(:, 1:r), C, testSet, healthy, PhiH, noiseLevel, evalOptions);

            dipodSparse = evaluateBasisSparseSensors( ...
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
            rows(rowId).di_err_improvement = ...
                (podSparse.diErrMean - dipodSparse.diErrMean) / (podSparse.diErrMean + eps);
            rows(rowId).pod_location_accuracy = podSparse.locAccuracy;
            rows(rowId).dipod_location_accuracy = dipodSparse.locAccuracy;
            rows(rowId).location_accuracy_improvement = ...
                dipodSparse.locAccuracy - podSparse.locAccuracy;
            rows(rowId).pod_location_accuracy_pm1 = podSparse.locAccuracyPm1;
            rows(rowId).dipod_location_accuracy_pm1 = dipodSparse.locAccuracyPm1;
            rows(rowId).pod_location_accuracy_pm2 = podSparse.locAccuracyPm2;
            rows(rowId).dipod_location_accuracy_pm2 = dipodSparse.locAccuracyPm2;
            rows(rowId).pod_location_accuracy_pm3 = podSparse.locAccuracyPm3;
            rows(rowId).dipod_location_accuracy_pm3 = dipodSparse.locAccuracyPm3;
            rows(rowId).pod_location_error_mean = podSparse.locErrorMean;
            rows(rowId).dipod_location_error_mean = dipodSparse.locErrorMean;
            rows(rowId).pod_soft_location_error_mean = podSparse.softLocErrorMean;
            rows(rowId).dipod_soft_location_error_mean = dipodSparse.softLocErrorMean;
        end
    end
end

sparseTable = struct2table(rows);
writetable(sparseTable, fullfile(outDir, "sparse_sensor_summary.csv"));

%% 8. Ablation study: objective terms
% 固定 r=8 是因为前 6 个基保留主响应 POD，r=8 开始体现损伤敏感基的作用。
% 稀疏传感器消融使用 S5、3% 噪声，避免 S3 欠定问题过强地干扰结论。
ablationRank = min(8, maxRank);
ablationNoise = 0.03;
ablationSensorName = "S5";
ablationSensorId = find([sensorLayouts.name] == ablationSensorName, 1);
if isempty(ablationSensorId)
    ablationSensorId = 2;
end
ablationC = buildDisplacementSensorMatrix(healthy, sensorLayouts(ablationSensorId).xOverL);
ablationConfigs = buildAblationConfigs(objectiveWeights);

podAblFull = evaluateBasisFullProjection(UPOD, WPOD, ablationRank, testSet, healthy, PhiH, evalOptions);
podAblSparse = evaluateBasisSparseSensors( ...
    UPOD(:, 1:ablationRank), ablationC, testSet, healthy, PhiH, ablationNoise, evalOptions);

ablationRows = makeAblationRow( ...
    "POD", ablationRank, ablationNoise, ablationSensorName, ...
    podAblFull, podAblSparse, NaN);

for iAbl = 1:numel(ablationConfigs)
    cfg = ablationConfigs(iAbl);

    if cfg.isMain
        Uabl = UDIPOD;
        infoAbl = objectiveInfo;
    else
        [Uabl, infoAbl] = computeObjectiveDIPOD( ...
            basisTrainSet, valSet, healthy, PhiH, Bscaled, maxRank, ...
            candidateLambdaList, cfg.weights, objectiveSensorLayouts, evalOptions);
    end

    ablFull = evaluateBasisFullProjection(Uabl, eye(healthy.nDof), ...
        ablationRank, testSet, healthy, PhiH, evalOptions);
    ablSparse = evaluateBasisSparseSensors( ...
        Uabl(:, 1:ablationRank), ablationC, testSet, healthy, PhiH, ablationNoise, evalOptions);

    ablationRows(end + 1) = makeAblationRow( ...
        cfg.name, ablationRank, ablationNoise, ablationSensorName, ...
        ablFull, ablSparse, infoAbl.bestScore(ablationRank));
end

ablationTable = struct2table(ablationRows);
writetable(ablationTable, fullfile(outDir, "ablation_summary.csv"));

%% 8. 保存全部数值结果
save(fullfile(outDir, "pod_dipod_train_test_results.mat"), ...
    "params", "healthy", "PhiH", "freqH", ...
    "trainSet", "valSet", "testSet", "finalTrainSet", "basisTrainSet", ...
    "B", "Bscaled", "candidateLambdaList", "objectiveWeights", "objectiveSensorLayouts", ...
    "evalOptions", ...
    "objectiveInfo", "objectiveTable", ...
    "rList", "UPOD", "UDIPOD", "WPOD", "WDIPOD", ...
    "podFull", "dipodFull", "fullProjectionTable", ...
    "sensorLayouts", "noiseLevels", "rSparseList", "sparseTable", ...
    "ablationRank", "ablationNoise", "ablationSensorName", "ablationConfigs", "ablationTable");

%% 9. 命令行输出关键结果
fprintf("\nFull-projection test summary\n");
disp(fullProjectionTable);

fprintf("\nSparse-sensor summary preview\n");
disp(sparseTable(1:min(12, height(sparseTable)), :));

fprintf("\nAblation summary\n");
disp(ablationTable);

%% 10. 画图：目标函数选基过程
fig = figure("Color", "w", "Name", "Objective DI-POD selection");
yyaxis left;
plot(1:maxRank, objectiveInfo.validationDIErr, "-o", "LineWidth", 1.2);
ylabel("Validation mean DI error");
yyaxis right;
plot(1:maxRank, objectiveInfo.validationSoftLocErrorMean, "-s", "LineWidth", 1.2);
ylabel("Validation soft location error");
grid on;
xlabel("Selected basis size r");
title("Objective-driven DI-POD greedy selection");
saveas(fig, fullfile(outDir, "objective_dipod_selection.png"));

%% 11. 画图：全场投影下的损伤指标误差
fig = figure("Color", "w", "Name", "Full projection DI error");
plot(rList, podFull.diErrMean, "-o", "LineWidth", 1.2); hold on;
plot(rList, dipodFull.diErrMean, "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Mean relative damage-indicator error");
title("Unseen test cases: full-projection DI error");
legend("POD", "DI-POD", "Location", "northeast");
saveas(fig, fullfile(outDir, "di_error_full_projection.png"));

%% 12. 画图：全场投影下的定位准确率
fig = figure("Color", "w", "Name", "Full projection localization");
plot(rList, podFull.locAccuracy, "-o", "LineWidth", 1.2); hold on;
plot(rList, dipodFull.locAccuracy, "-s", "LineWidth", 1.2);
plot(rList, podFull.locAccuracyPm2, "--o", "LineWidth", 1.2);
plot(rList, dipodFull.locAccuracyPm2, "--s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Localization accuracy");
title("Unseen test cases: full-projection localization");
ylim([0, 1.05]);
legend("POD exact", "DI-POD exact", "POD \pm2", "DI-POD \pm2", "Location", "southeast");
saveas(fig, fullfile(outDir, "localization_full_projection.png"));

fig = figure("Color", "w", "Name", "Full projection localization error");
plot(rList, podFull.locErrorMean, "-o", "LineWidth", 1.2); hold on;
plot(rList, dipodFull.locErrorMean, "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Mean normalized localization error");
title("Unseen test cases: mean localization distance error");
legend("POD", "DI-POD", "Location", "northeast");
saveas(fig, fullfile(outDir, "localization_error_full_projection.png"));

fig = figure("Color", "w", "Name", "Full projection soft localization error");
plot(rList, podFull.softLocErrorMean, "-o", "LineWidth", 1.2); hold on;
plot(rList, dipodFull.softLocErrorMean, "-s", "LineWidth", 1.2);
grid on;
xlabel("Retained rank r");
ylabel("Mean soft location error");
title(sprintf("Soft-argmax/centroid localization error, p = %g", evalOptions.softLocPower));
legend("POD", "DI-POD", "Location", "northeast");
saveas(fig, fullfile(outDir, "soft_location_error_full_projection.png"));

%% 13. 画图：稀疏传感器下的代表性结果
% 这里固定 noise=3%, r=8，比较不同传感器数量。
% 前 6 个基固定为主响应 POD，r=8 开始加入目标函数选出的损伤敏感基，
% 因此 r=8 更能反映“稀疏传感器误差进入目标函数”后的影响。
noiseToPlot = 0.03;
rToPlot = 8;
mask = sparseTable.noise_level == noiseToPlot & sparseTable.rank_r == rToPlot;
plotTable = sparseTable(mask, :);

fig = figure("Color", "w", "Name", "Sparse sensor DI error");
bar(categorical(plotTable.sensor_layout), ...
    [plotTable.pod_di_err_mean, plotTable.dipod_di_err_mean]);
grid on;
ylabel("Mean relative DI error");
title(sprintf("Sparse sensors: noise %.0f%%, r = %d", 100 * noiseToPlot, rToPlot));
legend("POD", "DI-POD", "Location", "best");
saveas(fig, fullfile(outDir, "sparse_sensor_di_error.png"));

fig = figure("Color", "w", "Name", "Sparse sensor localization");
bar(categorical(plotTable.sensor_layout), ...
    [plotTable.pod_location_accuracy, plotTable.dipod_location_accuracy]);
grid on;
ylabel("Localization accuracy");
ylim([0, 1.05]);
title(sprintf("Sparse sensors: noise %.0f%%, r = %d", 100 * noiseToPlot, rToPlot));
legend("POD", "DI-POD", "Location", "best");
saveas(fig, fullfile(outDir, "sparse_sensor_localization.png"));

fig = figure("Color", "w", "Name", "Sparse sensor pm2 localization");
bar(categorical(plotTable.sensor_layout), ...
    [plotTable.pod_location_accuracy_pm2, plotTable.dipod_location_accuracy_pm2]);
grid on;
ylabel("\pm2-element localization accuracy");
ylim([0, 1.05]);
title(sprintf("Sparse sensors: \\pm2 accuracy, noise %.0f%%, r = %d", 100 * noiseToPlot, rToPlot));
legend("POD", "DI-POD", "Location", "best");
saveas(fig, fullfile(outDir, "sparse_sensor_localization_pm2.png"));

fig = figure("Color", "w", "Name", "Sparse sensor localization error");
bar(categorical(plotTable.sensor_layout), ...
    [plotTable.pod_location_error_mean, plotTable.dipod_location_error_mean]);
grid on;
ylabel("Mean normalized localization error");
title(sprintf("Sparse sensors: mean location error, noise %.0f%%, r = %d", 100 * noiseToPlot, rToPlot));
legend("POD", "DI-POD", "Location", "best");
saveas(fig, fullfile(outDir, "sparse_sensor_location_error.png"));

fig = figure("Color", "w", "Name", "Sparse sensor soft localization error");
bar(categorical(plotTable.sensor_layout), ...
    [plotTable.pod_soft_location_error_mean, plotTable.dipod_soft_location_error_mean]);
grid on;
ylabel("Mean soft location error");
title(sprintf("Sparse sensors: soft location error, noise %.0f%%, r = %d", 100 * noiseToPlot, rToPlot));
legend("POD", "DI-POD", "Location", "best");
saveas(fig, fullfile(outDir, "sparse_sensor_soft_location_error.png"));

%% 14. Ablation plots
ablationLabels = categorical(ablationTable.method);
ablationLabels = reordercats(ablationLabels, ablationTable.method);

fig = figure("Color", "w", "Name", "Ablation DI error");
bar(ablationLabels, ...
    [ablationTable.full_di_err_mean, ablationTable.sparse_di_err_mean]);
grid on;
ylabel("Mean relative DI error");
title(sprintf("Ablation study: DI error, r = %d", ablationRank));
legend("Full projection", sprintf("Sparse %s, noise %.0f%%", ablationSensorName, 100 * ablationNoise), ...
    "Location", "best");
xtickangle(25);
saveas(fig, fullfile(outDir, "ablation_di_error.png"));

fig = figure("Color", "w", "Name", "Ablation soft location error");
bar(ablationLabels, ...
    [ablationTable.full_soft_location_error_mean, ablationTable.sparse_soft_location_error_mean]);
grid on;
ylabel("Mean soft location error");
title(sprintf("Ablation study: soft location error, r = %d", ablationRank));
legend("Full projection", sprintf("Sparse %s, noise %.0f%%", ablationSensorName, 100 * ablationNoise), ...
    "Location", "best");
xtickangle(25);
saveas(fig, fullfile(outDir, "ablation_soft_location_error.png"));

%% 14. 画图：代表性小损伤测试工况的 DI 曲线
% 选一个训练集中没有的位置 x/L=0.45、小损伤 1%。
demoCaseId = find(abs(testSet.caseSummary(:, 3) - 0.45) == min(abs(testSet.caseSummary(:, 3) - 0.45)) ...
    & abs(testSet.caseSummary(:, 4) - 0.01) == min(abs(testSet.caseSummary(:, 4) - 0.01)), 1);
if isempty(demoCaseId)
    demoCaseId = 1;
end

rDemo = min(8, maxRank);
diPOD = reconstructAndComputeDI(UPOD(:, 1:rDemo), WPOD, testSet, healthy, PhiH, demoCaseId);
diDIPOD = reconstructAndComputeDI(UDIPOD(:, 1:rDemo), WDIPOD, testSet, healthy, PhiH, demoCaseId);
diTrue = testSet.damageIndicators(:, demoCaseId);

fig = figure("Color", "w", "Name", "Representative unseen small damage");
plot(healthy.elemCenters / params.L, diTrue, "k-", "LineWidth", 1.8); hold on;
plot(healthy.elemCenters / params.L, diPOD, "b--", "LineWidth", 1.2);
plot(healthy.elemCenters / params.L, diDIPOD, "r-.", "LineWidth", 1.2);
xline(testSet.caseSummary(demoCaseId, 3), "m:", "LineWidth", 1.2);
grid on;
xlabel("Element center x/L");
ylabel("Normalized damage indicator");
title(sprintf("Unseen small damage: x/L = %.2f, severity = %.1f%%, r = %d", ...
    testSet.caseSummary(demoCaseId, 3), 100 * testSet.caseSummary(demoCaseId, 4), rDemo));
legend("True DI", "POD", "DI-POD", "True damage", "Location", "best");
saveas(fig, fullfile(outDir, "representative_unseen_small_damage_DI.png"));

fprintf("\nResults saved to:\n%s\n", outDir);
fprintf("建议优先看：\n");
fprintf("1) pod_vs_dipod_full_projection.csv\n");
fprintf("2) sparse_sensor_summary.csv\n");
fprintf("3) di_error_full_projection.png\n");
fprintf("4) sparse_sensor_di_error.png\n");
fprintf("5) ablation_summary.csv\n");
fprintf("6) ablation_soft_location_error.png\n");

%% ========================================================================
% 局部函数
% ========================================================================

function setData = buildBeamCaseSet(params, healthy, PhiH, locations, severities, includeHealthy)
%BUILD BEAM CASE SET
% 根据给定损伤位置和损伤程度，生成一批损伤工况的模态快照和损伤指标。

nDof = healthy.nDof;
wDofs = 1:2:nDof;
nModes = params.nModes;
nCasesDamage = numel(locations) * numel(severities);
nHealthy = double(includeHealthy);
nCasesTotal = nHealthy + nCasesDamage;

Xfull = zeros(nDof, nCasesTotal * nModes);
Xdisp = zeros(numel(wDofs), nCasesTotal * nModes);
PhiCaseTrue = cell(nCasesTotal, 1);
damageIndicators = zeros(params.nElem, nCasesTotal);
caseSummary = zeros(nCasesTotal, 5);

caseId = 0;

if includeHealthy
    caseId = caseId + 1;
    cols = (caseId - 1) * nModes + (1:nModes);
    Xfull(:, cols) = PhiH(:, 1:nModes);
    Xdisp(:, cols) = PhiH(wDofs, 1:nModes);
    PhiCaseTrue{caseId} = PhiH(:, 1:nModes);
    damageIndicators(:, caseId) = zeros(params.nElem, 1);
    caseSummary(caseId, :) = [caseId, 0, 0, 0, 0];
end

for iLoc = 1:numel(locations)
    for iSev = 1:numel(severities)
        caseId = caseId + 1;

        damage.xOverL = locations(iLoc);
        damage.element = nearestElementByLocation(damage.xOverL, params.nElem);
        damage.elements = damage.element;
        damage.severity = severities(iSev);

        damaged = assembleCantileverEB(params, damage);
        [PhiDFree, ~] = solveModes(damaged.Kff, damaged.Mff, nModes);
        PhiD = expandFreeModes(PhiDFree, damaged.freeDofs, damaged.nDof);
        PhiD = alignModeSigns(PhiH, PhiD);

        [~, ~, diTrue] = modalStrainEnergyIndex(healthy, PhiH, PhiD, nModes);

        cols = (caseId - 1) * nModes + (1:nModes);
        Xfull(:, cols) = PhiD;
        Xdisp(:, cols) = PhiD(wDofs, :);
        PhiCaseTrue{caseId} = PhiD;
        damageIndicators(:, caseId) = diTrue;
        caseSummary(caseId, :) = [caseId, damage.element, ...
            healthy.elemCenters(damage.element) / params.L, ...
            damage.severity, max(diTrue)];
    end
end

setData.Xfull = Xfull;
setData.Xdisp = Xdisp;
setData.PhiCaseTrue = PhiCaseTrue;
setData.damageIndicators = damageIndicators;
setData.caseSummary = caseSummary;
setData.nCases = nCasesTotal;
setData.nModes = nModes;
setData.wDofs = wDofs;
end

function merged = mergeCaseSets(a, b)
%MERGECASESETS 合并两个工况集合。

merged = a;
offset = a.nCases;
merged.Xfull = [a.Xfull, b.Xfull];
merged.Xdisp = [a.Xdisp, b.Xdisp];
merged.PhiCaseTrue = [a.PhiCaseTrue; b.PhiCaseTrue];
merged.damageIndicators = [a.damageIndicators, b.damageIndicators];
merged.caseSummary = [a.caseSummary; b.caseSummary];
merged.caseSummary(offset + 1:end, 1) = (offset + 1):(offset + b.nCases);
merged.nCases = a.nCases + b.nCases;
end

function B = buildCurvatureOperator(model)
%BUILDCURVATUREOPERATOR 构造单元中心曲率算子。
%
% 对 Euler-Bernoulli 梁单元，单元中心曲率：
%   kappa_e = (theta_{e+1} - theta_e) / le
%
% 全自由度排列为：
%   [w1, theta1, w2, theta2, ...]

B = zeros(model.nElem, model.nDof);
for e = 1:model.nElem
    thetaLeft = 2 * e;
    thetaRight = 2 * e + 2;
    B(e, thetaLeft) = -1 / model.le;
    B(e, thetaRight) = 1 / model.le;
end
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
%
% 加权 POD 最小化 W-范数下的重构误差：
%   ||x||_W^2 = x' W x
%
% 如果 W = R' R，则对 Z = R X 做 SVD：
%   Z = Uz S V'
% 对应原空间基：
%   U = R \ Uz
%
% 这样得到的 U 满足：
%   U' W U = I

R = chol(W);
Z = R * X;
[Uz, ~, ~] = svd(Z, "econ");
maxRank = min(maxRank, size(Uz, 2));
U = R \ Uz(:, 1:maxRank);
end

function [Uobj, info] = computeObjectiveDIPOD( ...
    trainSet, valSet, healthy, PhiH, Bscaled, maxRank, candidateLambdaList, weights, objectiveSensorLayouts, evalOptions)
%COMPUTEOBJECTIVEDIPOD 目标函数驱动的 DI-POD 贪婪选基。
%
% 这个函数是本文方法的核心原型：
%   先构造一个候选基字典，再逐个选择最能降低 SHM 目标函数的基向量。
%
% 候选基字典包括：
%   1) 普通 POD 响应基；
%   2) 多个曲率权重 lambda 下的加权 POD 基；
%   3) 损伤扰动残差基，即 Phi_damaged - Phi_healthy。
%
% 贪婪目标函数：
%   J = wDI    * mean(DI error)
%     + wLoc   * (1 - localization accuracy)
%     + wRecon * reconstruction error
%     + wCurv  * curvature reconstruction error
%
% 创新点 4：
%   普通 POD 的基由一次 SVD 直接给出；
%   本文 DI-POD 不是“直接取前 r 个奇异向量”，而是：
%       1) 先构造一个面向损伤识别的候选基字典；
%       2) 再用验证集上的 SHM 任务目标函数逐阶贪婪选基。
%   换句话说，本文创新核心是“任务驱动的选基机制”，而不是单纯换内积。

nDof = size(trainSet.Xfull, 1);
I = eye(nDof);

% 1) 普通 POD 响应基
Uresp = computeWeightedPOD(trainSet.Xfull, I, maxRank);
candidateMatrix = Uresp;

% 2) 不同曲率权重下的加权 POD 基
% 这里相当于把“局部曲率/应变能更重要”的先验写进候选基字典中，
% 使后续选基有机会优先选择对损伤更敏感的方向。
for i = 1:numel(candidateLambdaList)
    lambda = candidateLambdaList(i);
    W = I + lambda * (Bscaled' * Bscaled);
    Uweighted = computeWeightedPOD(trainSet.Xfull, W, maxRank);
    candidateMatrix = [candidateMatrix, Uweighted]; %#ok<AGROW>
end

% 3) 损伤扰动残差基
% 普通 POD 往往优先保留能量大的“主响应方向”，
% 而损伤信息常常藏在能量不高但更敏感的差异项里。
% 因此这里额外加入 Phi_damaged - Phi_healthy 残差基，
% 用来显式补充这些“低能量但高诊断价值”的方向。
Xdelta = buildDamageDeltaMatrix(trainSet, PhiH);
Xdelta = normalizeSnapshotColumns(Xdelta, mean(vecnorm(trainSet.Xfull, 2, 1)));
Rdelta = Xdelta - Uresp * (Uresp' * Xdelta);
if norm(Rdelta, "fro") > 1e-12
    [Udelta, ~, ~] = svd(Rdelta, "econ");
    candidateMatrix = [candidateMatrix, Udelta(:, 1:min(maxRank, size(Udelta, 2)))]; %#ok<AGROW>
end

% 去掉近似线性相关的候选向量。
candidateBasis = orthonormalizeColumns(candidateMatrix, 1e-10);
nCandidate = size(candidateBasis, 2);

fprintf("Objective DI-POD candidate basis size: %d\n", nCandidate);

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
    % 先保留前 nModes 个主响应 POD 基。
    % 原因：
    %   当前每个工况的物理信息来自前 nModes 阶模态。
    %   如果在这些主模态尚未保留完整之前就强行选择损伤特征基，
    %   会导致响应重构严重失真，虽然 DI 曲线 L2 误差可能下降，
    %   但物理上不可靠。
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

    % 用同阶普通 POD 作为响应重构参考，避免目标函数为了降低 DI 误差
    % 而选择重构误差极大的基。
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

        % 如果候选向量和已有基几乎线性相关，则跳过。
        if size(Utry, 2) < k
            continue;
        end

        metrics = evaluateBasisFullProjection(Utry, I, k, valSet, healthy, PhiH, evalOptions);
        curvErr = evaluateFeatureReconstructionError(Utry, valSet.Xfull, Bscaled);
        sparseErr = evaluateSparseObjectiveError(Utry, valSet, healthy, objectiveSensorLayouts);

        score = computeObjectiveScore(metrics, curvErr, sparseErr, weights);

        % 硬惩罚：如果响应重构误差明显超过同阶普通 POD，则认为该候选基
        % 物理可信度不足。这样可以避免“DI 数值变好但响应完全失真”的结果。
        % 这一步也体现了本文方法的约束思想：
        %   DI-POD 允许为了损伤识别牺牲一部分重构最优性，
        %   但不允许完全脱离基本响应物理。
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
        error("DI-POD 贪婪选基失败：第 %d 阶没有可用候选基。", k);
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
%COMPUTEOBJECTIVESCORE 统一计算 DI-POD 贪婪选基目标函数。
%
% 离散定位准确率是跳变指标，容易因为峰值移动一个单元而突变。
% softLocErrorMean 是连续定位误差，更适合放入目标函数。
%
% 普通 POD 没有这个任务目标函数，它只隐式最小化状态重构误差。
% 本文 DI-POD 的方法创新，最集中地体现在这个目标函数里：
%   不再问“哪个基最能重构响应”，
%   而是问“哪个基最有利于损伤识别任务，并且不过度破坏响应物理”。
score = weights.wDI * metrics.diErrMean ...
    + weights.wLoc * (1 - metrics.locAccuracyPm2 + metrics.locErrorMean) ...
    + weights.wSoftLoc * metrics.softLocErrorMean ...
    + weights.wRecon * metrics.reconErrFull ...
    + weights.wCurv * curvErr ...
    + weights.wSparse * sparseErr;
end

function weights = makeObjectiveWeightSet(wDI, wLoc, wSoftLoc, wRecon, wCurv, wSparse)
%MAKEOBJECTIVEWEIGHTSET 生成一组目标函数权重，便于消融实验复用。
weights.wDI = wDI;
weights.wLoc = wLoc;
weights.wSoftLoc = wSoftLoc;
weights.wRecon = wRecon;
weights.wCurv = wCurv;
weights.wSparse = wSparse;
end

function configs = buildAblationConfigs(fullWeights)
%BUILDABLATIONCONFIGS 构造目标函数消融配置。
configs = struct("name", {}, "weights", {}, "isMain", {});

configs(1).name = "DI only";
configs(1).weights = makeObjectiveWeightSet(1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
configs(1).isMain = false;

configs(2).name = "DI + curvature";
configs(2).weights = makeObjectiveWeightSet(1.0, 0.0, 0.0, 0.0, fullWeights.wCurv, 0.0);
configs(2).isMain = false;

configs(3).name = "DI + curvature + sparse";
configs(3).weights = makeObjectiveWeightSet(1.0, 0.0, 0.0, 0.0, fullWeights.wCurv, fullWeights.wSparse);
configs(3).isMain = false;

configs(4).name = "DI + curvature + sparse + softloc";
configs(4).weights = fullWeights;
configs(4).isMain = true;
end

function row = makeAblationRow(methodName, rankValue, noiseValue, sensorName, fullMetrics, sparseMetrics, objectiveScore)
%MAKEABLATIONROW 把一次消融实验结果整理成表格行。
row.method = methodName;
row.rank_r = rankValue;
row.noise_level = noiseValue;
row.sensor_layout = sensorName;
row.objective_score = objectiveScore;

row.full_recon_err = fullMetrics.reconErrFull;
row.full_di_err_mean = fullMetrics.diErrMean;
row.full_location_accuracy_pm2 = fullMetrics.locAccuracyPm2;
row.full_location_error_mean = fullMetrics.locErrorMean;
row.full_soft_location_error_mean = fullMetrics.softLocErrorMean;

row.sparse_recon_err = sparseMetrics.reconErrFull;
row.sparse_di_err_mean = sparseMetrics.diErrMean;
row.sparse_location_accuracy_pm2 = sparseMetrics.locAccuracyPm2;
row.sparse_location_error_mean = sparseMetrics.locErrorMean;
row.sparse_soft_location_error_mean = sparseMetrics.softLocErrorMean;
end

function Xdelta = buildDamageDeltaMatrix(setData, PhiH)
%BUILDDAMAGEDELTAMATRIX 构造损伤诱导模态扰动快照。

% 这里对应 DI-POD 相对普通 POD 的一个重要工程创新：
%   不再默认可以观测全场，而是显式检验“少量传感器 + 噪声”条件下，
%   降阶基是否还能支撑损伤识别。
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
%ORTHONORMALIZECOLUMNS 按列 Gram-Schmidt 正交化，并删除近线性相关列。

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
%EVALUATESPARSEOBJECTIVEERROR 计算目标函数中的稀疏传感器重构误差。
%
% 这里只计算“由稀疏位移传感器反演全场模态”的平均重构误差，
% 不在贪婪选基过程中重复计算 DI，以控制计算量。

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

function allMetrics = evaluateBasisOverRanks(U, W, rList, setData, healthy, PhiH, evalOptions)
%EVALUATEBASISOVERRANKS 对多个 r 逐一评价。

nRanks = numel(rList);
allMetrics.reconErrFull = zeros(nRanks, 1);
allMetrics.reconErrDisp = zeros(nRanks, 1);
allMetrics.diErrMean = zeros(nRanks, 1);
allMetrics.diErrMax = zeros(nRanks, 1);
allMetrics.locAccuracy = zeros(nRanks, 1);
allMetrics.locAccuracyPm1 = zeros(nRanks, 1);
allMetrics.locAccuracyPm2 = zeros(nRanks, 1);
allMetrics.locAccuracyPm3 = zeros(nRanks, 1);
allMetrics.locErrorMean = zeros(nRanks, 1);
allMetrics.softLocErrorMean = zeros(nRanks, 1);

for i = 1:nRanks
    m = evaluateBasisFullProjection(U, W, rList(i), setData, healthy, PhiH, evalOptions);
    allMetrics.reconErrFull(i) = m.reconErrFull;
    allMetrics.reconErrDisp(i) = m.reconErrDisp;
    allMetrics.diErrMean(i) = m.diErrMean;
    allMetrics.diErrMax(i) = m.diErrMax;
    allMetrics.locAccuracy(i) = m.locAccuracy;
    allMetrics.locAccuracyPm1(i) = m.locAccuracyPm1;
    allMetrics.locAccuracyPm2(i) = m.locAccuracyPm2;
    allMetrics.locAccuracyPm3(i) = m.locAccuracyPm3;
    allMetrics.locErrorMean(i) = m.locErrorMean;
    allMetrics.softLocErrorMean(i) = m.softLocErrorMean;
end
end

function metrics = evaluateBasisFullProjection(U, W, r, setData, healthy, PhiH, evalOptions)
%EVALUATEBASISFULLPROJECTION 全场投影评价。
%
% 这里假设可以看到全场模态，然后投影到 ROM 子空间。
% 这是评价“基本身泛化能力”的理想测试。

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
%
% 对每个模态快照：
%   y = C * phi_true + noise
%   y ≈ C * U * a
%   phi_hat = U * a
%
% 其中 C 只提取少量位移传感器。

nModes = setData.nModes;
nCases = setData.nCases;
Xhat = zeros(size(setData.Xfull));
A = C * Ur;

% Tikhonov 正则，避免传感器数少于 r 时病态。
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
%EVALUATEDAMAGEINDICATORFROMSNAPSHOTS 根据重构模态计算 DI 误差和定位准确率。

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
    % 健康工况没有真实损伤，不参与损伤定位统计。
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
%
% 传统定位用 argmax，只返回峰值所在单元；这里用加权质心：
%   x = sum(x_e * DI_e^p) / sum(DI_e^p)
% p 越大越接近 argmax，p 越小越平滑。
%
% 这也是本文相对普通 POD 的一个关键差别：
%   普通 POD 的评价往往只看重构误差，定位常用离散峰值命中；
%   本文 DI-POD 进一步把连续 soft/centroid 定位写入评价与选基目标，
%   使“损伤位置是否接近真实位置”成为可优化对象。
diCurve = max(diCurve(:), 0);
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
%
% 传感器只测横向位移 w，不测转角 theta。

nSensor = numel(xOverL);
C = zeros(nSensor, model.nDof);

for i = 1:nSensor
    [~, nodeId] = min(abs(model.nodeCoords / model.L - xOverL(i)));
    wDof = 2 * nodeId - 1;
    C(i, wDof) = 1;
end
end

function diHat = reconstructAndComputeDI(Ur, W, setData, healthy, PhiH, caseId)
%RECONSTRUCTANDCOMPUTEDI 用全场投影重构某个工况并计算 DI 曲线。

nModes = setData.nModes;
cols = (caseId - 1) * nModes + (1:nModes);
PhiHat = Ur * (Ur' * W * setData.Xfull(:, cols));
PhiHat = alignModeSigns(setData.PhiCaseTrue{caseId}, PhiHat);
[~, ~, diHat] = modalStrainEnergyIndex(healthy, PhiH, PhiHat, nModes);
end
