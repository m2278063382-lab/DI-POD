%RUN_NOISE_REPEATABILITY
% -------------------------------------------------------------------------
% 目的：
%   对稀疏传感器噪声进行随机重复实验，判断 POD 和 DI-POD 的差异是否稳定。
%
% 实验设置：
%   - 使用 run_pod_dipod_train_test.m 已经生成的 POD/DI-POD 基；
%   - 固定降阶阶数 r = 8；
%   - 传感器布局：S3、S5、S8；
%   - 噪声水平：0%、1%、3%、5%；
%   - 每个噪声水平重复 nRepeat 次；
%   - POD 和 DI-POD 在同一次 repeat 中使用完全相同的噪声种子，保证公平对比。
%
% 输出：
%   results/noise_repeatability/noise_repeatability_raw.csv
%   results/noise_repeatability/noise_repeatability_summary.csv
%   results/noise_repeatability/noise_repeatability_di_error.png
%   results/noise_repeatability/noise_repeatability_softloc_error.png
%   results/noise_repeatability/noise_repeatability_location_error.png
% -------------------------------------------------------------------------

clear; clc; close all;

%% 1. 读取主实验结果
rootDir = fileparts(mfilename("fullpath"));
mainResultDir = fullfile(rootDir, "results", "pod_dipod_train_test");
mainResultFile = fullfile(mainResultDir, "pod_dipod_train_test_results.mat");

if ~isfile(mainResultFile)
    fprintf("未找到主实验结果文件，先运行 run_pod_dipod_train_test.m ...\n");
    run(fullfile(rootDir, "run_pod_dipod_train_test.m"));
end

S = load(mainResultFile, ...
    "UPOD", "UDIPOD", "testSet", "healthy", "PhiH", ...
    "evalOptions", "sensorLayouts", "noiseLevels", "rSparseList");

outDir = fullfile(rootDir, "results", "noise_repeatability");
if ~exist(outDir, "dir")
    mkdir(outDir);
end

%% 2. 重复实验参数
rankValue = 8;
if ~ismember(rankValue, S.rSparseList)
    rankValue = min(8, max(S.rSparseList));
end

nRepeat = 20;
noiseLevels = S.noiseLevels;
sensorLayouts = S.sensorLayouts;
baseSeed = 20260423;

fprintf("\nNoise repeatability experiment\n");
fprintf("rank r       : %d\n", rankValue);
fprintf("nRepeat      : %d\n", nRepeat);
fprintf("noise levels : %s\n", mat2str(noiseLevels));
fprintf("sensor sets  : %s\n", strjoin(string([sensorLayouts.name]), ", "));

%% 3. 逐个传感器、噪声、repeat 评价
nRows = numel(sensorLayouts) * numel(noiseLevels) * nRepeat * 2;
rawRows = repmat(makeEmptyRawRow(), nRows, 1);
rowId = 0;

for iSensor = 1:numel(sensorLayouts)
    sensorName = sensorLayouts(iSensor).name;
    C = buildDisplacementSensorMatrix(S.healthy, sensorLayouts(iSensor).xOverL);

    for iNoise = 1:numel(noiseLevels)
        noiseLevel = noiseLevels(iNoise);

        fprintf("\nSensor %s, noise %.0f%%\n", sensorName, 100 * noiseLevel);

        for iRepeat = 1:nRepeat
            noiseSeed = baseSeed + 10000 * iSensor + 100 * iNoise + iRepeat;

            podMetrics = evaluateBasisSparseSensors( ...
                S.UPOD(:, 1:rankValue), C, S.testSet, S.healthy, S.PhiH, ...
                noiseLevel, noiseSeed, S.evalOptions);

            dipodMetrics = evaluateBasisSparseSensors( ...
                S.UDIPOD(:, 1:rankValue), C, S.testSet, S.healthy, S.PhiH, ...
                noiseLevel, noiseSeed, S.evalOptions);

            rowId = rowId + 1;
            rawRows(rowId) = makeRawRow("POD", sensorName, size(C, 1), ...
                noiseLevel, rankValue, iRepeat, noiseSeed, podMetrics);

            rowId = rowId + 1;
            rawRows(rowId) = makeRawRow("DI-POD", sensorName, size(C, 1), ...
                noiseLevel, rankValue, iRepeat, noiseSeed, dipodMetrics);
        end
    end
end

rawTable = struct2table(rawRows);
writetable(rawTable, fullfile(outDir, "noise_repeatability_raw.csv"));

%% 4. 汇总 mean ± std，并计算 DI-POD 相对 POD 的改进率
summaryRows = repmat(makeEmptySummaryRow(), numel(sensorLayouts) * numel(noiseLevels), 1);
summaryId = 0;

for iSensor = 1:numel(sensorLayouts)
    sensorName = sensorLayouts(iSensor).name;

    for iNoise = 1:numel(noiseLevels)
        noiseLevel = noiseLevels(iNoise);

        podMask = rawTable.method == "POD" ...
            & rawTable.sensor_layout == sensorName ...
            & rawTable.noise_level == noiseLevel;
        dipodMask = rawTable.method == "DI-POD" ...
            & rawTable.sensor_layout == sensorName ...
            & rawTable.noise_level == noiseLevel;

        podSub = rawTable(podMask, :);
        dipodSub = rawTable(dipodMask, :);

        summaryId = summaryId + 1;
        summaryRows(summaryId) = makeSummaryRow(sensorName, size(buildDisplacementSensorMatrix(S.healthy, sensorLayouts(iSensor).xOverL), 1), ...
            noiseLevel, rankValue, podSub, dipodSub);
    end
end

summaryTable = struct2table(summaryRows);
writetable(summaryTable, fullfile(outDir, "noise_repeatability_summary.csv"));

save(fullfile(outDir, "noise_repeatability_results.mat"), ...
    "rankValue", "nRepeat", "noiseLevels", "sensorLayouts", "baseSeed", ...
    "rawTable", "summaryTable");

%% 5. 绘图
plotMetricByNoise(summaryTable, sensorLayouts, ...
    "pod_di_err_mean", "pod_di_err_std", ...
    "dipod_di_err_mean", "dipod_di_err_std", ...
    "Mean DI error", ...
    fullfile(outDir, "noise_repeatability_di_error.png"));

plotMetricByNoise(summaryTable, sensorLayouts, ...
    "pod_soft_location_error_mean", "pod_soft_location_error_std", ...
    "dipod_soft_location_error_mean", "dipod_soft_location_error_std", ...
    "Mean soft location error", ...
    fullfile(outDir, "noise_repeatability_softloc_error.png"));

plotMetricByNoise(summaryTable, sensorLayouts, ...
    "pod_location_error_mean", "pod_location_error_std", ...
    "dipod_location_error_mean", "dipod_location_error_std", ...
    "Mean argmax location distance error", ...
    fullfile(outDir, "noise_repeatability_location_error.png"));

fprintf("\nNoise repeatability summary\n");
disp(summaryTable);

fprintf("\nResults saved to:\n%s\n", outDir);
fprintf("1) noise_repeatability_raw.csv\n");
fprintf("2) noise_repeatability_summary.csv\n");
fprintf("3) noise_repeatability_di_error.png\n");
fprintf("4) noise_repeatability_softloc_error.png\n");
fprintf("5) noise_repeatability_location_error.png\n");

%% ========================================================================
% Local helper functions
% ========================================================================

function row = makeEmptyRawRow()
row.method = "";
row.sensor_layout = "";
row.n_sensors = NaN;
row.noise_level = NaN;
row.rank_r = NaN;
row.repeat_id = NaN;
row.noise_seed = NaN;
row.recon_err_full = NaN;
row.di_err_mean = NaN;
row.di_err_max = NaN;
row.location_accuracy = NaN;
row.location_accuracy_pm2 = NaN;
row.location_error_mean = NaN;
row.soft_location_error_mean = NaN;
end

function row = makeRawRow(methodName, sensorName, nSensors, noiseLevel, rankValue, repeatId, noiseSeed, metrics)
row = makeEmptyRawRow();
row.method = methodName;
row.sensor_layout = sensorName;
row.n_sensors = nSensors;
row.noise_level = noiseLevel;
row.rank_r = rankValue;
row.repeat_id = repeatId;
row.noise_seed = noiseSeed;
row.recon_err_full = metrics.reconErrFull;
row.di_err_mean = metrics.diErrMean;
row.di_err_max = metrics.diErrMax;
row.location_accuracy = metrics.locAccuracy;
row.location_accuracy_pm2 = metrics.locAccuracyPm2;
row.location_error_mean = metrics.locErrorMean;
row.soft_location_error_mean = metrics.softLocErrorMean;
end

function row = makeEmptySummaryRow()
row.sensor_layout = "";
row.n_sensors = NaN;
row.noise_level = NaN;
row.rank_r = NaN;
row.n_repeat = NaN;

row.pod_di_err_mean = NaN;
row.pod_di_err_std = NaN;
row.dipod_di_err_mean = NaN;
row.dipod_di_err_std = NaN;
row.di_err_improvement_mean = NaN;

row.pod_soft_location_error_mean = NaN;
row.pod_soft_location_error_std = NaN;
row.dipod_soft_location_error_mean = NaN;
row.dipod_soft_location_error_std = NaN;
row.soft_location_error_improvement_mean = NaN;

row.pod_location_error_mean = NaN;
row.pod_location_error_std = NaN;
row.dipod_location_error_mean = NaN;
row.dipod_location_error_std = NaN;
row.location_error_improvement_mean = NaN;

row.pod_location_accuracy_pm2_mean = NaN;
row.pod_location_accuracy_pm2_std = NaN;
row.dipod_location_accuracy_pm2_mean = NaN;
row.dipod_location_accuracy_pm2_std = NaN;
end

function row = makeSummaryRow(sensorName, nSensors, noiseLevel, rankValue, podSub, dipodSub)
row = makeEmptySummaryRow();
row.sensor_layout = sensorName;
row.n_sensors = nSensors;
row.noise_level = noiseLevel;
row.rank_r = rankValue;
row.n_repeat = height(podSub);

row.pod_di_err_mean = mean(podSub.di_err_mean);
row.pod_di_err_std = std(podSub.di_err_mean);
row.dipod_di_err_mean = mean(dipodSub.di_err_mean);
row.dipod_di_err_std = std(dipodSub.di_err_mean);
row.di_err_improvement_mean = (row.pod_di_err_mean - row.dipod_di_err_mean) / (row.pod_di_err_mean + eps);

row.pod_soft_location_error_mean = mean(podSub.soft_location_error_mean);
row.pod_soft_location_error_std = std(podSub.soft_location_error_mean);
row.dipod_soft_location_error_mean = mean(dipodSub.soft_location_error_mean);
row.dipod_soft_location_error_std = std(dipodSub.soft_location_error_mean);
row.soft_location_error_improvement_mean = ...
    (row.pod_soft_location_error_mean - row.dipod_soft_location_error_mean) ...
    / (row.pod_soft_location_error_mean + eps);

row.pod_location_error_mean = mean(podSub.location_error_mean);
row.pod_location_error_std = std(podSub.location_error_mean);
row.dipod_location_error_mean = mean(dipodSub.location_error_mean);
row.dipod_location_error_std = std(dipodSub.location_error_mean);
row.location_error_improvement_mean = ...
    (row.pod_location_error_mean - row.dipod_location_error_mean) ...
    / (row.pod_location_error_mean + eps);

row.pod_location_accuracy_pm2_mean = mean(podSub.location_accuracy_pm2);
row.pod_location_accuracy_pm2_std = std(podSub.location_accuracy_pm2);
row.dipod_location_accuracy_pm2_mean = mean(dipodSub.location_accuracy_pm2);
row.dipod_location_accuracy_pm2_std = std(dipodSub.location_accuracy_pm2);
end

function plotMetricByNoise(summaryTable, sensorLayouts, podMeanName, podStdName, dipodMeanName, dipodStdName, yLabelText, fileName)
fig = figure("Color", "w", "Name", yLabelText);
tiledlayout(1, numel(sensorLayouts), "TileSpacing", "compact", "Padding", "compact");

for iSensor = 1:numel(sensorLayouts)
    nexttile;
    sensorName = sensorLayouts(iSensor).name;
    mask = summaryTable.sensor_layout == sensorName;
    sub = sortrows(summaryTable(mask, :), "noise_level");
    x = 100 * sub.noise_level;

    errorbar(x, sub.(podMeanName), sub.(podStdName), "-o", "LineWidth", 1.2); hold on;
    errorbar(x, sub.(dipodMeanName), sub.(dipodStdName), "-s", "LineWidth", 1.2);
    grid on;
    xlabel("Noise level (%)");
    ylabel(yLabelText);
    title(sprintf("%s, r = %d", sensorName, sub.rank_r(1)));
    legend("POD", "DI-POD", "Location", "best");
end

saveas(fig, fileName);
end

function metrics = evaluateBasisSparseSensors(Ur, C, setData, healthy, PhiH, noiseLevel, noiseSeed, evalOptions)
%EVALUATEBASISSPARSESENSORS 稀疏传感器重构评价。
nModes = setData.nModes;
nCases = setData.nCases;
Xhat = zeros(size(setData.Xfull));
A = C * Ur;

reg = 1e-8 * trace(A' * A) / max(size(A, 2), 1);
if reg <= 0
    reg = 1e-10;
end

rng(noiseSeed);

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
