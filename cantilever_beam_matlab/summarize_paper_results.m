%SUMMARIZE_PAPER_RESULTS
% -------------------------------------------------------------------------
% Purpose:
%   Collect the existing CSV results and generate paper-ready tables/figures.
%
% This script does not rerun the finite element model or recompute DI-POD.
% It only reads:
%   results/pod_dipod_train_test/pod_vs_dipod_full_projection.csv
%   results/pod_dipod_train_test/ablation_summary.csv
%   results/noise_repeatability/noise_repeatability_summary.csv
%   results/softloc_sensitivity/softloc_sensitivity_summary.csv
%
% Main outputs:
%   results/paper_summary/table_*.csv
%   results/paper_summary/figure_*.png
% -------------------------------------------------------------------------

clear; clc; close all;

%% 1. Paths
rootDir = fileparts(mfilename("fullpath"));
resultDir = fullfile(rootDir, "results");
trainTestDir = fullfile(resultDir, "pod_dipod_train_test");
noiseDir = fullfile(resultDir, "noise_repeatability");
sensitivityDir = fullfile(resultDir, "softloc_sensitivity");
outDir = fullfile(resultDir, "paper_summary");

if ~exist(outDir, "dir")
    mkdir(outDir);
end

fullProjectionFile = fullfile(trainTestDir, "pod_vs_dipod_full_projection.csv");
ablationFile = fullfile(trainTestDir, "ablation_summary.csv");
noiseFile = fullfile(noiseDir, "noise_repeatability_summary.csv");
sensitivityFile = fullfile(sensitivityDir, "softloc_sensitivity_summary.csv");

requireFile(fullProjectionFile);
requireFile(ablationFile);
requireFile(noiseFile);
requireFile(sensitivityFile);

%% 2. Read data
fullProjection = readtable(fullProjectionFile, "TextType", "string");
ablation = readtable(ablationFile, "TextType", "string");
noiseSummary = readtable(noiseFile, "TextType", "string");
sensitivity = readtable(sensitivityFile, "TextType", "string");

%% 3. Paper table: rank-based full-projection result
rankTable = table();
rankTable.rank_r = fullProjection.rank_r;
rankTable.pod_di_err_mean = fullProjection.pod_di_err_mean;
rankTable.dipod_di_err_mean = fullProjection.dipod_di_err_mean;
rankTable.di_err_improvement_percent = 100 * safeImprovement( ...
    fullProjection.pod_di_err_mean, fullProjection.dipod_di_err_mean);
rankTable.pod_soft_location_error_mean = fullProjection.pod_soft_location_error_mean;
rankTable.dipod_soft_location_error_mean = fullProjection.dipod_soft_location_error_mean;
rankTable.soft_location_improvement_percent = 100 * safeImprovement( ...
    fullProjection.pod_soft_location_error_mean, fullProjection.dipod_soft_location_error_mean);
rankTable.pod_argmax_location_error_mean = fullProjection.pod_location_error_mean;
rankTable.dipod_argmax_location_error_mean = fullProjection.dipod_location_error_mean;
rankTable.argmax_location_improvement_percent = 100 * safeImprovement( ...
    fullProjection.pod_location_error_mean, fullProjection.dipod_location_error_mean);

writetable(rankTable, fullfile(outDir, "table_1_rank_full_projection.csv"));

%% 4. Paper table: main S5/3%/r=8 repeatability result
mainSensor = "S5";
mainNoise = 0.03;
mainRank = 8;

mainMask = noiseSummary.sensor_layout == mainSensor ...
    & abs(noiseSummary.noise_level - mainNoise) < 1e-12 ...
    & noiseSummary.rank_r == mainRank;

if ~any(mainMask)
    error("Cannot find the main noise-repeatability row: sensor=%s, noise=%.3g, r=%d.", ...
        mainSensor, mainNoise, mainRank);
end

mainRow = noiseSummary(mainMask, :);
mainPaperTable = makeMainPaperTable(mainRow);
writetable(mainPaperTable, fullfile(outDir, "table_2_main_s5_noise3_repeatability.csv"));

%% 5. Paper table: all noise repeatability compact summary
noiseCompact = table();
noiseCompact.sensor_layout = noiseSummary.sensor_layout;
noiseCompact.noise_percent = 100 * noiseSummary.noise_level;
noiseCompact.rank_r = noiseSummary.rank_r;
noiseCompact.n_repeat = noiseSummary.n_repeat;
noiseCompact.pod_di_err = formatMeanStdColumn(noiseSummary.pod_di_err_mean, noiseSummary.pod_di_err_std);
noiseCompact.dipod_di_err = formatMeanStdColumn(noiseSummary.dipod_di_err_mean, noiseSummary.dipod_di_err_std);
noiseCompact.di_improvement_percent = 100 * noiseSummary.di_err_improvement_mean;
noiseCompact.pod_soft_location_error = formatMeanStdColumn( ...
    noiseSummary.pod_soft_location_error_mean, noiseSummary.pod_soft_location_error_std);
noiseCompact.dipod_soft_location_error = formatMeanStdColumn( ...
    noiseSummary.dipod_soft_location_error_mean, noiseSummary.dipod_soft_location_error_std);
noiseCompact.soft_location_improvement_percent = 100 * noiseSummary.soft_location_error_improvement_mean;
noiseCompact.pod_argmax_location_error = formatMeanStdColumn( ...
    noiseSummary.pod_location_error_mean, noiseSummary.pod_location_error_std);
noiseCompact.dipod_argmax_location_error = formatMeanStdColumn( ...
    noiseSummary.dipod_location_error_mean, noiseSummary.dipod_location_error_std);
noiseCompact.argmax_location_improvement_percent = 100 * noiseSummary.location_error_improvement_mean;

writetable(noiseCompact, fullfile(outDir, "table_3_noise_repeatability_compact.csv"));

%% 6. Paper table: ablation compact summary
ablationCompact = table();
ablationCompact.method = ablation.method;
ablationCompact.rank_r = ablation.rank_r;
ablationCompact.full_di_err_mean = ablation.full_di_err_mean;
ablationCompact.full_soft_location_error_mean = ablation.full_soft_location_error_mean;
ablationCompact.sparse_di_err_mean = ablation.sparse_di_err_mean;
ablationCompact.sparse_soft_location_error_mean = ablation.sparse_soft_location_error_mean;

writetable(ablationCompact, fullfile(outDir, "table_4_ablation_compact.csv"));

%% 7. Paper table: sensitivity top settings
sensitivity = sortrows(sensitivity, "selection_score", "ascend");
sensitivityTop = sensitivity(1:min(8, height(sensitivity)), ...
    ["p", "wSoftLoc", "full_soft_location_error_mean", ...
    "sparse_di_err_mean", "sparse_soft_location_error_mean", ...
    "sparse_di_improvement", "sparse_soft_location_improvement", "selection_score"]);

writetable(sensitivityTop, fullfile(outDir, "table_5_softloc_sensitivity_top.csv"));

%% 8. Main figures
plotRankComparison(rankTable, outDir);
plotNoiseRepeatability(noiseSummary, outDir);
plotAblation(ablationCompact, outDir);
plotSensitivityHeatmap(sensitivity, outDir);

%% 9. Write a short text summary
summaryFile = fullfile(outDir, "paper_summary_notes.txt");
fid = fopen(summaryFile, "w");
if fid < 0
    error("Cannot write summary file: %s", summaryFile);
end

fprintf(fid, "Paper summary generated by summarize_paper_results.m\n");
fprintf(fid, "Main configuration: sensor=%s, noise=%.0f%%, r=%d\n\n", ...
    mainSensor, 100 * mainNoise, mainRank);
fprintf(fid, "Main S5/3%% repeatability result:\n");
fprintf(fid, "DI error: POD %s, DI-POD %s, improvement %.2f%%\n", ...
    mainPaperTable.POD(1), mainPaperTable.DIPOD(1), mainPaperTable.ImprovementPercent(1));
fprintf(fid, "Soft location error: POD %s, DI-POD %s, improvement %.2f%%\n", ...
    mainPaperTable.POD(2), mainPaperTable.DIPOD(2), mainPaperTable.ImprovementPercent(2));
fprintf(fid, "\nRecommended wording:\n");
fprintf(fid, "DI-POD consistently reduces damage-indicator error and soft/centroid localization error under sparse noisy sensing.\n");
fprintf(fid, "Exact argmax element-level localization should be reported as a secondary metric because it is less stable.\n");
fclose(fid);

fprintf("\nPaper-ready results saved to:\n%s\n", outDir);
fprintf("Tables:\n");
fprintf("1) table_1_rank_full_projection.csv\n");
fprintf("2) table_2_main_s5_noise3_repeatability.csv\n");
fprintf("3) table_3_noise_repeatability_compact.csv\n");
fprintf("4) table_4_ablation_compact.csv\n");
fprintf("5) table_5_softloc_sensitivity_top.csv\n");
fprintf("Figures:\n");
fprintf("1) figure_1_rank_di_error.png\n");
fprintf("2) figure_2_rank_softloc_error.png\n");
fprintf("3) figure_3_noise_di_error.png\n");
fprintf("4) figure_4_noise_softloc_error.png\n");
fprintf("5) figure_5_ablation.png\n");
fprintf("6) figure_6_softloc_sensitivity.png\n");
fprintf("Notes:\n");
fprintf("paper_summary_notes.txt\n");

%% ========================================================================
% Local functions
% ========================================================================

function requireFile(fileName)
if ~isfile(fileName)
    error("Required result file not found: %s", fileName);
end
end

function out = safeImprovement(beforeValue, afterValue)
out = (beforeValue - afterValue) ./ (beforeValue + eps);
end

function values = formatMeanStdColumn(meanValues, stdValues)
n = numel(meanValues);
values = strings(n, 1);
for i = 1:n
    values(i) = sprintf("%.4f +/- %.4f", meanValues(i), stdValues(i));
end
end

function one = formatMeanStdValue(meanValue, stdValue)
one = sprintf("%.4f +/- %.4f", meanValue, stdValue);
end

function mainPaperTable = makeMainPaperTable(row)
metric = [
    "Mean DI error";
    "Mean soft location error";
    "Mean argmax location error";
    "PM2 localization accuracy"
    ];

podValues = [
    formatMeanStdValue(row.pod_di_err_mean, row.pod_di_err_std);
    formatMeanStdValue(row.pod_soft_location_error_mean, row.pod_soft_location_error_std);
    formatMeanStdValue(row.pod_location_error_mean, row.pod_location_error_std);
    formatMeanStdValue(row.pod_location_accuracy_pm2_mean, row.pod_location_accuracy_pm2_std)
    ];

dipodValues = [
    formatMeanStdValue(row.dipod_di_err_mean, row.dipod_di_err_std);
    formatMeanStdValue(row.dipod_soft_location_error_mean, row.dipod_soft_location_error_std);
    formatMeanStdValue(row.dipod_location_error_mean, row.dipod_location_error_std);
    formatMeanStdValue(row.dipod_location_accuracy_pm2_mean, row.dipod_location_accuracy_pm2_std)
    ];

improvement = [
    100 * row.di_err_improvement_mean;
    100 * row.soft_location_error_improvement_mean;
    100 * row.location_error_improvement_mean;
    100 * (row.dipod_location_accuracy_pm2_mean - row.pod_location_accuracy_pm2_mean)
    ];

mainPaperTable = table(metric, podValues, dipodValues, improvement, ...
    'VariableNames', {'Metric', 'POD', 'DIPOD', 'ImprovementPercent'});
end

function plotRankComparison(rankTable, outDir)
fig = figure("Color", "w", "Name", "Rank DI error");
plot(rankTable.rank_r, rankTable.pod_di_err_mean, "-o", "LineWidth", 1.4); hold on;
plot(rankTable.rank_r, rankTable.dipod_di_err_mean, "-s", "LineWidth", 1.4);
grid on;
xlabel("Reduced rank r");
ylabel("Mean DI error");
title("Full-projection damage-indicator error");
legend("POD", "DI-POD", "Location", "best");
saveas(fig, fullfile(outDir, "figure_1_rank_di_error.png"));

fig = figure("Color", "w", "Name", "Rank soft location error");
plot(rankTable.rank_r, rankTable.pod_soft_location_error_mean, "-o", "LineWidth", 1.4); hold on;
plot(rankTable.rank_r, rankTable.dipod_soft_location_error_mean, "-s", "LineWidth", 1.4);
grid on;
xlabel("Reduced rank r");
ylabel("Mean soft location error");
title("Full-projection soft/centroid localization error");
legend("POD", "DI-POD", "Location", "best");
saveas(fig, fullfile(outDir, "figure_2_rank_softloc_error.png"));
end

function plotNoiseRepeatability(noiseSummary, outDir)
plotNoiseMetric(noiseSummary, ...
    "pod_di_err_mean", "pod_di_err_std", ...
    "dipod_di_err_mean", "dipod_di_err_std", ...
    "Mean DI error", ...
    fullfile(outDir, "figure_3_noise_di_error.png"));

plotNoiseMetric(noiseSummary, ...
    "pod_soft_location_error_mean", "pod_soft_location_error_std", ...
    "dipod_soft_location_error_mean", "dipod_soft_location_error_std", ...
    "Mean soft location error", ...
    fullfile(outDir, "figure_4_noise_softloc_error.png"));
end

function plotNoiseMetric(noiseSummary, podMeanName, podStdName, dipodMeanName, dipodStdName, yLabelText, fileName)
sensorNames = unique(noiseSummary.sensor_layout, "stable");
fig = figure("Color", "w", "Name", yLabelText);
tiledlayout(1, numel(sensorNames), "TileSpacing", "compact", "Padding", "compact");

for i = 1:numel(sensorNames)
    nexttile;
    mask = noiseSummary.sensor_layout == sensorNames(i);
    sub = sortrows(noiseSummary(mask, :), "noise_level");
    x = 100 * sub.noise_level;

    errorbar(x, sub.(podMeanName), sub.(podStdName), "-o", "LineWidth", 1.2); hold on;
    errorbar(x, sub.(dipodMeanName), sub.(dipodStdName), "-s", "LineWidth", 1.2);
    grid on;
    xlabel("Noise level (%)");
    ylabel(yLabelText);
    title(sprintf("%s, r = %d", sensorNames(i), sub.rank_r(1)));
    legend("POD", "DI-POD", "Location", "best");
end

saveas(fig, fileName);
end

function plotAblation(ablationCompact, outDir)
labels = categorical(ablationCompact.method);
labels = reordercats(labels, ablationCompact.method);

fig = figure("Color", "w", "Name", "Ablation study");
tiledlayout(1, 2, "TileSpacing", "compact", "Padding", "compact");

nexttile;
bar(labels, [ablationCompact.full_di_err_mean, ablationCompact.sparse_di_err_mean]);
grid on;
ylabel("Mean DI error");
title("Ablation: DI error");
legend("Full", "Sparse", "Location", "best");
xtickangle(25);

nexttile;
bar(labels, [ablationCompact.full_soft_location_error_mean, ablationCompact.sparse_soft_location_error_mean]);
grid on;
ylabel("Mean soft location error");
title("Ablation: soft location error");
legend("Full", "Sparse", "Location", "best");
xtickangle(25);

saveas(fig, fullfile(outDir, "figure_5_ablation.png"));
end

function plotSensitivityHeatmap(sensitivity, outDir)
pList = sort(unique(sensitivity.p));
wList = sort(unique(sensitivity.wSoftLoc));
Z = nan(numel(pList), numel(wList));

for i = 1:numel(pList)
    for j = 1:numel(wList)
        mask = sensitivity.p == pList(i) & sensitivity.wSoftLoc == wList(j);
        if any(mask)
            Z(i, j) = sensitivity.selection_score(find(mask, 1));
        end
    end
end

fig = figure("Color", "w", "Name", "Softloc sensitivity");
imagesc(wList, pList, Z);
set(gca, "YDir", "normal");
colorbar;
grid on;
xlabel("wSoftLoc");
ylabel("p");
title("Soft-location sensitivity: normalized sparse DI + location score");
xticks(wList);
yticks(pList);

for i = 1:numel(pList)
    for j = 1:numel(wList)
        text(wList(j), pList(i), sprintf("%.3g", Z(i, j)), ...
            "HorizontalAlignment", "center", "Color", "w", "FontWeight", "bold");
    end
end

saveas(fig, fullfile(outDir, "figure_6_softloc_sensitivity.png"));
end
