%RUN_RECTANGULAR_PLATE_DEMO
% -------------------------------------------------------------------------
% 第一个矩形薄板算例：
%   1) 用 Q4 Mindlin 板单元建立左边固支、其余边自由的矩形薄板；
%   2) 用局部刚度折减模拟板内一块矩形损伤区；
%   3) 求健康/损伤板模态；
%   4) 用模态应变能差异构造损伤指标。
%
% 这个脚本的目标不是一次把板算例完全扩展到 DI-POD 论文主实验，
% 而是先把“二维结构 FE 模型 + 局部损伤 + 模态特征 + 损伤指标”
% 这条链条跑通。后续数据集生成、POD/DI-POD 和稀疏传感器重构，
% 都会复用这里的模型与输出结构。
% -------------------------------------------------------------------------

clear; clc; close all;

rootDir = fileparts(mfilename("fullpath"));
resultsDir = fullfile(rootDir, "results");
if ~exist(resultsDir, "dir")
    mkdir(resultsDir);
end

%% 1. 矩形薄板参数
params.Lx = 0.60;          % 板长 [m]
params.Ly = 0.40;          % 板宽 [m]
params.h = 0.006;          % 板厚 [m]
params.E = 70e9;           % 杨氏模量 [Pa]
params.nu = 0.33;          % 泊松比 [-]
params.rho = 2700;         % 密度 [kg/m^3]
params.nElemX = 18;        % x 方向单元数
params.nElemY = 12;        % y 方向单元数
params.nModes = 6;         % 保留前 6 阶模态

%% 2. 损伤工况
% 用板内一个矩形 patch 表示局部刚度退化区。
damage.xOverLx = 0.58;     % 损伤中心 x/Lx
damage.yOverLy = 0.45;     % 损伤中心 y/Ly
damage.spanXOverLx = 0.18; % 损伤区长度占比
damage.spanYOverLy = 0.18; % 损伤区宽度占比
damage.severity = 0.20;    % 刚度下降 20%
damage.elements = findPlatePatchElements( ...
    params.nElemX, params.nElemY, ...
    damage.xOverLx, damage.yOverLy, ...
    damage.spanXOverLx, damage.spanYOverLy);

healthy = assembleRectangularPlateMindlin(params, []);
damaged = assembleRectangularPlateMindlin(params, damage);

%% 3. 模态求解
[PhiHFree, freqH] = solveModes(healthy.Kff, healthy.Mff, params.nModes);
[PhiDFree, freqD] = solveModes(damaged.Kff, damaged.Mff, params.nModes);

PhiH = expandFreeModes(PhiHFree, healthy.freeDofs, healthy.nDof);
PhiD = expandFreeModes(PhiDFree, damaged.freeDofs, damaged.nDof);
PhiD = alignModeSigns(PhiH, PhiD);

%% 4. 模态应变能损伤指标
[mseH, mseD, damageIndex] = modalStrainEnergyIndex( ...
    healthy, PhiH, PhiD, params.nModes);

[peakValue, peakElem] = max(damageIndex);
peakCenter = healthy.elemCenters(peakElem, :);

fprintf("\nRectangular plate FE demo\n");
fprintf("Elements: %d x %d = %d\n", params.nElemX, params.nElemY, healthy.nElem);
fprintf("Nodes   : %d, free DOFs: %d\n", healthy.nNode, numel(healthy.freeDofs));
fprintf("Damage patch elements: %d, severity = %.1f%%\n", ...
    numel(damage.elements), 100 * damage.severity);
fprintf("True damage center: (x/Lx, y/Ly) = (%.3f, %.3f)\n", ...
    damage.xOverLx, damage.yOverLy);
fprintf("DI peak element center: (x/Lx, y/Ly) = (%.3f, %.3f), peak = %.3f\n", ...
    peakCenter(1) / params.Lx, peakCenter(2) / params.Ly, peakValue);

fprintf("\nFirst %d natural frequencies [Hz]\n", params.nModes);
fprintf("Mode      healthy      damaged      shift(%%)\n");
for i = 1:params.nModes
    shift = 100 * (freqD(i) - freqH(i)) / freqH(i);
    fprintf("%4d  %11.4f  %11.4f  %10.4f\n", i, freqH(i), freqD(i), shift);
end

freqTable = table((1:params.nModes).', freqH(:), freqD(:), ...
    100 * (freqD(:) - freqH(:)) ./ freqH(:), ...
    'VariableNames', {'mode_id', 'freq_healthy_hz', 'freq_damaged_hz', 'shift_percent'});
writetable(freqTable, fullfile(resultsDir, "plate_frequency_shift.csv"));

save(fullfile(resultsDir, "rectangular_plate_demo_results.mat"), ...
    "params", "damage", "healthy", "damaged", ...
    "freqH", "freqD", "PhiH", "PhiD", "mseH", "mseD", "damageIndex");

%% 5. 图 1：频率对比
fig = figure("Color", "w", "Name", "Frequency comparison");
bar([freqH(:), freqD(:)]);
grid on;
xlabel("Mode number");
ylabel("Natural frequency [Hz]");
legend("Healthy", "Damaged", "Location", "northwest");
title("Rectangular plate: healthy vs damaged frequencies");
saveas(fig, fullfile(resultsDir, "plate_freq_comparison.png"));

%% 6. 图 2：前 3 阶挠度模态
fig = figure("Color", "w", "Name", "Plate mode shapes", "Position", [100, 100, 1200, 900]);
for iMode = 1:min(3, params.nModes)
    subplot(3, 2, 2 * iMode - 1);
    plotPlateField(healthy, PhiH(healthy.wDofs, iMode), ...
        sprintf("Healthy mode %d", iMode));

    subplot(3, 2, 2 * iMode);
    plotPlateField(healthy, PhiD(healthy.wDofs, iMode), ...
        sprintf("Damaged mode %d", iMode));
end
saveas(fig, fullfile(resultsDir, "plate_mode_shapes.png"));

%% 7. 图 3：损伤指标热图
fig = figure("Color", "w", "Name", "Plate damage indicator", "Position", [150, 150, 900, 500]);
subplot(1, 2, 1);
plotDamageMask(healthy, damage);
title("True damage patch");

subplot(1, 2, 2);
plotElementMap(healthy, damageIndex, "Modal-strain-energy damage indicator");
hold on;
rectangle("Position", [ ...
    damage.xOverLx - damage.spanXOverLx / 2, ...
    damage.yOverLy - damage.spanYOverLy / 2, ...
    damage.spanXOverLx, damage.spanYOverLy], ...
    "EdgeColor", "r", "LineWidth", 1.5, "LineStyle", "--");
saveas(fig, fullfile(resultsDir, "plate_damage_indicator.png"));

fprintf("\nResults saved to:\n%s\n", resultsDir);

function plotPlateField(model, wField, titleText)
W = reshapeFieldToGrid(wField, model.nNodeX, model.nNodeY);
X = reshape(model.nodeCoords(:, 1) / model.Lx, model.nNodeX, model.nNodeY).';
Y = reshape(model.nodeCoords(:, 2) / model.Ly, model.nNodeX, model.nNodeY).';

surf(X, Y, W, "EdgeColor", [0.6, 0.6, 0.6], "FaceColor", "interp");
view(35, 30);
axis tight;
grid on;
xlabel("x/Lx");
ylabel("y/Ly");
zlabel("w");
title(titleText);
end

function plotDamageMask(model, damage)
mask = zeros(model.nElem, 1);
mask(damage.elements) = 1;
plotElementMap(model, mask, "Damage mask");
end

function plotElementMap(model, values, titleText)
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

function W = reshapeFieldToGrid(field, nNodeX, nNodeY)
W = reshape(field, nNodeX, nNodeY).';
end
