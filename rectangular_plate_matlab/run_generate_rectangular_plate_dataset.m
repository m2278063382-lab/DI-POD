%RUN_GENERATE_RECTANGULAR_PLATE_DATASET
% -------------------------------------------------------------------------
% 生成矩形薄板损伤模态数据集，供后续 POD / DI-POD 使用。
%
% 数据组织方式尽量与悬臂梁算例保持一致：
%   X                : 快照矩阵，每一列是一个损伤工况下某一阶模态的挠度场
%   labels           : [caseId, xOverLx, yOverLy, severity, modeId]
%   caseSummary      : 每个损伤工况的摘要
%   freqs            : 每个工况前 nModes 阶频率
%   damageIndicators : 每个工况对应的元素级损伤指标
%
% 当前脚本先固定损伤 patch 的尺寸，只扫描位置和严重程度。
% 后续如果要进一步做多保真、代理模型或更复杂训练/测试划分，
% 可以直接在这个基础上扩展。
% -------------------------------------------------------------------------

clear; clc; close all;

rootDir = fileparts(mfilename("fullpath"));
resultsDir = fullfile(rootDir, "results");
if ~exist(resultsDir, "dir")
    mkdir(resultsDir);
end

%% 1. 矩形薄板参数
params.Lx = 0.60;
params.Ly = 0.40;
params.h = 0.006;
params.E = 70e9;
params.nu = 0.33;
params.rho = 2700;
params.nElemX = 18;
params.nElemY = 12;
params.nModes = 6;

%% 2. 损伤扫描参数
damageCentersX = [0.30, 0.45, 0.60, 0.75];
damageCentersY = [0.25, 0.50, 0.75];
damageSeverities = [0.05, 0.10, 0.20, 0.30];
patchSpanXOverLx = 0.18;
patchSpanYOverLy = 0.18;

healthy = assembleRectangularPlateMindlin(params, []);
[PhiHFree, freqH] = solveModes(healthy.Kff, healthy.Mff, params.nModes);
PhiH = expandFreeModes(PhiHFree, healthy.freeDofs, healthy.nDof);

wDofs = healthy.wDofs;
nCases = numel(damageCentersX) * numel(damageCentersY) * numel(damageSeverities);
nSnapshots = nCases * params.nModes;

X = zeros(numel(wDofs), nSnapshots);
labels = zeros(nSnapshots, 5);
caseSummary = zeros(nCases, 9);
freqs = zeros(nCases, params.nModes);
damageIndicators = zeros(healthy.nElem, nCases);
damageMasks = zeros(healthy.nElem, nCases);

caseId = 0;
snapId = 0;

for iX = 1:numel(damageCentersX)
    for iY = 1:numel(damageCentersY)
        for iSev = 1:numel(damageSeverities)
            caseId = caseId + 1;

            damage.xOverLx = damageCentersX(iX);
            damage.yOverLy = damageCentersY(iY);
            damage.spanXOverLx = patchSpanXOverLx;
            damage.spanYOverLy = patchSpanYOverLy;
            damage.severity = damageSeverities(iSev);
            damage.elements = findPlatePatchElements( ...
                params.nElemX, params.nElemY, ...
                damage.xOverLx, damage.yOverLy, ...
                damage.spanXOverLx, damage.spanYOverLy);

            damaged = assembleRectangularPlateMindlin(params, damage);
            [PhiDFree, freqD] = solveModes(damaged.Kff, damaged.Mff, params.nModes);
            PhiD = expandFreeModes(PhiDFree, damaged.freeDofs, damaged.nDof);
            PhiD = alignModeSigns(PhiH, PhiD);

            [~, ~, damageIndex] = modalStrainEnergyIndex( ...
                healthy, PhiH, PhiD, params.nModes);

            for modeId = 1:params.nModes
                snapId = snapId + 1;
                X(:, snapId) = PhiD(wDofs, modeId);
                labels(snapId, :) = [ ...
                    caseId, damage.xOverLx, damage.yOverLy, damage.severity, modeId];
            end

            mask = zeros(healthy.nElem, 1);
            mask(damage.elements) = 1;
            [peakValue, peakElem] = max(damageIndex);
            peakCenter = healthy.elemCenters(peakElem, :);

            caseSummary(caseId, :) = [ ...
                caseId, ...
                damage.xOverLx, ...
                damage.yOverLy, ...
                damage.severity, ...
                numel(damage.elements), ...
                peakElem, ...
                peakCenter(1) / params.Lx, ...
                peakCenter(2) / params.Ly, ...
                peakValue];
            freqs(caseId, :) = freqD(:).';
            damageIndicators(:, caseId) = damageIndex(:);
            damageMasks(:, caseId) = mask(:);
        end
    end
end

save(fullfile(resultsDir, "rectangular_plate_modal_dataset.mat"), ...
    "params", "damageCentersX", "damageCentersY", "damageSeverities", ...
    "patchSpanXOverLx", "patchSpanYOverLy", ...
    "healthy", "freqH", "PhiH", ...
    "X", "labels", "caseSummary", "freqs", ...
    "damageIndicators", "damageMasks");

caseTable = array2table(caseSummary);
caseTable.Properties.VariableNames = { ...
    'case_id', 'x_over_Lx', 'y_over_Ly', 'severity', ...
    'n_damage_elements', 'peak_element', 'peak_x_over_Lx', ...
    'peak_y_over_Ly', 'peak_value'};
writetable(caseTable, fullfile(resultsDir, "rectangular_plate_case_summary.csv"));

fprintf("Generated %d plate damage cases and %d snapshots.\n", nCases, nSnapshots);
fprintf("Snapshot matrix X size: %d x %d\n", size(X, 1), size(X, 2));
fprintf("Saved to:\n%s\n", fullfile(resultsDir, "rectangular_plate_modal_dataset.mat"));
