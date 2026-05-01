%RUN_GENERATE_CROSS_STIFFENED_PLATE_DATASET
% Generate a modal dataset for a cross-stiffened Mindlin plate panel.

clear; clc; close all;

rootDir = fileparts(mfilename("fullpath"));
resultsDir = fullfile(rootDir, "results", "cross_stiffened_plate");
if ~exist(resultsDir, "dir")
    mkdir(resultsDir);
end

%% 1. Cross-stiffened panel parameters
params.Lx = 0.60;
params.Ly = 0.40;
params.h = 0.006;
params.E = 70e9;
params.nu = 0.33;
params.rho = 2700;
params.nElemX = 18;
params.nElemY = 12;
params.nModes = 6;
params.structureName = "Cross-stiffened panel";
[params.baseThicknessScaleMatrix, stiffenerInfo] = buildCrossStiffenedThicknessMap(params);

%% 2. Damage sweep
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

save(fullfile(resultsDir, "cross_stiffened_plate_modal_dataset.mat"), ...
    "params", "damageCentersX", "damageCentersY", "damageSeverities", ...
    "patchSpanXOverLx", "patchSpanYOverLy", "stiffenerInfo", ...
    "healthy", "freqH", "PhiH", ...
    "X", "labels", "caseSummary", "freqs", ...
    "damageIndicators", "damageMasks");

caseTable = array2table(caseSummary);
caseTable.Properties.VariableNames = { ...
    'case_id', 'x_over_Lx', 'y_over_Ly', 'severity', ...
    'n_damage_elements', 'peak_element', 'peak_x_over_Lx', ...
    'peak_y_over_Ly', 'peak_value'};
writetable(caseTable, fullfile(resultsDir, "cross_stiffened_plate_case_summary.csv"));
writematrix(params.baseThicknessScaleMatrix, ...
    fullfile(resultsDir, "cross_stiffened_plate_thickness_scale_map.csv"));

fig = figure("Color", "w", "Name", "Cross-stiffened plate layout");
imagesc(((1:params.nElemX) - 0.5) / params.nElemX, ...
    ((1:params.nElemY) - 0.5) / params.nElemY, ...
    params.baseThicknessScaleMatrix);
axis image;
set(gca, "YDir", "normal");
colorbar;
xlabel("x / Lx");
ylabel("y / Ly");
title("Cross-stiffened panel local thickness scale");
saveas(fig, fullfile(resultsDir, "cross_stiffened_plate_layout.png"));
close(fig);

fprintf("Generated %d cross-stiffened panel damage cases and %d snapshots.\n", ...
    nCases, nSnapshots);
fprintf("Snapshot matrix X size: %d x %d\n", size(X, 1), size(X, 2));
fprintf("Saved to:\n%s\n", ...
    fullfile(resultsDir, "cross_stiffened_plate_modal_dataset.mat"));

function [scaleMap, info] = buildCrossStiffenedThicknessMap(params)
scaleMap = ones(params.nElemY, params.nElemX);

xCenters = ((1:params.nElemX) - 0.5) / params.nElemX;
yCenters = ((1:params.nElemY) - 0.5) / params.nElemY;

longitudinalBand = [0.42, 0.58];
transverseBands = [0.28, 0.39; 0.61, 0.72];

for iY = 1:params.nElemY
    for iX = 1:params.nElemX
        xNorm = xCenters(iX);
        yNorm = yCenters(iY);
        factor = 1.0;

        if yNorm >= longitudinalBand(1) && yNorm <= longitudinalBand(2)
            factor = max(factor, 1.65);
        end

        for iBand = 1:size(transverseBands, 1)
            if xNorm >= transverseBands(iBand, 1) && xNorm <= transverseBands(iBand, 2)
                factor = max(factor, 1.80);
                if yNorm >= longitudinalBand(1) && yNorm <= longitudinalBand(2)
                    factor = max(factor, 2.10);
                end
            end
        end

        scaleMap(iY, iX) = factor;
    end
end

info.longitudinal_band_y = longitudinalBand;
info.transverse_bands_x = transverseBands;
info.longitudinal_scale = 1.65;
info.transverse_scale = 1.80;
info.intersection_scale = 2.10;
end
