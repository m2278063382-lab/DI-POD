%RUN_CANTILEVER_BEAM_DEMO
% Minimal finite element benchmark for a damaged Euler-Bernoulli
% cantilever beam. This script builds healthy and damaged models, solves
% modal problems, computes a modal-strain-energy damage indicator, and
% saves figures/results for later POD/ROM work.

clear; clc; close all;

rootDir = fileparts(mfilename("fullpath"));
resultsDir = fullfile(rootDir, "results");
if ~exist(resultsDir, "dir")
    mkdir(resultsDir);
end

% Geometry and material
params.L = 1.0;          % beam length [m]
params.b = 0.02;         % rectangular section width [m]
params.h = 0.005;        % rectangular section height [m]
params.E = 70e9;         % Young's modulus [Pa]
params.rho = 2700;       % mass density [kg/m^3]
params.nElem = 60;       % number of beam elements
params.nModes = 6;       % number of modes retained for SHM features

% Single-damage case used in this demo
damage.xOverL = 0.45;    % target damage center, normalized location
damage.element = nearestElementByLocation(damage.xOverL, params.nElem);
damage.severity = 0.10;  % stiffness reduction: 0.10 means 10%

healthy = assembleCantileverEB(params, []);
damaged = assembleCantileverEB(params, damage);

[PhiHFree, freqH] = solveModes(healthy.Kff, healthy.Mff, params.nModes);
[PhiDFree, freqD] = solveModes(damaged.Kff, damaged.Mff, params.nModes);

PhiH = expandFreeModes(PhiHFree, healthy.freeDofs, healthy.nDof);
PhiD = expandFreeModes(PhiDFree, damaged.freeDofs, damaged.nDof);
PhiD = alignModeSigns(PhiH, PhiD);

[mseH, mseD, damageIndex] = modalStrainEnergyIndex( ...
    healthy, PhiH, PhiD, params.nModes);

fprintf("\nCantilever beam FE demo\n");
fprintf("Elements: %d, nodes: %d, free DOFs: %d\n", ...
    params.nElem, params.nElem + 1, numel(healthy.freeDofs));
fprintf("Damage element: %d (x/L = %.3f), severity = %.1f%%\n", ...
    damage.element, healthy.elemCenters(damage.element) / params.L, ...
    100 * damage.severity);
fprintf("\nFirst %d natural frequencies [Hz]\n", params.nModes);
fprintf("Mode      healthy      damaged      shift(%%)\n");
for i = 1:params.nModes
    shift = 100 * (freqD(i) - freqH(i)) / freqH(i);
    fprintf("%4d  %11.4f  %11.4f  %10.4f\n", ...
        i, freqH(i), freqD(i), shift);
end

% Save numeric results.
save(fullfile(resultsDir, "cantilever_demo_results.mat"), ...
    "params", "damage", "healthy", "damaged", "freqH", "freqD", ...
    "PhiH", "PhiD", "mseH", "mseD", "damageIndex");

% Figure 1: frequency comparison.
fig = figure("Color", "w", "Name", "Frequency comparison");
bar([freqH(:), freqD(:)]);
grid on;
xlabel("Mode number");
ylabel("Natural frequency [Hz]");
legend("Healthy", "Damaged", "Location", "northwest");
title("Healthy vs damaged natural frequencies");
saveas(fig, fullfile(resultsDir, "freq_comparison.png"));

% Figure 2: first three transverse mode shapes.
wDofs = 1:2:healthy.nDof;
xNodes = healthy.nodeCoords(:);
fig = figure("Color", "w", "Name", "Mode shapes");
for i = 1:min(3, params.nModes)
    subplot(3, 1, i);
    plot(xNodes / params.L, PhiH(wDofs, i), "-o", "LineWidth", 1.0); hold on;
    plot(xNodes / params.L, PhiD(wDofs, i), "--s", "LineWidth", 1.0);
    xline(healthy.elemCenters(damage.element) / params.L, "r:", "LineWidth", 1.2);
    grid on;
    ylabel(sprintf("Mode %d", i));
    if i == 1
        title("Transverse mode shapes");
        legend("Healthy", "Damaged", "Damage", "Location", "best");
    end
end
xlabel("x/L");
saveas(fig, fullfile(resultsDir, "mode_shapes.png"));

% Figure 3: modal-strain-energy damage indicator.
fig = figure("Color", "w", "Name", "Damage indicator");
plot(healthy.elemCenters / params.L, damageIndex, "-o", "LineWidth", 1.2);
hold on;
xline(healthy.elemCenters(damage.element) / params.L, "r--", "LineWidth", 1.4);
grid on;
xlabel("Element center x/L");
ylabel("Normalized damage indicator");
title("Modal-strain-energy damage indicator");
legend("MSE damage indicator", "True damage", "Location", "best");
saveas(fig, fullfile(resultsDir, "damage_indicator.png"));

fprintf("\nResults saved to:\n%s\n", resultsDir);
