%RUN_GENERATE_CANTILEVER_DATASET
% Generate a small damaged-beam modal dataset for later POD/DI-POD tests.
% The snapshot matrix contains transverse mode shapes from multiple damage
% cases. Labels store damage location and severity.

clear; clc; close all;

rootDir = fileparts(mfilename("fullpath"));
resultsDir = fullfile(rootDir, "results");
if ~exist(resultsDir, "dir")
    mkdir(resultsDir);
end

params.L = 1.0;
params.b = 0.02;
params.h = 0.005;
params.E = 70e9;
params.rho = 2700;
params.nElem = 60;
params.nModes = 6;

damageLocations = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85];
damageSeverities = [0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30];

healthy = assembleCantileverEB(params, []);
[PhiHFree, freqH] = solveModes(healthy.Kff, healthy.Mff, params.nModes);
PhiH = expandFreeModes(PhiHFree, healthy.freeDofs, healthy.nDof);

wDofs = 1:2:healthy.nDof;
nCases = numel(damageLocations) * numel(damageSeverities);
nSnapshots = nCases * params.nModes;
X = zeros(numel(wDofs), nSnapshots);
labels = zeros(nSnapshots, 4);
caseSummary = zeros(nCases, 5);
freqs = zeros(nCases, params.nModes);
damageIndicators = zeros(params.nElem, nCases);

snapId = 0;
caseId = 0;

for iLoc = 1:numel(damageLocations)
    for iSev = 1:numel(damageSeverities)
        caseId = caseId + 1;
        damage.xOverL = damageLocations(iLoc);
        damage.element = nearestElementByLocation(damage.xOverL, params.nElem);
        damage.severity = damageSeverities(iSev);

        damaged = assembleCantileverEB(params, damage);
        [PhiDFree, freqD] = solveModes(damaged.Kff, damaged.Mff, params.nModes);
        PhiD = expandFreeModes(PhiDFree, damaged.freeDofs, damaged.nDof);
        PhiD = alignModeSigns(PhiH, PhiD);
        [~, ~, damageIndex] = modalStrainEnergyIndex( ...
            healthy, PhiH, PhiD, params.nModes);

        for modeId = 1:params.nModes
            snapId = snapId + 1;
            X(:, snapId) = PhiD(wDofs, modeId);
            labels(snapId, :) = [caseId, damage.element, damage.severity, modeId];
        end

        caseSummary(caseId, :) = [caseId, damage.element, ...
            healthy.elemCenters(damage.element) / params.L, ...
            damage.severity, max(damageIndex)];
        freqs(caseId, :) = freqD(:).';
        damageIndicators(:, caseId) = damageIndex(:);
    end
end

save(fullfile(resultsDir, "cantilever_modal_dataset.mat"), ...
    "params", "damageLocations", "damageSeverities", "healthy", ...
    "freqH", "PhiH", "X", "labels", "caseSummary", "freqs", ...
    "damageIndicators");

fprintf("Generated %d damage cases and %d snapshots.\n", nCases, nSnapshots);
fprintf("Snapshot matrix X size: %d x %d\n", size(X, 1), size(X, 2));
fprintf("Saved to:\n%s\n", fullfile(resultsDir, "cantilever_modal_dataset.mat"));
