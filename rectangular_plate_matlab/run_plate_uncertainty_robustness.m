%RUN_PLATE_UNCERTAINTY_ROBUSTNESS
% Model-mismatch and sensor-anomaly robustness for the plate example.
%
% This script keeps the trained nominal ROM bases fixed and tests them on
% more SHM-like uncertainty cases:
%   1) uniform Young's modulus mismatch: E = E0 * (1 +/- 5%)
%   2) thickness mismatch: h = h0 * (1 +/- 5%)
%   3) nonuniform x-gradient stiffness field
%   4) boundary-adjacent stiffness mismatch near the clamped edge
%   5) random loss of one sensor from the S9 layout
%   6) random gain bias on one S9 sensor
%   7) spatially correlated modal-shape identification error
%   8) frequency-perturbation-induced adjacent-mode mismatch
%   9) missing identified mode
%  10) sensor location bias on the deployed S9 layout
%  11) joint sensor location bias and one-channel gain bias
%  12) composite OMA-like identification chain
%
% The aim is not to retrain the ROM for every uncertain model. The aim is
% to test whether a nominal sparse-sensor ROM still supports damage
% localization when the measured structure is not exactly the nominal FE
% model used in training.

clear; clc; close all;
rng(61);

%% 0. Load nominal trained bases
rootDir = fileparts(mfilename("fullpath"));
sourceFile = fullfile(rootDir, "results", "plate_sparse_task_objective", ...
    "plate_sparse_task_objective_results.mat");
outDir = fullfile(rootDir, "results", "plate_uncertainty_robustness");
if ~exist(outDir, "dir")
    mkdir(outDir);
end

if ~exist(sourceFile, "file")
    error("Missing source file: %s. Run run_plate_sparse_task_objective.m first.", sourceFile);
end

data = load(sourceFile, ...
    "params", "healthy", "PhiH", "testSet", "evalOptions", ...
    "UPOD", "UDIPOD_sparseRecon", "UDIPOD_sparseTaskPatch", ...
    "wSparsePatchList", "bestRankTable");

params = data.params;
healthy = data.healthy;
PhiH = data.PhiH;
testSetNominal = data.testSet;
evalOptions = data.evalOptions;
UPOD = data.UPOD;
UDIPOD_sparseRecon = data.UDIPOD_sparseRecon;
UDIPOD_sparseTaskPatch = data.UDIPOD_sparseTaskPatch;
wSparsePatchList = data.wSparsePatchList;
bestRankTable = data.bestRankTable;

idxNoPatch = find(abs(wSparsePatchList - 0.00) < 1e-12, 1);
idxPatch025 = find(abs(wSparsePatchList - 0.25) < 1e-12, 1);
if isempty(idxNoPatch) || isempty(idxPatch025)
    error("Missing sparse-task bases for wPatch = 0 and wPatch = 0.25.");
end

methodNames = [ ...
    "POD"; ...
    "DI-POD sparse-recon"; ...
    "DI-POD sparse-task no-patch"; ...
    "DI-POD sparse-task wPatch=0.25"];
sourceRankNames = [ ...
    "POD"; ...
    "DI-POD sparse-recon"; ...
    "DI-POD sparse-task wPatch=0.00"; ...
    "DI-POD sparse-task wPatch=0.25"];
shortNames = [ ...
    "POD"; ...
    "Recon"; ...
    "Task"; ...
    "Task+patch"];
methodBases = [ ...
    {UPOD}; ...
    {UDIPOD_sparseRecon}; ...
    UDIPOD_sparseTaskPatch(idxNoPatch); ...
    UDIPOD_sparseTaskPatch(idxPatch025)];

bestRanks = zeros(numel(methodNames), 1);
for iMethod = 1:numel(methodNames)
    bestRanks(iMethod) = lookupBestRank(bestRankTable, sourceRankNames(iMethod));
end

sensorCoords = makePlateSensorCoords("S9");
Cnominal = buildPlateDisplacementSensorMatrix(healthy, sensorCoords);

noiseLevel = 0.03;
nRepeats = 20;
patchSpanXOverLx = 0.18;
patchSpanYOverLy = 0.18;
caseFreqsNominal = rebuildPlateCaseFrequencies( ...
    testSetNominal, params, patchSpanXOverLx, patchSpanYOverLy);

fprintf("\nPlate uncertainty robustness experiment\n");
fprintf("Source: %s\n", sourceFile);
fprintf("Methods: %s\n", strjoin(methodNames, ", "));
fprintf("Validation-best ranks: %s\n", mat2str(bestRanks'));
fprintf("Sensor layout: S9, noise = %.1f%%, repeats = %d\n", ...
    100 * noiseLevel, nRepeats);

%% 1. Build uncertain test sets
scenarioDefs = makeScenarioDefs();
scenarioSets = cell(numel(scenarioDefs), 1);

for iScenario = 1:numel(scenarioDefs)
    Sdef = scenarioDefs(iScenario);
    fprintf("Preparing scenario: %s\n", Sdef.name);

    if Sdef.applyModalPerturbation
        scenarioSets{iScenario} = perturbPlateTestSetForModalIdentification( ...
            testSetNominal, PhiH, params, caseFreqsNominal, Sdef, ...
            810000 + 1000 * iScenario);
    elseif Sdef.kind == "sensor_dropout" || Sdef.kind == "sensor_gain_bias" || ...
            Sdef.kind == "sensor_location_bias" || ...
            Sdef.kind == "sensor_bias_gain_joint"
        scenarioSets{iScenario} = testSetNominal;
    else
        paramsPerturbed = applyScenarioToParams(params, Sdef);
        scenarioSets{iScenario} = rebuildPlateTestSetForParams( ...
            testSetNominal, paramsPerturbed, healthy, PhiH, ...
            patchSpanXOverLx, patchSpanYOverLy);
    end
end

%% 2. Evaluate nominal bases on uncertain test sets
summaryRows = struct([]);
rawRows = struct([]);
summaryId = 0;
rawId = 0;

for iScenario = 1:numel(scenarioDefs)
    Sdef = scenarioDefs(iScenario);
    setData = scenarioSets{iScenario};

    fprintf("\nEvaluating scenario: %s\n", Sdef.name);
    for iMethod = 1:numel(methodNames)
        methodName = methodNames(iMethod);
        Ur = methodBases{iMethod}(:, 1:bestRanks(iMethod));

        % Use the same repeat seeds across uncertainty scenarios and
        % methods. This makes the table reflect model/sensor uncertainty
        % rather than a different random noise draw.
        seedBase = 20610000;
        [stats, rawTable] = evaluateBasisSparseSensorsPlateRepeated( ...
            Ur, Cnominal, setData, healthy, PhiH, noiseLevel, nRepeats, ...
            evalOptions, seedBase, Sdef, sensorCoords);

        summaryId = summaryId + 1;
        summaryRows(summaryId).scenario = Sdef.name; %#ok<SAGROW>
        summaryRows(summaryId).scenario_short = Sdef.shortName;
        summaryRows(summaryId).uncertainty_group = Sdef.group;
        summaryRows(summaryId).method = methodName;
        summaryRows(summaryId).short_name = shortNames(iMethod);
        summaryRows(summaryId).best_rank_validation = bestRanks(iMethod);
        summaryRows(summaryId).noise_level = noiseLevel;
        summaryRows(summaryId).noise_percent = 100 * noiseLevel;
        summaryRows(summaryId).n_repeats = nRepeats;
        summaryRows(summaryId).recon_err_full_mean = stats.reconErrFullMean;
        summaryRows(summaryId).recon_err_full_std = stats.reconErrFullStd;
        summaryRows(summaryId).di_err_mean = stats.diErrMeanMean;
        summaryRows(summaryId).di_err_std = stats.diErrMeanStd;
        summaryRows(summaryId).di_err_max_mean = stats.diErrMaxMean;
        summaryRows(summaryId).di_err_max_std = stats.diErrMaxStd;
        summaryRows(summaryId).soft_location_error_mean = stats.softLocErrorMeanMean;
        summaryRows(summaryId).soft_location_error_std = stats.softLocErrorMeanStd;
        summaryRows(summaryId).patch_accuracy_mean = stats.locAccuracyMean;
        summaryRows(summaryId).patch_accuracy_std = stats.locAccuracyStd;
        summaryRows(summaryId).peak_location_error_mean = stats.peakLocErrorMeanMean;
        summaryRows(summaryId).peak_location_error_std = stats.peakLocErrorMeanStd;

        for iRow = 1:height(rawTable)
            rawId = rawId + 1;
            rawRows(rawId).scenario = Sdef.name; %#ok<SAGROW>
            rawRows(rawId).scenario_short = Sdef.shortName;
            rawRows(rawId).uncertainty_group = Sdef.group;
            rawRows(rawId).method = methodName;
            rawRows(rawId).short_name = shortNames(iMethod);
            rawRows(rawId).best_rank_validation = bestRanks(iMethod);
            rawRows(rawId).noise_level = noiseLevel;
            rawRows(rawId).noise_percent = 100 * noiseLevel;
            rawRows(rawId).repeat_id = rawTable.repeat_id(iRow);
            rawRows(rawId).dropped_sensor = rawTable.dropped_sensor(iRow);
            rawRows(rawId).biased_sensor = rawTable.biased_sensor(iRow);
            rawRows(rawId).sensor_gain_scale = rawTable.sensor_gain_scale(iRow);
            rawRows(rawId).sensor_bias_dx = rawTable.sensor_bias_dx(iRow);
            rawRows(rawId).sensor_bias_dy = rawTable.sensor_bias_dy(iRow);
            rawRows(rawId).recon_err_full = rawTable.recon_err_full(iRow);
            rawRows(rawId).di_err_mean = rawTable.di_err_mean(iRow);
            rawRows(rawId).di_err_max = rawTable.di_err_max(iRow);
            rawRows(rawId).soft_location_error_mean = rawTable.soft_location_error_mean(iRow);
            rawRows(rawId).patch_accuracy = rawTable.patch_accuracy(iRow);
            rawRows(rawId).peak_location_error_mean = rawTable.peak_location_error_mean(iRow);
        end
    end
end

summaryTable = struct2table(summaryRows);
rawTableAll = struct2table(rawRows);

writetable(summaryTable, fullfile(outDir, "plate_uncertainty_robustness_summary.csv"));
writetable(rawTableAll, fullfile(outDir, "plate_uncertainty_robustness_raw.csv"));
writeMarkdownSummary(summaryTable, fullfile(outDir, "plate_uncertainty_robustness_summary.md"));

plotUncertaintyRobustness(summaryTable, scenarioDefs, methodNames, shortNames, ...
    fullfile(outDir, "plate_uncertainty_robustness_mean_std.png"));

writeNotes(outDir, scenarioDefs, methodNames, sourceRankNames, bestRanks, ...
    noiseLevel, nRepeats);

save(fullfile(outDir, "plate_uncertainty_robustness_results.mat"), ...
    "summaryTable", "rawTableAll", "scenarioDefs", "methodNames", ...
    "sourceRankNames", "shortNames", "bestRanks", "noiseLevel", ...
    "nRepeats", "sensorCoords");

fprintf("\nUncertainty robustness results saved to:\n%s\n", outDir);
fprintf("Suggested paper outputs:\n");
fprintf("1) plate_uncertainty_robustness_summary.csv / .md\n");
fprintf("2) plate_uncertainty_robustness_mean_std.png\n");

%% Local functions
function scenarioDefs = makeScenarioDefs()
scenarioDefs = struct( ...
    "name", { ...
        "Nominal model", ...
        "E -5% mismatch", ...
        "E +5% mismatch", ...
        "h -5% mismatch", ...
        "h +5% mismatch", ...
        "Nonuniform x-gradient stiffness (+/-20%)", ...
        "Boundary stiffness -20%", ...
        "Random loss of one S9 sensor", ...
        "Random one-sensor gain +20%", ...
        "Modal shape ID error (spatially correlated)", ...
        "Adjacent-mode mismatch from frequency perturbation", ...
        "Missing identified mode", ...
        "Sensor location bias (+/-5%)", ...
        "Sensor location bias (+/-5%) + one-sensor gain +20%", ...
        "Composite OMA-like identification chain"}, ...
    "shortName", { ...
        "Nominal", ...
        "E -5%", ...
        "E +5%", ...
        "h -5%", ...
        "h +5%", ...
        "x-grad +/-20%", ...
        "Boundary -20%", ...
        "Drop 1 sensor", ...
        "1 sensor +20%", ...
        "Modal corr err", ...
        "Mode swap", ...
        "Missing mode", ...
        "Sensor bias +/-5%", ...
        "Bias + gain", ...
        "OMA chain"}, ...
    "group", { ...
        "nominal", ...
        "E mismatch", ...
        "E mismatch", ...
        "h mismatch", ...
        "h mismatch", ...
        "nonuniform stiffness", ...
        "boundary mismatch", ...
        "sensor anomaly", ...
        "sensor anomaly", ...
        "modal identification", ...
        "modal identification", ...
        "modal identification", ...
        "sensor anomaly", ...
        "sensor anomaly", ...
        "OMA-like chain"}, ...
    "kind", { ...
        "nominal", ...
        "parameter", ...
        "parameter", ...
        "parameter", ...
        "parameter", ...
        "parameter", ...
        "parameter", ...
        "sensor_dropout", ...
        "sensor_gain_bias", ...
        "modal_shape_error", ...
        "modal_adjacent_swap", ...
        "modal_missing_mode", ...
        "sensor_location_bias", ...
        "sensor_bias_gain_joint", ...
        "modal_identification_chain"}, ...
    "applyModalPerturbation", {false, false, false, false, false, false, false, false, false, true, true, true, false, false, true}, ...
    "applySensorLocationBias", {false, false, false, false, false, false, false, false, false, false, false, false, true, true, true}, ...
    "applySensorGainBias", {false, false, false, false, false, false, false, false, true, false, false, false, false, true, true}, ...
    "Escale", {1.00, 0.95, 1.05, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00}, ...
    "hscale", {1.00, 1.00, 1.00, 0.95, 1.05, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00}, ...
    "stiffnessGradientXAmplitude", {0.00, 0.00, 0.00, 0.00, 0.00, 0.20, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00}, ...
    "boundaryScale", {1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 0.80, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00}, ...
    "sensorGainScale", {1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.20, 1.00, 1.00, 1.00, 1.00, 1.20, 1.15}, ...
    "modalFieldNoiseScale", {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.05, 0.00, 0.00, 0.00, 0.00, 0.04}, ...
    "modalNeighborMixScale", {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.03, 0.00, 0.02, 0.00, 0.00, 0.04}, ...
    "modeFreqNoiseScale", {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.020, 0.00, 0.00, 0.00, 0.015}, ...
    "adjacentGapToleranceRel", {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.040, 0.00, 0.00, 0.00, 0.035}, ...
    "forceNearestAdjacentSwap", {false, false, false, false, false, false, false, false, false, false, true, false, false, false, true}, ...
    "missingModeCount", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1}, ...
    "missingModeStartId", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 4}, ...
    "missingModeEndId", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 6}, ...
    "missingModeResidualScale", {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.08, 0.00, 0.00, 0.06}, ...
    "sensorCoordBiasRangeX", {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.05, 0.05, 0.04}, ...
    "sensorCoordBiasRangeY", {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.05, 0.05, 0.04});
end

function paramsOut = applyScenarioToParams(paramsIn, scenarioDef)
paramsOut = paramsIn;
paramsOut.E = paramsIn.E * scenarioDef.Escale;
paramsOut.h = paramsIn.h * scenarioDef.hscale;
if abs(scenarioDef.stiffnessGradientXAmplitude) > 1.0e-12
    paramsOut.stiffnessGradientXAmplitude = scenarioDef.stiffnessGradientXAmplitude;
elseif isfield(paramsOut, "stiffnessGradientXAmplitude")
    paramsOut = rmfield(paramsOut, "stiffnessGradientXAmplitude");
end
if abs(scenarioDef.boundaryScale - 1.0) > 1e-12
    paramsOut.boundaryStiffnessScale = scenarioDef.boundaryScale;
elseif isfield(paramsOut, "boundaryStiffnessScale")
    paramsOut = rmfield(paramsOut, "boundaryStiffnessScale");
end
end

function setOut = rebuildPlateTestSetForParams( ...
    setIn, paramsPerturbed, healthyNominal, PhiHNominal, ...
    patchSpanXOverLx, patchSpanYOverLy)

healthyPerturbed = assembleRectangularPlateMindlin(paramsPerturbed, []);
[PhiHFreePerturbed, ~] = solveModes( ...
    healthyPerturbed.Kff, healthyPerturbed.Mff, setIn.nModes);
PhiHPerturbed = expandFreeModes( ...
    PhiHFreePerturbed, healthyPerturbed.freeDofs, healthyPerturbed.nDof);
PhiHPerturbed = alignModeSigns(PhiHNominal, PhiHPerturbed);

Xfull = zeros(size(setIn.Xfull));
Xdisp = zeros(size(setIn.Xdisp));
PhiCaseTrue = cell(setIn.nCases, 1);

for caseId = 1:setIn.nCases
    damage.xOverLx = setIn.caseSummary(caseId, 2);
    damage.yOverLy = setIn.caseSummary(caseId, 3);
    damage.severity = setIn.caseSummary(caseId, 4);
    damage.spanXOverLx = patchSpanXOverLx;
    damage.spanYOverLy = patchSpanYOverLy;
    damage.elements = findPlatePatchElements( ...
        paramsPerturbed.nElemX, paramsPerturbed.nElemY, ...
        damage.xOverLx, damage.yOverLy, ...
        damage.spanXOverLx, damage.spanYOverLy);

    damaged = assembleRectangularPlateMindlin(paramsPerturbed, damage);
    [PhiDFree, ~] = solveModes(damaged.Kff, damaged.Mff, setIn.nModes);
    PhiD = expandFreeModes(PhiDFree, damaged.freeDofs, damaged.nDof);
    PhiD = alignModeSigns(PhiHPerturbed, PhiD);
    PhiD = alignModeSigns(PhiHNominal, PhiD);

    PhiCaseTrue{caseId} = PhiD;
    cols = (caseId - 1) * setIn.nModes + (1:setIn.nModes);
    Xfull(:, cols) = PhiD;
    Xdisp(:, cols) = PhiD(setIn.wDofs, :);
end

setOut = setIn;
setOut.Xfull = Xfull;
setOut.Xdisp = Xdisp;
setOut.PhiCaseTrue = PhiCaseTrue;

% Keep the nominal target DI and patch masks. The perturbation represents
% test-time model mismatch, while the damage label remains unchanged.
if healthyPerturbed.nDof ~= healthyNominal.nDof
    error("Perturbed model DOF count changed unexpectedly.");
end
end

function caseFreqs = rebuildPlateCaseFrequencies( ...
    setIn, paramsNominal, patchSpanXOverLx, patchSpanYOverLy)
caseFreqs = zeros(setIn.nCases, setIn.nModes);
for caseId = 1:setIn.nCases
    damage.xOverLx = setIn.caseSummary(caseId, 2);
    damage.yOverLy = setIn.caseSummary(caseId, 3);
    damage.severity = setIn.caseSummary(caseId, 4);
    damage.spanXOverLx = patchSpanXOverLx;
    damage.spanYOverLy = patchSpanYOverLy;
    damage.elements = findPlatePatchElements( ...
        paramsNominal.nElemX, paramsNominal.nElemY, ...
        damage.xOverLx, damage.yOverLy, ...
        damage.spanXOverLx, damage.spanYOverLy);

    damaged = assembleRectangularPlateMindlin(paramsNominal, damage);
    [~, freqD] = solveModes(damaged.Kff, damaged.Mff, setIn.nModes);
    caseFreqs(caseId, :) = freqD(:).';
end
end

function r = lookupBestRank(bestRankTable, methodName)
mask = string(bestRankTable.method) == methodName;
if ~any(mask)
    error("Cannot find validation best rank for method: %s", methodName);
end
r = bestRankTable.best_rank(find(mask, 1));
end

function sensorCoords = makePlateSensorCoords(sensorName)
switch string(sensorName)
    case "S9"
        grid = [0.20, 0.50, 0.80];
    otherwise
        error("Unknown sensor layout: %s", sensorName);
end
[X, Y] = meshgrid(grid, grid);
sensorCoords = [X(:), Y(:)];
end

function C = buildPlateDisplacementSensorMatrix(model, sensorCoords)
nSensor = size(sensorCoords, 1);
C = zeros(nSensor, model.nDof);
xNode = model.nodeCoords(:, 1) / model.Lx;
yNode = model.nodeCoords(:, 2) / model.Ly;

for i = 1:nSensor
    diff = [xNode - sensorCoords(i, 1), yNode - sensorCoords(i, 2)];
    [~, nodeId] = min(sum(diff .^ 2, 2));
    C(i, 3 * nodeId - 2) = 1;
end
end

function setOut = perturbPlateTestSetForModalIdentification( ...
    setIn, PhiHNominal, paramsNominal, caseFreqsNominal, scenarioDef, seedBase)
nModes = setIn.nModes;
Xfull = zeros(size(setIn.Xfull));
Xdisp = zeros(size(setIn.Xdisp));
PhiCaseTrue = cell(setIn.nCases, 1);
PhiHUse = PhiHNominal(:, 1:nModes);

for caseId = 1:setIn.nCases
    rng(seedBase + caseId);
    PhiTrue = setIn.PhiCaseTrue{caseId};
    PhiPert = zeros(size(PhiTrue));

    for modeId = 1:nModes
        phi = PhiTrue(:, modeId);
        smoothNoise = makeCorrelatedModalNoise(phi, paramsNominal);
        neighborNoise = buildNeighborModeNoise(PhiTrue, modeId);

        phiPert = phi ...
            + scenarioDef.modalFieldNoiseScale * smoothNoise ...
            + scenarioDef.modalNeighborMixScale * neighborNoise;
        if norm(phiPert) > 0
            phiPert = phiPert / norm(phiPert) * norm(phi);
        end
        if dot(PhiHUse(:, modeId), phiPert) < 0
            phiPert = -phiPert;
        end
        PhiPert(:, modeId) = phiPert;
    end

    modePermutation = buildAdjacentModePermutation( ...
        caseFreqsNominal(caseId, :), scenarioDef);
    PhiPert = PhiPert(:, modePermutation);

    missingModeIds = selectMissingModeIds(nModes, scenarioDef);
    for iMissing = 1:numel(missingModeIds)
        missingId = missingModeIds(iMissing);
        residual = makeCorrelatedModalNoise(PhiPert(:, missingId), paramsNominal);
        PhiPert(:, missingId) = scenarioDef.missingModeResidualScale * residual;
    end

    PhiPert = alignModeSigns(PhiHUse, PhiPert);
    PhiCaseTrue{caseId} = PhiPert;
    cols = (caseId - 1) * nModes + (1:nModes);
    Xfull(:, cols) = PhiPert;
    Xdisp(:, cols) = PhiPert(setIn.wDofs, :);
end

setOut = setIn;
setOut.Xfull = Xfull;
setOut.Xdisp = Xdisp;
setOut.PhiCaseTrue = PhiCaseTrue;
end

function smoothNoise = makeCorrelatedModalNoise(phi, paramsNominal)
nNodeX = paramsNominal.nElemX + 1;
nNodeY = paramsNominal.nElemY + 1;
kernel = [1, 2, 1; 2, 4, 2; 1, 2, 1] / 16;

fieldW = smoothRandomField(nNodeY, nNodeX, kernel, 3);
fieldTx = smoothRandomField(nNodeY, nNodeX, kernel, 2);
fieldTy = smoothRandomField(nNodeY, nNodeX, kernel, 2);

smoothNoise = zeros(size(phi));
smoothNoise(1:3:end) = fieldW(:);
smoothNoise(2:3:end) = 0.40 * fieldTx(:);
smoothNoise(3:3:end) = 0.40 * fieldTy(:);
smoothNoise = smoothNoise - phi * ((phi' * smoothNoise) / (phi' * phi + eps));
if norm(smoothNoise) > 0
    smoothNoise = smoothNoise / norm(smoothNoise) * norm(phi);
end
end

function field = smoothRandomField(nRow, nCol, kernel, nPass)
field = randn(nRow, nCol);
for iPass = 1:nPass
    field = conv2(field, kernel, "same");
end
field = field - mean(field(:));
fieldNorm = norm(field(:));
if fieldNorm > 0
    field = field / fieldNorm;
end
end

function neighborNoise = buildNeighborModeNoise(PhiTrue, modeId)
phi = PhiTrue(:, modeId);
neighborNoise = zeros(size(phi));
neighborIds = setdiff(max(1, modeId - 1):min(size(PhiTrue, 2), modeId + 1), modeId);
if isempty(neighborIds)
    return;
end
mixId = neighborIds(randi(numel(neighborIds)));
neighborNoise = sign(randn) * PhiTrue(:, mixId);
neighborNoise = neighborNoise - phi * ((phi' * neighborNoise) / (phi' * phi + eps));
if norm(neighborNoise) > 0
    neighborNoise = neighborNoise / norm(neighborNoise) * norm(phi);
end
end

function modePermutation = buildAdjacentModePermutation(caseFreqs, scenarioDef)
nModes = numel(caseFreqs);
modePermutation = 1:nModes;
if scenarioDef.modeFreqNoiseScale <= 0 && ~scenarioDef.forceNearestAdjacentSwap
    return;
end

freqPert = caseFreqs(:).' .* max(0.70, 1 + scenarioDef.modeFreqNoiseScale * randn(1, nModes));
relGaps = abs(diff(caseFreqs)) ./ max(0.5 * (caseFreqs(1:end-1) + caseFreqs(2:end)), eps);
[~, pairId] = min(relGaps);
relGapPert = abs(freqPert(pairId + 1) - freqPert(pairId)) / ...
    max(0.5 * (caseFreqs(pairId) + caseFreqs(pairId + 1)), eps);

if scenarioDef.forceNearestAdjacentSwap || ...
        freqPert(pairId + 1) < freqPert(pairId) || ...
        relGapPert < scenarioDef.adjacentGapToleranceRel
    modePermutation([pairId, pairId + 1]) = modePermutation([pairId + 1, pairId]);
end
end

function missingModeIds = selectMissingModeIds(nModes, scenarioDef)
missingModeIds = [];
if scenarioDef.missingModeCount <= 0
    return;
end

modePool = scenarioDef.missingModeStartId:min(nModes, scenarioDef.missingModeEndId);
modePool = modePool(modePool >= 1 & modePool <= nModes);
if isempty(modePool)
    modePool = max(1, nModes - scenarioDef.missingModeCount + 1):nModes;
end

pickCount = min(numel(modePool), scenarioDef.missingModeCount);
pickIds = randperm(numel(modePool), pickCount);
missingModeIds = sort(modePool(pickIds));
end

function [stats, rawTable] = evaluateBasisSparseSensorsPlateRepeated( ...
    Ur, C, setData, healthy, PhiH, noiseLevel, nRepeats, evalOptions, ...
    seedBase, scenarioDef, sensorCoordsNominal)

rawRows = struct([]);
for iRep = 1:nRepeats
    rng(seedBase + iRep);
    Cuse = C;
    droppedSensor = NaN;
    biasInfo.sensorId = NaN;
    biasInfo.gainScale = 1.0;
    sensorBiasDx = NaN;
    sensorBiasDy = NaN;
    if scenarioDef.kind == "sensor_dropout"
        droppedSensor = randi(size(C, 1));
        keepRows = setdiff(1:size(C, 1), droppedSensor);
        Cuse = C(keepRows, :);
    end

    if scenarioDef.applySensorLocationBias
        sensorBiasDx = (2 * rand - 1) * scenarioDef.sensorCoordBiasRangeX;
        sensorBiasDy = (2 * rand - 1) * scenarioDef.sensorCoordBiasRangeY;
        biasedCoords = applyGlobalSensorBias( ...
            sensorCoordsNominal, sensorBiasDx, sensorBiasDy);
        Cuse = buildPlateDisplacementSensorMatrix(healthy, biasedCoords);
    end

    if scenarioDef.applySensorGainBias
        biasInfo.sensorId = randi(size(Cuse, 1));
        biasInfo.gainScale = scenarioDef.sensorGainScale;
    end

    metrics = evaluateBasisSparseSensorsPlate( ...
        Ur, Cuse, setData, healthy, PhiH, noiseLevel, evalOptions, biasInfo);

    rawRows(iRep).repeat_id = iRep; %#ok<AGROW>
    rawRows(iRep).dropped_sensor = droppedSensor;
    rawRows(iRep).biased_sensor = biasInfo.sensorId;
    rawRows(iRep).sensor_gain_scale = biasInfo.gainScale;
    rawRows(iRep).sensor_bias_dx = sensorBiasDx;
    rawRows(iRep).sensor_bias_dy = sensorBiasDy;
    rawRows(iRep).recon_err_full = metrics.reconErrFull;
    rawRows(iRep).di_err_mean = metrics.diErrMean;
    rawRows(iRep).di_err_max = metrics.diErrMax;
    rawRows(iRep).patch_accuracy = metrics.locAccuracy;
    rawRows(iRep).peak_location_error_mean = metrics.peakLocErrorMean;
    rawRows(iRep).soft_location_error_mean = metrics.softLocErrorMean;
end

rawTable = struct2table(rawRows);
stats.reconErrFullMean = mean(rawTable.recon_err_full);
stats.reconErrFullStd = std(rawTable.recon_err_full, 0);
stats.diErrMeanMean = mean(rawTable.di_err_mean);
stats.diErrMeanStd = std(rawTable.di_err_mean, 0);
stats.diErrMaxMean = mean(rawTable.di_err_max);
stats.diErrMaxStd = std(rawTable.di_err_max, 0);
stats.locAccuracyMean = mean(rawTable.patch_accuracy);
stats.locAccuracyStd = std(rawTable.patch_accuracy, 0);
stats.peakLocErrorMeanMean = mean(rawTable.peak_location_error_mean);
stats.peakLocErrorMeanStd = std(rawTable.peak_location_error_mean, 0);
stats.softLocErrorMeanMean = mean(rawTable.soft_location_error_mean);
stats.softLocErrorMeanStd = std(rawTable.soft_location_error_mean, 0);
end

function sensorCoordsOut = applyGlobalSensorBias(sensorCoordsIn, dx, dy)
sensorCoordsOut = sensorCoordsIn;
sensorCoordsOut(:, 1) = min(max(sensorCoordsOut(:, 1) + dx, 0.05), 0.95);
sensorCoordsOut(:, 2) = min(max(sensorCoordsOut(:, 2) + dy, 0.05), 0.95);
end

function metrics = evaluateBasisSparseSensorsPlate( ...
    Ur, C, setData, healthy, PhiH, noiseLevel, evalOptions, biasInfo)
Xhat = reconstructSparseSnapshots(Ur, C, setData, noiseLevel, biasInfo);
metrics.reconErrFull = norm(setData.Xfull - Xhat, "fro") / (norm(setData.Xfull, "fro") + eps);
[metrics.diErrMean, metrics.diErrMax, metrics.locAccuracy, ...
    metrics.peakLocErrorMean, metrics.softLocErrorMean] = ...
    evaluatePlateDamageIndicatorFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions);
end

function Xhat = reconstructSparseSnapshots(Ur, C, setData, noiseLevel, biasInfo)
nModes = setData.nModes;
nCases = setData.nCases;
Xhat = zeros(size(setData.Xfull));
A = C * Ur;
reg = 1e-8 * trace(A' * A) / max(size(A, 2), 1);
if reg <= 0
    reg = 1e-10;
end

for caseId = 1:nCases
    cols = (caseId - 1) * nModes + (1:nModes);
    for j = 1:nModes
        col = cols(j);
        y = C * setData.Xfull(:, col);
        if ~isnan(biasInfo.sensorId) && biasInfo.sensorId >= 1 && biasInfo.sensorId <= numel(y)
            y(biasInfo.sensorId) = biasInfo.gainScale * y(biasInfo.sensorId);
        end
        if noiseLevel > 0
            sigma = noiseLevel * max(std(y), 1e-12);
            y = y + sigma * randn(size(y));
        end
        coeff = (A' * A + reg * eye(size(A, 2))) \ (A' * y);
        Xhat(:, col) = Ur * coeff;
    end
end
end

function [diErrMean, diErrMax, locAccuracy, peakLocErrorMean, softLocErrorMean] = ...
    evaluatePlateDamageIndicatorFromSnapshots(Xhat, setData, healthy, PhiH, evalOptions)
nCases = setData.nCases;
nModes = setData.nModes;
diErrCase = zeros(nCases, 1);
locHit = zeros(nCases, 1);
peakLocError = zeros(nCases, 1);
softLocError = zeros(nCases, 1);

for caseId = 1:nCases
    cols = (caseId - 1) * nModes + (1:nModes);
    PhiTrue = setData.PhiCaseTrue{caseId};
    PhiHat = alignModeSigns(PhiTrue, Xhat(:, cols));
    [~, ~, diHat] = modalStrainEnergyIndex(healthy, PhiH, PhiHat, nModes);

    diTrue = setData.damageIndicators(:, caseId);
    trueMask = setData.damageMasks(:, caseId) > 0.5;
    trueCenter = setData.trueCenters(caseId, :);
    diErrCase(caseId) = norm(diTrue - diHat) / (norm(diTrue) + eps);

    [~, predElem] = max(diHat);
    locHit(caseId) = double(trueMask(predElem));
    predCenter = healthy.elemCenters(predElem, :) ./ [healthy.Lx, healthy.Ly];
    peakLocError(caseId) = norm(predCenter - trueCenter);

    softCenter = softDamageLocation2D(diHat, healthy, evalOptions.softLocPower);
    softLocError(caseId) = norm(softCenter - trueCenter);
end

diErrMean = mean(diErrCase);
diErrMax = max(diErrCase);
locAccuracy = mean(locHit);
peakLocErrorMean = mean(peakLocError);
softLocErrorMean = mean(softLocError);
end

function centerXY = softDamageLocation2D(diMap, healthy, powerValue)
diMap = max(diMap(:), 0);
weights = diMap .^ powerValue;
weightSum = sum(weights);
xElem = healthy.elemCenters(:, 1) / healthy.Lx;
yElem = healthy.elemCenters(:, 2) / healthy.Ly;

if weightSum <= eps
    [~, idx] = max(diMap);
    centerXY = [xElem(idx), yElem(idx)];
else
    centerXY = [sum(xElem .* weights) / weightSum, ...
        sum(yElem .* weights) / weightSum];
end
end

function plotUncertaintyRobustness(summaryTable, scenarioDefs, methodNames, shortNames, filePath)
scenarioNames = string({scenarioDefs.shortName});
metricFields = [ ...
    "di_err_mean", ...
    "soft_location_error_mean", ...
    "patch_accuracy_mean"];
stdFields = [ ...
    "di_err_std", ...
    "soft_location_error_std", ...
    "patch_accuracy_std"];
yLabels = [ ...
    "DI error", ...
    "Soft location error", ...
    "Patch accuracy"];

fig = figure("Color", "w", "Name", "Plate uncertainty robustness", ...
    "Position", [80, 80, 1320, 900]);
tiledlayout(3, 1, "TileSpacing", "compact", "Padding", "compact");

for iMetric = 1:numel(metricFields)
    nexttile;
    Y = zeros(numel(scenarioNames), numel(methodNames));
    E = zeros(numel(scenarioNames), numel(methodNames));

    for iScenario = 1:numel(scenarioNames)
        for iMethod = 1:numel(methodNames)
            mask = string(summaryTable.scenario_short) == scenarioNames(iScenario) & ...
                string(summaryTable.method) == methodNames(iMethod);
            Y(iScenario, iMethod) = summaryTable.(metricFields(iMetric))(mask);
            E(iScenario, iMethod) = summaryTable.(stdFields(iMetric))(mask);
        end
    end

    b = bar(categorical(scenarioNames, scenarioNames), Y);
    hold on;
    for iMethod = 1:numel(methodNames)
        errorbar(b(iMethod).XEndPoints, Y(:, iMethod), E(:, iMethod), ...
            "k.", "LineWidth", 0.8);
    end
    grid on;
    ylabel(yLabels(iMetric));
    xtickangle(25);
    if iMetric == 1
        legend(shortNames, "Location", "bestoutside");
    end
end

saveas(fig, filePath);
end

function writeMarkdownSummary(summaryTable, filePath)
fid = fopen(filePath, "w");
fprintf(fid, "| Scenario | Group | Method | Rank | DI error | Soft loc. error | Patch accuracy | Recon error |\n");
fprintf(fid, "|---|---|---|---:|---:|---:|---:|---:|\n");
for i = 1:height(summaryTable)
    fprintf(fid, "| %s | %s | %s | %d | %.4f +/- %.4f | %.4f +/- %.4f | %.4f +/- %.4f | %.4f +/- %.4f |\n", ...
        string(summaryTable.scenario(i)), ...
        string(summaryTable.uncertainty_group(i)), ...
        string(summaryTable.method(i)), ...
        summaryTable.best_rank_validation(i), ...
        summaryTable.di_err_mean(i), summaryTable.di_err_std(i), ...
        summaryTable.soft_location_error_mean(i), summaryTable.soft_location_error_std(i), ...
        summaryTable.patch_accuracy_mean(i), summaryTable.patch_accuracy_std(i), ...
        summaryTable.recon_err_full_mean(i), summaryTable.recon_err_full_std(i));
end
fclose(fid);
end

function writeNotes(outDir, scenarioDefs, methodNames, sourceRankNames, bestRanks, noiseLevel, nRepeats)
fid = fopen(fullfile(outDir, "plate_uncertainty_robustness_notes.txt"), "w");
fprintf(fid, "Plate uncertainty robustness\n");
fprintf(fid, "============================\n\n");
fprintf(fid, "Fixed nominal bases are tested on mismatched test data.\n");
fprintf(fid, "Sensor layout: S9. Measurement noise: %.1f%%. Repeats: %d.\n\n", ...
    100 * noiseLevel, nRepeats);
fprintf(fid, "Scenarios\n");
for i = 1:numel(scenarioDefs)
    fprintf(fid, "  %s | group = %s | E scale = %.3f | h scale = %.3f | boundary scale = %.3f | sensor gain scale = %.3f | modal corr = %.3f | modal mix = %.3f | mode-freq noise = %.3f | gap tol = %.3f | force swap = %d | missing modes = %d | sensor bias x/y = %.3f / %.3f\n", ...
        scenarioDefs(i).name, scenarioDefs(i).group, scenarioDefs(i).Escale, ...
        scenarioDefs(i).hscale, scenarioDefs(i).boundaryScale, ...
        scenarioDefs(i).sensorGainScale, ...
        scenarioDefs(i).modalFieldNoiseScale, ...
        scenarioDefs(i).modalNeighborMixScale, ...
        scenarioDefs(i).modeFreqNoiseScale, ...
        scenarioDefs(i).adjacentGapToleranceRel, ...
        scenarioDefs(i).forceNearestAdjacentSwap, ...
        scenarioDefs(i).missingModeCount, ...
        scenarioDefs(i).sensorCoordBiasRangeX, ...
        scenarioDefs(i).sensorCoordBiasRangeY);
end
fprintf(fid, "\nMethods and validation-best ranks\n");
for i = 1:numel(methodNames)
    fprintf(fid, "  %s | source = %s | rank = %d\n", ...
        methodNames(i), sourceRankNames(i), bestRanks(i));
end
fprintf(fid, "\nNote: a uniform E perturbation changes eigenfrequencies but not mode shapes for this linear undamped model, so it is expected to be a weak stress test for mode-shape-only localization.\n");
fprintf(fid, "Note: the one-sensor gain-bias case applies the same repeat-seeded biased channel across methods within each repeat so that the comparison stays paired rather than conflating method changes with different sensor anomalies.\n");
fprintf(fid, "Note: the upgraded modal-identification protocol separates spatially correlated mode-shape contamination, adjacent-mode misassignment induced by frequency perturbation, missing-mode stress, and a composite OMA-like chain.\n");
fprintf(fid, "Note: the sensor-location cases apply a repeat-seeded global offset to the S9 coordinates and then remap the sensors to the nearest plate displacement DOFs.\n");
fprintf(fid, "Note: the joint sensor anomaly and OMA-chain cases apply both coordinate bias and one-channel gain bias within the same repeat so that deployment-side sensing error is represented together with modal-identification error.\n");
fclose(fid);
end
