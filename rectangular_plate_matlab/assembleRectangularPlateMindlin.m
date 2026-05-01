function model = assembleRectangularPlateMindlin(params, damage)
%ASSEMBLERECTANGULARPLATEMINDLIN Assemble a clamped-free rectangular plate.
%
% The plate uses Q4 Mindlin plate elements with 3 DOFs per node:
%   [w, theta_x, theta_y]
%
% Damage is modeled as a local stiffness reduction on selected elements.

if nargin < 2 || isempty(damage)
    damage = struct("elements", [], "severity", []);
else
    damage = normalizeDamageDefinition(params, damage);
end

nNodeX = params.nElemX + 1;
nNodeY = params.nElemY + 1;
nNode = nNodeX * nNodeY;
nElem = params.nElemX * params.nElemY;
nDof = 3 * nNode;

hx = params.Lx / params.nElemX;
hy = params.Ly / params.nElemY;

nodeCoords = zeros(nNode, 2);
for iY = 1:nNodeY
    for iX = 1:nNodeX
        nodeId = localNodeId(iX, iY, nNodeX);
        nodeCoords(nodeId, :) = [(iX - 1) * hx, (iY - 1) * hy];
    end
end

K = zeros(nDof);
K0 = zeros(nDof);
M = zeros(nDof);
elemDofs = cell(nElem, 1);
elemK = cell(nElem, 1);
elemK0 = cell(nElem, 1);
elemM = cell(nElem, 1);
elemConnectivity = zeros(nElem, 4);
elemCenters = zeros(nElem, 2);
elemThickness = zeros(nElem, 1);

elemId = 0;
for iY = 1:params.nElemY
    for iX = 1:params.nElemX
        elemId = elemId + 1;

        n1 = localNodeId(iX, iY, nNodeX);
        n2 = localNodeId(iX + 1, iY, nNodeX);
        n3 = localNodeId(iX + 1, iY + 1, nNodeX);
        n4 = localNodeId(iX, iY + 1, nNodeX);
        nodes = [n1, n2, n3, n4];

        coords = nodeCoords(nodes, :);
        hElem = params.h * baseThicknessFactor(iX, iY, params);
        [Ke0, Me] = mindlinPlateElementQ4( ...
            params.E, params.nu, params.rho, hElem, coords);

        factor = uncertaintyStiffnessFactor(iX, iY, params) * damageFactorForElement(elemId, damage);
        Ke = factor * Ke0;

        dofs = reshape([3 * nodes - 2; 3 * nodes - 1; 3 * nodes], 1, []);

        K(dofs, dofs) = K(dofs, dofs) + Ke;
        K0(dofs, dofs) = K0(dofs, dofs) + Ke0;
        M(dofs, dofs) = M(dofs, dofs) + Me;

        elemDofs{elemId} = dofs;
        elemK{elemId} = Ke;
        elemK0{elemId} = Ke0;
        elemM{elemId} = Me;
        elemConnectivity(elemId, :) = nodes;
        elemCenters(elemId, :) = mean(coords, 1);
        elemThickness(elemId) = hElem;
    end
end

fixedNodes = find(abs(nodeCoords(:, 1)) <= 1e-12);
fixedDofs = reshape([3 * fixedNodes - 2, 3 * fixedNodes - 1, 3 * fixedNodes].', [], 1);
freeDofs = setdiff(1:nDof, fixedDofs);

model.K = K;
model.K0 = K0;
model.M = M;
model.Kff = K(freeDofs, freeDofs);
model.Mff = M(freeDofs, freeDofs);
model.fixedDofs = fixedDofs;
model.freeDofs = freeDofs;
model.nElem = nElem;
model.nElemX = params.nElemX;
model.nElemY = params.nElemY;
model.nNode = nNode;
model.nNodeX = nNodeX;
model.nNodeY = nNodeY;
model.nDof = nDof;
model.Lx = params.Lx;
model.Ly = params.Ly;
model.hx = hx;
model.hy = hy;
model.nodeCoords = nodeCoords;
model.elemCenters = elemCenters;
model.elemConnectivity = elemConnectivity;
model.elemThickness = elemThickness;
model.elemDofs = elemDofs;
model.elemK = elemK;
model.elemK0 = elemK0;
model.elemM = elemM;
model.wDofs = 1:3:nDof;
model.thetaXDofs = 2:3:nDof;
model.thetaYDofs = 3:3:nDof;
model.damage = damage;
end

function factor = baseThicknessFactor(iX, iY, params)
factor = 1.0;
if ~isfield(params, "baseThicknessScaleMatrix") || isempty(params.baseThicknessScaleMatrix)
    return;
end

scaleMatrix = params.baseThicknessScaleMatrix;
if ~isequal(size(scaleMatrix), [params.nElemY, params.nElemX])
    error("params.baseThicknessScaleMatrix must have size [nElemY, nElemX].");
end

factor = max(0.05, scaleMatrix(iY, iX));
end

function nodeId = localNodeId(iX, iY, nNodeX)
nodeId = (iY - 1) * nNodeX + iX;
end

function damage = normalizeDamageDefinition(params, damage)
if isfield(damage, "element") && ~isfield(damage, "elements")
    damage.elements = damage.element;
end

if ~isfield(damage, "elements") || isempty(damage.elements)
    if isfield(damage, "xOverLx") && isfield(damage, "yOverLy")
        if ~isfield(damage, "spanXOverLx")
            damage.spanXOverLx = 1 / params.nElemX;
        end
        if ~isfield(damage, "spanYOverLy")
            damage.spanYOverLy = 1 / params.nElemY;
        end
        damage.elements = findPlatePatchElements( ...
            params.nElemX, params.nElemY, ...
            damage.xOverLx, damage.yOverLy, ...
            damage.spanXOverLx, damage.spanYOverLy);
    else
        damage.elements = [];
    end
end

if ~isfield(damage, "severity")
    damage.severity = [];
end
end

function factor = damageFactorForElement(elemId, damage)
factor = 1.0;
if ~isfield(damage, "elements") || isempty(damage.elements)
    return;
end

idx = find(damage.elements == elemId, 1);
if isempty(idx)
    return;
end

if isempty(damage.severity)
    severity = 0.0;
elseif isscalar(damage.severity)
    severity = damage.severity;
else
    severity = damage.severity(idx);
end

factor = max(0.0, 1.0 - severity);
end

function factor = uncertaintyStiffnessFactor(iX, iY, params)
% Optional uncertainty hooks:
%   1) scale the first element column next to the clamped edge to emulate
%      imperfect boundary stiffness; and
%   2) impose a smooth x-direction stiffness gradient to emulate
%      spatially nonuniform effective material properties.
factor = 1.0;
if isfield(params, "boundaryStiffnessScale") && iX == 1
    factor = factor * max(0.05, params.boundaryStiffnessScale);
end

if isfield(params, "stiffnessGradientXAmplitude") && abs(params.stiffnessGradientXAmplitude) > 1e-12
    xNorm = (iX - 0.5) / params.nElemX;
    gradFactor = 1.0 + params.stiffnessGradientXAmplitude * (2.0 * xNorm - 1.0);
    factor = factor * max(0.05, gradFactor);
end
end
