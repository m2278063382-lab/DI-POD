function model = assembleCantileverEB(params, damage)
%ASSEMBLECANTILEVEREB Assemble an Euler-Bernoulli cantilever beam.
%
% Each node has two DOFs: transverse displacement w and rotation theta.
% Damage is modeled as a stiffness reduction in one or more elements.

if nargin < 2 || isempty(damage)
    damage.elements = [];
    damage.severity = [];
elseif isfield(damage, "element") && ~isfield(damage, "elements")
    damage.elements = damage.element;
end

nElem = params.nElem;
nNode = nElem + 1;
nDof = 2 * nNode;
L = params.L;
le = L / nElem;
A = params.b * params.h;
I = params.b * params.h^3 / 12;

K = zeros(nDof);
K0 = zeros(nDof);
M = zeros(nDof);
elemDofs = cell(nElem, 1);
elemK = cell(nElem, 1);
elemK0 = cell(nElem, 1);
elemM = cell(nElem, 1);

[Ke0, Me] = beamElementEB(params.E, I, A, params.rho, le);

for e = 1:nElem
    dofs = [2*e - 1, 2*e, 2*e + 1, 2*e + 2];
    factor = damageFactorForElement(e, damage);
    Ke = factor * Ke0;

    K(dofs, dofs) = K(dofs, dofs) + Ke;
    K0(dofs, dofs) = K0(dofs, dofs) + Ke0;
    M(dofs, dofs) = M(dofs, dofs) + Me;

    elemDofs{e} = dofs;
    elemK{e} = Ke;
    elemK0{e} = Ke0;
    elemM{e} = Me;
end

fixedDofs = [1, 2];
freeDofs = setdiff(1:nDof, fixedDofs);

model.K = K;
model.K0 = K0;
model.M = M;
model.Kff = K(freeDofs, freeDofs);
model.Mff = M(freeDofs, freeDofs);
model.fixedDofs = fixedDofs;
model.freeDofs = freeDofs;
model.nElem = nElem;
model.nNode = nNode;
model.nDof = nDof;
model.L = L;
model.le = le;
model.nodeCoords = linspace(0, L, nNode);
model.elemCenters = ((1:nElem) - 0.5) * le;
model.elemDofs = elemDofs;
model.elemK = elemK;
model.elemK0 = elemK0;
model.elemM = elemM;
model.damage = damage;
end

function factor = damageFactorForElement(e, damage)
factor = 1.0;
if ~isfield(damage, "elements") || isempty(damage.elements)
    return;
end

idx = find(damage.elements == e, 1);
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
