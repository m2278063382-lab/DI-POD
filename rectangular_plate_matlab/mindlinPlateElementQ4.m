function [Ke0, Me, parts] = mindlinPlateElementQ4(E, nu, rho, h, coords)
%MINDLINPLATEELEMENTQ4 Q4 Mindlin plate element with 3 DOFs per node.
%
% DOF order per node:
%   [w, theta_x, theta_y]
%
% The element uses:
%   - 2x2 Gauss integration for bending and mass
%   - 1x1 reduced integration for shear
%
% This is a compact research prototype suitable for the present SHM ROM
% benchmark. It is not intended to replace a production-grade shell
% element.

if ~isequal(size(coords), [4, 2])
    error("coords must be a 4x2 matrix.");
end

Db = E * h^3 / (12 * (1 - nu^2)) * ...
    [1, nu, 0;
     nu, 1, 0;
     0, 0, (1 - nu) / 2];

G = E / (2 * (1 + nu));
kappa = 5 / 6;
Ds = kappa * G * h * eye(2);

massDensity = diag([rho * h, rho * h^3 / 12, rho * h^3 / 12]);

KeB = zeros(12);
KeS = zeros(12);
Me = zeros(12);

gauss2 = [-1, 1] / sqrt(3);
for iXi = 1:2
    for iEta = 1:2
        xi = gauss2(iXi);
        eta = gauss2(iEta);
        [N, dNdx, dNdy, detJ] = shapeQ4(xi, eta, coords);

        Bb = bendingMatrix(dNdx, dNdy);
        Nmat = interpolationMatrix(N);

        KeB = KeB + Bb.' * Db * Bb * detJ;
        Me = Me + Nmat.' * massDensity * Nmat * detJ;
    end
end

% Reduced integration is used on the shear part to reduce shear locking.
[N, dNdx, dNdy, detJ] = shapeQ4(0.0, 0.0, coords);
Bs = shearMatrix(N, dNdx, dNdy);
KeS = KeS + Bs.' * Ds * Bs * detJ * 4.0;

Ke0 = KeB + KeS;
Ke0 = 0.5 * (Ke0 + Ke0.');
Me = 0.5 * (Me + Me.');

parts.Kb = KeB;
parts.Ks = KeS;
end

function [N, dNdx, dNdy, detJ] = shapeQ4(xi, eta, coords)
N = 0.25 * [ ...
    (1 - xi) * (1 - eta), ...
    (1 + xi) * (1 - eta), ...
    (1 + xi) * (1 + eta), ...
    (1 - xi) * (1 + eta)];

dNdxi = 0.25 * [ ...
    -(1 - eta), ...
     (1 - eta), ...
     (1 + eta), ...
    -(1 + eta)];

dNdeta = 0.25 * [ ...
    -(1 - xi), ...
    -(1 + xi), ...
     (1 + xi), ...
     (1 - xi)];

J = [dNdxi; dNdeta] * coords;
detJ = det(J);
if detJ <= 0
    error("Invalid element Jacobian.");
end

gradN = J \ [dNdxi; dNdeta];
dNdx = gradN(1, :);
dNdy = gradN(2, :);
end

function Bb = bendingMatrix(dNdx, dNdy)
Bb = zeros(3, 12);
for iNode = 1:4
    cols = (iNode - 1) * 3 + (1:3);
    Bb(:, cols) = [ ...
        0,         dNdx(iNode), 0;
        0,         0,           dNdy(iNode);
        0,         dNdy(iNode), dNdx(iNode)];
end
end

function Bs = shearMatrix(N, dNdx, dNdy)
Bs = zeros(2, 12);
for iNode = 1:4
    cols = (iNode - 1) * 3 + (1:3);
    Bs(:, cols) = [ ...
        dNdx(iNode), -N(iNode), 0;
        dNdy(iNode), 0,         -N(iNode)];
end
end

function Nmat = interpolationMatrix(N)
Nmat = zeros(3, 12);
for iNode = 1:4
    cols = (iNode - 1) * 3 + (1:3);
    Nmat(:, cols) = diag([N(iNode), N(iNode), N(iNode)]);
end
end
