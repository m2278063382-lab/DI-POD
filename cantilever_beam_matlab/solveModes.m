function [Phi, freqHz] = solveModes(K, M, nModes)
%SOLVEMODES Solve K phi = omega^2 M phi and mass-normalize modes.

[V, D] = eig(K, M);
omega2 = real(diag(D));

valid = omega2 > 1e-8 & isfinite(omega2);
omega2 = omega2(valid);
V = V(:, valid);

[omega2, order] = sort(omega2, "ascend");
V = V(:, order);

nKeep = min(nModes, numel(omega2));
omega2 = omega2(1:nKeep);
Phi = V(:, 1:nKeep);

for i = 1:nKeep
    scale = sqrt(Phi(:, i).' * M * Phi(:, i));
    Phi(:, i) = Phi(:, i) / scale;
end

freqHz = sqrt(omega2) / (2 * pi);
end
