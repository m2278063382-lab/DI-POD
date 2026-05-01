function [mseHealthy, mseDamaged, damageIndex] = modalStrainEnergyIndex( ...
    referenceModel, PhiHealthy, PhiDamaged, nModes)
%MODALSTRAINENERGYINDEX Compute an MSE-based damage indicator.
%
% The healthy stiffness is used for both healthy and damaged mode shapes.
% This makes the indicator depend on changes in the mode-shape strain
% energy distribution rather than directly inserting the known damaged
% stiffness into the feature.

mseHealthy = elementModalStrainEnergy(referenceModel, PhiHealthy, nModes);
mseDamaged = elementModalStrainEnergy(referenceModel, PhiDamaged, nModes);

featureHealthy = sum(mseHealthy, 2);
featureDamaged = sum(mseDamaged, 2);

raw = abs(featureDamaged - featureHealthy) ./ (abs(featureHealthy) + eps);
if max(raw) > 0
    damageIndex = raw / max(raw);
else
    damageIndex = raw;
end
end

function mse = elementModalStrainEnergy(model, Phi, nModes)
nModes = min(nModes, size(Phi, 2));
mse = zeros(model.nElem, nModes);

for j = 1:nModes
    phi = Phi(:, j);
    totalEnergy = phi.' * model.K0 * phi;
    for e = 1:model.nElem
        dofs = model.elemDofs{e};
        phiE = phi(dofs);
        elemEnergy = phiE.' * model.elemK0{e} * phiE;
        mse(e, j) = elemEnergy / (totalEnergy + eps);
    end
end
end
