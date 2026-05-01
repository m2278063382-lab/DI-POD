function PhiFull = expandFreeModes(PhiFree, freeDofs, nDof)
%EXPANDFREEMODES Insert constrained DOFs as zeros.

PhiFull = zeros(nDof, size(PhiFree, 2));
PhiFull(freeDofs, :) = PhiFree;
end
