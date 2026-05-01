function PhiB = alignModeSigns(PhiA, PhiB)
%ALIGNMODESIGNS Flip mode signs so paired modes have positive dot product.

nModes = min(size(PhiA, 2), size(PhiB, 2));
for i = 1:nModes
    if PhiA(:, i).' * PhiB(:, i) < 0
        PhiB(:, i) = -PhiB(:, i);
    end
end
end
