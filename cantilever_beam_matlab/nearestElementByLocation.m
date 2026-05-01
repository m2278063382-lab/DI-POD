function elemId = nearestElementByLocation(xOverL, nElem)
%NEARESTELEMENTBYLOCATION Return the element closest to normalized x/L.

centers = ((1:nElem) - 0.5) / nElem;
[~, elemId] = min(abs(centers - xOverL));
end
