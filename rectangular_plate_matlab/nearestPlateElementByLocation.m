function elemId = nearestPlateElementByLocation(xOverLx, yOverLy, nElemX, nElemY)
%NEARESTPLATEELEMENTBYLOCATION Nearest plate element to a normalized point.

xId = min(max(round(xOverLx * nElemX + 0.5), 1), nElemX);
yId = min(max(round(yOverLy * nElemY + 0.5), 1), nElemY);
elemId = (yId - 1) * nElemX + xId;
end
