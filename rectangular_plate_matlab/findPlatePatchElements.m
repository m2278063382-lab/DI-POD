function elements = findPlatePatchElements(nElemX, nElemY, xOverLx, yOverLy, spanXOverLx, spanYOverLy)
%FINDPLATEPATCHELEMENTS Return elements inside a rectangular damage patch.
%
% All coordinates are normalized by plate length/width and therefore lie
% in [0, 1].

if nargin < 5 || isempty(spanXOverLx)
    spanXOverLx = 1 / nElemX;
end
if nargin < 6 || isempty(spanYOverLy)
    spanYOverLy = 1 / nElemY;
end

xCenters = ((1:nElemX) - 0.5) / nElemX;
yCenters = ((1:nElemY) - 0.5) / nElemY;

elements = [];
for iY = 1:nElemY
    for iX = 1:nElemX
        if abs(xCenters(iX) - xOverLx) <= spanXOverLx / 2 + eps && ...
                abs(yCenters(iY) - yOverLy) <= spanYOverLy / 2 + eps
            elemId = (iY - 1) * nElemX + iX;
            elements(end + 1, 1) = elemId; %#ok<AGROW>
        end
    end
end

if isempty(elements)
    elements = nearestPlateElementByLocation(xOverLx, yOverLy, nElemX, nElemY);
end
end
