function [mseHealthy, mseDamaged, damageIndex] = modalStrainEnergyIndex( ...
    referenceModel, PhiHealthy, PhiDamaged, nModes)
%MODALSTRAINENERGYINDEX 基于模态应变能的损伤指标计算
%
% 输入:
%   referenceModel - 健康状态模型结构体，包含:
%       .K0        - 全局刚度矩阵 (nDof x nDof)
%       .nElem     - 单元数量
%       .elemDofs  - 单元自由度列表 (cell array)
%       .elemK0    - 单元刚度矩阵列表 (cell array)
%   PhiHealthy     - 健康模态振型矩阵 (nDof x nModes)
%   PhiDamaged     - 损伤模态振型矩阵 (nDof x nModes)
%   nModes         - 使用的模态数量
%
% 输出:
%   mseHealthy     - 健康状态单元模态应变能 (nElem x nModes)
%   mseDamaged     - 损伤状态单元模态应变能 (nElem x nModes)
%   damageIndex    - 归一化损伤指标 (nElem x 1)，范围[0,1]
%
% 算法:
%   基于Shi等(1998)的方法，通过比较健康和损伤状态的模态应变能分布来定位损伤。
%   损伤指标定义为:
%       DI = |feature_damaged - feature_healthy| / (|feature_healthy| + eps)
%   然后归一化到[0,1]范围。
%
% 参考文献:
%   Shi ZY, Law SS, Zhang LM. Structural damage localization from modal
%   strain energy change. Journal of Sound and Vibration. 1998;218(5):825-844.
%
% 示例:
%   [mseH, mseD, DI] = modalStrainEnergyIndex(model, PhiH, PhiD, 6);
%
% 作者: DI-POD项目
% 日期: 2024

%% 输入验证
validateattributes(referenceModel, 'struct', {'nonempty'}, mfilename);
validateattributes(PhiHealthy, 'numeric', {'2d', 'real'}, mfilename);
validateattributes(PhiDamaged, 'numeric', {'2d', 'real'}, mfilename);
validateattributes(nModes, 'numeric', {'scalar', 'integer', 'positive'}, mfilename);

% 检查必需字段
requiredFields = {'K0', 'nElem', 'elemDofs', 'elemK0'};
for i = 1:numel(requiredFields)
    if ~isfield(referenceModel, requiredFields{i})
        error('modalStrainEnergyIndex:MissingField', ...
            'referenceModel缺少必需字段: %s', requiredFields{i});
    end
end

% 检查维度一致性
nDof = size(PhiHealthy, 1);
if size(PhiDamaged, 1) ~= nDof
    error('modalStrainEnergyIndex:DimensionMismatch', ...
        'PhiHealthy和PhiDamaged的行数必须相同');
end
if nModes > size(PhiHealthy, 2) || nModes > size(PhiDamaged, 2)
    error('modalStrainEnergyIndex:InsufficientModes', ...
        '请求的模态数(%d)超过可用模态数', nModes);
end

%% 计算单元模态应变能
mseHealthy = computeElementMSE(referenceModel, PhiHealthy, nModes);
mseDamaged = computeElementMSE(referenceModel, PhiDamaged, nModes);

%% 计算损伤指标
% 对所有模态求和得到总应变能特征
featureHealthy = sum(mseHealthy, 2);
featureDamaged = sum(mseDamaged, 2);

% 计算相对变化
raw = abs(featureDamaged - featureHealthy) ./ (abs(featureHealthy) + eps);

% 归一化到[0,1]
if max(raw) > 0
    damageIndex = raw / max(raw);
else
    damageIndex = raw;
end
end

%% 内部函数：计算单元模态应变能
function mse = computeElementMSE(model, Phi, nModes)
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
