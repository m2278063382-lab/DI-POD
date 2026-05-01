function config = dipodConfig()
%DIPODCONFIG 全局配置和常量定义
%
% 输出:
%   config - 包含所有配置参数的结构体
%
% 配置分类:
%   - random: 随机数生成相关
%   - basis: 基选择相关
%   - sparse: 稀疏重构相关
%   - metrics: 损伤指标相关
%   - validation: 验证相关
%   - paths: 路径相关

%% 随机数生成配置
config.random.mainSeed = 23;           % 主随机种子
config.random.beamSeed = 23;           % 悬臂梁实验种子
config.random.plateSeed = 41;          % 板实验种子
config.random.robustnessSeed = 41;     % 鲁棒性实验种子
config.random.sensitivitySeed = 151;   % 敏感性分析种子

% 随机种子偏移量（用于不同实验）
config.random.seedOffset.method = 10000;
config.random.seedOffset.noise = 1000;
config.random.seedOffset.repeat = 1;

%% 基选择配置
config.basis.maxRank = 12;             % 最大基向量数
config.basis.rankSelectionRange.beam = 5:12;    % 梁秩选择范围
config.basis.rankSelectionRange.plate = 6:12;   % 板秩选择范围

% 曲率加权POD的lambda候选值
config.basis.curvatureLambda.beam = [0.03, 0.1, 0.3, 1, 3, 10, 30];
config.basis.curvatureLambda.plate = [0.03, 0.10, 0.30, 1.0, 3.0];

% 正交化容差
config.basis.orthTol.dictionary = 1e-10;   % 字典正交化容差
config.basis.orthTol.augmentation = 1e-12; % 基增广正交化容差

% 重构屏障
config.basis.reconBarrier.factor = 1.5;    % POD重构误差倍数
config.basis.reconBarrier.absolute = 1e-3; % 绝对容差

%% 稀疏重构配置
% Tikhonov正则化参数
config.sparse.tikhonov.alphaBeta = 1e-8;   % 自适应系数
config.sparse.tikhonov.betaMin = 1e-10;    % 最小正则化参数

% 传感器布局
config.sparse.sensorLayout.beam.S5 = [0.15, 0.35, 0.55, 0.75, 0.95];
config.sparse.sensorLayout.plate.S4 = makeSensorGrid([0.25, 0.75]);
config.sparse.sensorLayout.plate.S9 = makeSensorGrid([0.20, 0.50, 0.80]);
config.sparse.sensorLayout.plate.S16 = makeSensorGrid([0.20, 0.40, 0.60, 0.80]);

% 噪声水平
config.sparse.noiseLevels = [0.01, 0.03, 0.05];  % 1%, 3%, 5%
config.sparse.mainNoiseLevel = 0.03;             % 主要报告的噪声水平

%% 损伤指标配置
config.metrics.softLocPower = 4;           % 软定位幂次 (q)
config.metrics.patchRadius.beam = 0.15;    % 梁patch邻近度半径 (归一化)

% 目标函数权重 (默认值)
config.metrics.weights.wDI = 1.0;
config.metrics.weights.wLoc = 0.0;
config.metrics.weights.wSoftLoc = 1.0;
config.metrics.weights.wRecon = 0.05;
config.metrics.weights.wCurv = 0.05;
config.metrics.weights.wSparseDI = 1.0;
config.metrics.weights.wSparseSoft = 1.0;
config.metrics.weights.wSparsePatch = 0.0;  % 主要方法不使用patch项

% patch项扫描值
config.metrics.wSparsePatchScan = [0.00, 0.25, 0.50, 0.75, 1.00];
config.metrics.finalWSparsePatch = 0.25;    % 最终选择的patch权重

%% 验证配置
config.validation.noiseLevels = [0, 0.03];  % 验证噪声水平
config.validation.repeats.beam = 20;         % 梁验证重复次数
config.validation.repeats.plate = 20;        % 板验证重复次数
config.validation.repeats.sensitivity = 10; % 敏感性分析重复次数

%% 并行化配置
config.parallel.enabled = false;           % 是否启用并行
config.parallel.numWorkers = [];            % 工作进程数（空=自动）

%% 路径配置
config.paths.root = fileparts(mfilename("fullpath"));
config.paths.utils = fullfile(fileparts(mfilename("fullpath")), "utils");
config.paths.results = fullfile(config.paths.root, "results");
config.paths.tests = fullfile(config.paths.root, "tests");

%% 内部辅助函数
    function coords = makeSensorGrid(grid)
        [X, Y] = meshgrid(grid, grid);
        coords = [X(:), Y(:)];
    end
end
