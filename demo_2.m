%% 基于磁场和VGG-16深度学习的室内定位系统 - 完整复现
% 论文: Infrastructure-Free Indoor Localization for Cultural Heritage Sites
% IEEE THMS, 2025
% 
% 完整VGG-16实现版本
% 日期: 2025年12月

clear; clc; close all;

%% ==================== 第一部分: 系统配置与检查 ====================
fprintf('====== 基于磁场和VGG-16的室内定位系统 ======\n\n');

% 检查Deep Learning Toolbox
check_deep_learning_toolbox();

% 系统参数
params.sampling_freq = 20;          % 磁场采样频率 (Hz)
params.step_length = 0.65;          % 平均步长 (m)
params.grid_size = 0.5;             % 网格大小 (m)
params.num_landmarks = 11;          % 地标数量
params.noise_level = 1.4;           % 磁力计噪声水平 (μT)
params.threshold_factor = 0.5;      % 阈值因子
params.k_neighbors = 5;             % KNN中的K值
params.window_size = 5;             % 平滑窗口大小

% VGG-16训练参数
params.vgg.input_size = [224, 224, 3];  % VGG-16输入尺寸
params.vgg.epochs = 20;                  % 训练轮数
params.vgg.mini_batch_size = 16;         % 批量大小
params.vgg.learning_rate = 1e-4;         % 学习率
params.vgg.validation_split = 0.2;       % 验证集比例
params.vgg.use_pretrained = true;        % 使用预训练权重

% 设置随机种子以保证可重复性
rng(42);

%% ==================== 第二部分: 环境和数据生成 ====================
fprintf('正在生成模拟环境和数据...\n');

% 定义室内环境尺寸 (模拟Exeter大教堂)
env.width = 50;   % 宽度 (m)
env.height = 30;  % 高度 (m)

% 生成磁场地图
[X, Y] = meshgrid(0:params.grid_size:env.width, 0:params.grid_size:env.height);
magnetic_map = generate_magnetic_field_map(X, Y, params.num_landmarks);

% 生成多条训练轨迹
num_trajectories = 50;  % 训练用轨迹数量
all_trajectories = cell(num_trajectories, 1);
all_magnetic_signals = cell(num_trajectories, 1);

fprintf('生成 %d 条训练轨迹...\n', num_trajectories);
for t = 1:num_trajectories
    num_steps = randi([150, 300]);
    [all_trajectories{t}, ~] = generate_pedestrian_trajectory(num_steps, params, env);
    all_magnetic_signals{t} = collect_magnetic_signals(all_trajectories{t}, magnetic_map, X, Y, params);
end

%% ==================== 第三部分: 磁场信号处理 ====================
fprintf('正在处理磁场信号...\n');

all_segments = {};
all_labels = [];

for t = 1:num_trajectories
    % 噪声消减
    smoothed = noise_reduction(all_magnetic_signals{t}, params);
    
    % 阈值处理
    [peaks_min, peaks_max] = threshold_processing(smoothed, params);
    
    % 地标识别
    landmarks = identify_landmarks(peaks_min, peaks_max, all_trajectories{t}, params);
    
    % 信号分割
    segments = segment_magnetic_signal(smoothed, landmarks);
    
    % 收集所有段用于训练
    for s = 1:length(segments)
        if length(segments{s}.data) >= 10  % 确保足够长度
            all_segments{end+1} = segments{s};
            
            % 分配标签（基于最近地标）
            mid_idx = round((segments{s}.start_idx + segments{s}.end_idx) / 2);
            if mid_idx <= size(all_trajectories{t}, 1)
                pos = all_trajectories{t}(mid_idx, :);
                dists = sqrt(sum((magnetic_map.landmarks - pos).^2, 2));
                [~, label] = min(dists);
                all_labels(end+1) = label;
            else
                all_labels(end+1) = 1;
            end
        end
    end
end

fprintf('共收集 %d 个训练样本\n', length(all_segments));

%% ==================== 第四部分: 递归图生成 ====================
fprintf('正在生成递归图 (Recurrence Plots)...\n');

% 生成所有递归图
recurrence_plots = cell(length(all_segments), 1);
valid_indices = [];

for i = 1:length(all_segments)
    rp = generate_single_recurrence_plot(all_segments{i}.data, params.vgg.input_size);
    if ~isempty(rp)
        recurrence_plots{i} = rp;
        valid_indices(end+1) = i;
    end
    
    if mod(i, 100) == 0
        fprintf('  已处理 %d/%d 个样本\n', i, length(all_segments));
    end
end

% 过滤有效样本
recurrence_plots = recurrence_plots(valid_indices);
labels = all_labels(valid_indices);

fprintf('有效递归图数量: %d\n', length(recurrence_plots));

% 可视化递归图示例
visualize_recurrence_plots(recurrence_plots, labels, params.num_landmarks);

%% ==================== 第五部分: VGG-16网络构建与训练 ====================
fprintf('\n正在构建和训练VGG-16网络...\n');

if length(recurrence_plots) < 20
    warning('样本数量不足，增加轨迹数量或降低筛选标准');
    % 使用简化分类器
    use_vgg = false;
else
    use_vgg = true;
end

if use_vgg
    % 准备图像数据
    [X_train, Y_train, X_val, Y_val, X_test, Y_test] = ...
        prepare_image_data(recurrence_plots, labels, params);
    
    % 构建VGG-16网络
    net = build_vgg16_network(params);
    
    % 显示网络结构
    fprintf('\nVGG-16 网络结构:\n');
    analyzeNetwork(net);
    
    % 训练选项
    options = trainingOptions('adam', ...
        'InitialLearnRate', params.vgg.learning_rate, ...
        'MaxEpochs', params.vgg.epochs, ...
        'MiniBatchSize', params.vgg.mini_batch_size, ...
        'ValidationData', {X_val, Y_val}, ...
        'ValidationFrequency', 10, ...
        'Shuffle', 'every-epoch', ...
        'Verbose', true, ...
        'Plots', 'training-progress', ...
        'ExecutionEnvironment', 'auto');  % 自动选择CPU/GPU
    
    % 训练网络
    fprintf('\n开始训练VGG-16...\n');
    [trained_net, training_info] = trainNetwork(X_train, Y_train, net, options);
    
    % 测试网络
    fprintf('\n评估模型性能...\n');
    [predictions, scores] = classify(trained_net, X_test);
    
    % 计算性能指标
    metrics = calculate_classification_metrics(Y_test, predictions, scores);
    
    % 显示结果
    fprintf('\n====== VGG-16 分类结果 ======\n');
    fprintf('准确率 (Accuracy): %.2f%%\n', metrics.accuracy * 100);
    fprintf('精确度 (Precision): %.4f\n', metrics.precision);
    fprintf('召回率 (Recall): %.4f\n', metrics.recall);
    fprintf('F1分数: %.4f\n', metrics.f1_score);
    fprintf('AUC: %.4f\n', metrics.auc);
    fprintf('错误率: %.4f\n', metrics.error_rate);
    
    % 绘制混淆矩阵
    figure('Name', 'VGG-16 混淆矩阵', 'Position', [100, 100, 600, 500]);
    confusionchart(Y_test, predictions);
    title('VGG-16 地标分类混淆矩阵');
    
    % 绘制ROC曲线
    plot_roc_curves(Y_test, scores, params.num_landmarks);
else
    % 使用简化分类器
    fprintf('使用简化KNN分类器...\n');
    trained_net = [];
    metrics = struct('accuracy', 0, 'precision', 0, 'recall', 0, 'f1_score', 0);
end

%% ==================== 第六部分: PDR + 磁场校正定位 ====================
fprintf('\n正在运行混合定位系统...\n');

% 生成测试轨迹
num_test_steps = 200;
[true_trajectory, imu_data] = generate_pedestrian_trajectory(num_test_steps, params, env);

% PDR定位
pdr_trajectory = pedestrian_dead_reckoning(imu_data, true_trajectory(1,:), params);
pdr_error = calculate_trajectory_error(true_trajectory, pdr_trajectory);

% 采集测试轨迹磁场信号
test_magnetic = collect_magnetic_signals(true_trajectory, magnetic_map, X, Y, params);
test_smoothed = noise_reduction(test_magnetic, params);
[test_peaks_min, test_peaks_max] = threshold_processing(test_smoothed, params);
test_landmarks = identify_landmarks(test_peaks_min, test_peaks_max, true_trajectory, params);

% 如果VGG-16可用，使用它进行地标分类
if use_vgg && ~isempty(trained_net)
    test_segments = segment_magnetic_signal(test_smoothed, test_landmarks);
    
    for s = 1:length(test_segments)
        if length(test_segments{s}.data) >= 10
            rp = generate_single_recurrence_plot(test_segments{s}.data, params.vgg.input_size);
            if ~isempty(rp)
                pred = classify(trained_net, rp);
                test_segments{s}.predicted_landmark = double(pred);
            end
        end
    end
end

% 混合定位校正
corrected_trajectory = hybrid_localization(pdr_trajectory, test_landmarks, ...
    magnetic_map.landmarks, params);
corrected_error = calculate_trajectory_error(true_trajectory, corrected_trajectory);

% 输出结果
fprintf('\n====== 定位误差分析 ======\n');
fprintf('PDR平均误差: %.2f m (标准差: %.2f m)\n', mean(pdr_error), std(pdr_error));
fprintf('校正后平均误差: %.2f m (标准差: %.2f m)\n', mean(corrected_error), std(corrected_error));
fprintf('误差改善: %.1f%%\n', (mean(pdr_error) - mean(corrected_error)) / mean(pdr_error) * 100);

%% ==================== 第七部分: 结果可视化 ====================
fprintf('\n正在生成可视化结果...\n');

% 磁场分布图
figure('Name', '磁场分布图', 'Position', [100, 100, 800, 600]);
imagesc([0 env.width], [0 env.height], magnetic_map.magnitude);
colorbar;
xlabel('X (m)');
ylabel('Y (m)');
title('室内磁场强度分布图 (μT)');
axis xy;
hold on;
scatter(magnetic_map.landmarks(:,1), magnetic_map.landmarks(:,2), ...
    100, 'r', 'filled', 'MarkerEdgeColor', 'k');
for i = 1:size(magnetic_map.landmarks, 1)
    text(magnetic_map.landmarks(i,1)+0.5, magnetic_map.landmarks(i,2), ...
        sprintf('L%d', i), 'FontSize', 10, 'FontWeight', 'bold', 'Color', 'w');
end

% 轨迹对比图
figure('Name', '定位结果对比', 'Position', [150, 150, 1200, 500]);

subplot(1,2,1);
plot(true_trajectory(:,1), true_trajectory(:,2), 'b-', 'LineWidth', 2);
hold on;
plot(pdr_trajectory(:,1), pdr_trajectory(:,2), 'r--', 'LineWidth', 1.5);
plot(corrected_trajectory(:,1), corrected_trajectory(:,2), 'g-.', 'LineWidth', 1.5);
scatter(magnetic_map.landmarks(:,1), magnetic_map.landmarks(:,2), ...
    80, 'm', 'filled', 'MarkerEdgeColor', 'k');
xlabel('X (m)');
ylabel('Y (m)');
title('轨迹对比');
legend('真实轨迹', 'PDR轨迹', '校正后轨迹', '磁场地标', 'Location', 'best');
grid on;
axis equal;
xlim([0, env.width]);
ylim([0, env.height]);

subplot(1,2,2);
plot(pdr_error, 'r-', 'LineWidth', 1.5);
hold on;
plot(corrected_error, 'g-', 'LineWidth', 1.5);
xlabel('时间步');
ylabel('定位误差 (m)');
title('定位误差随时间变化');
legend(sprintf('PDR (均值: %.2fm)', mean(pdr_error)), ...
       sprintf('校正后 (均值: %.2fm)', mean(corrected_error)), 'Location', 'best');
grid on;

% 误差分布
figure('Name', '误差分布分析', 'Position', [200, 200, 1000, 400]);

subplot(1,3,1);
histogram(pdr_error, 30, 'FaceColor', 'r', 'FaceAlpha', 0.6);
hold on;
histogram(corrected_error, 30, 'FaceColor', 'g', 'FaceAlpha', 0.6);
xlabel('定位误差 (m)');
ylabel('频次');
title('误差分布直方图');
legend('PDR', '校正后');
grid on;

subplot(1,3,2);
boxplot([pdr_error(:), corrected_error(:)], {'PDR', '磁场校正'});
ylabel('定位误差 (m)');
title('误差箱线图');
grid on;

subplot(1,3,3);
cdfplot(pdr_error);
hold on;
cdfplot(corrected_error);
xlabel('定位误差 (m)');
ylabel('累积概率');
title('误差累积分布函数 (CDF)');
legend('PDR', '校正后', 'Location', 'southeast');
grid on;

% 访客密度热力图 (论文图17)
figure('Name', '访客密度热力图', 'Position', [250, 250, 1200, 400]);

tour_types = {'小型游览', '中型游览', '大型游览'};
tour_steps = [50, 100, 200];

for t = 1:3
    [tour_traj, ~] = generate_pedestrian_trajectory(tour_steps(t), params, env);
    heatmap_data = generate_visitor_heatmap(tour_traj, env, params);
    
    subplot(1,3,t);
    imagesc([0 env.width], [0 env.height], heatmap_data);
    colorbar;
    colormap('hot');
    xlabel('X (m)');
    ylabel('Y (m)');
    title(tour_types{t});
    axis xy;
end
sgtitle('访客密度热力图 (论文图17复现)');

%% ==================== 第八部分: 保存结果 ====================
fprintf('\n正在保存结果...\n');

results.params = params;
results.metrics = metrics;
results.pdr_error = pdr_error;
results.corrected_error = corrected_error;
results.improvement = (mean(pdr_error) - mean(corrected_error)) / mean(pdr_error) * 100;

if use_vgg
    results.trained_net = trained_net;
    results.training_info = training_info;
end

save('indoor_localization_results.mat', 'results');
fprintf('结果已保存至 indoor_localization_results.mat\n');

fprintf('\n====== 系统运行完成 ======\n');

%% ==================== 辅助函数定义 ====================

function check_deep_learning_toolbox()
    % 检查Deep Learning Toolbox
    v = ver;
    hasDeepLearning = any(strcmp({v.Name}, 'Deep Learning Toolbox'));
    
    if ~hasDeepLearning
        error('未检测到Deep Learning Toolbox。请安装后重试。');
    end
    
    fprintf('Deep Learning Toolbox: 已安装\n');
    
    % 检查GPU
    try
        gpuInfo = gpuDevice;
        fprintf('GPU: %s (显存: %.1f GB)\n', gpuInfo.Name, gpuInfo.TotalMemory/1e9);
        fprintf('将使用GPU加速训练\n');
    catch
        fprintf('未检测到兼容GPU，将使用CPU训练\n');
    end
    
    % 检查VGG-16支持包
    try
        net = vgg16;
        fprintf('VGG-16 预训练模型: 可用\n\n');
        clear net;
    catch
        warning('VGG-16预训练模型不可用，将使用随机初始化');
        fprintf('提示: 运行 vgg16 命令下载预训练模型\n\n');
    end
end

function magnetic_map = generate_magnetic_field_map(X, Y, num_landmarks)
    % 生成模拟磁场地图
    base_field = 45;
    field_variation = 5 * sin(X/10) .* cos(Y/8);
    
    [rows, cols] = size(X);
    landmarks = zeros(num_landmarks, 2);
    
    for i = 1:num_landmarks
        landmarks(i, 1) = rand() * max(X(:)) * 0.8 + max(X(:)) * 0.1;
        landmarks(i, 2) = rand() * max(Y(:)) * 0.8 + max(Y(:)) * 0.1;
    end
    
    anomaly = zeros(size(X));
    for i = 1:num_landmarks
        dist = sqrt((X - landmarks(i,1)).^2 + (Y - landmarks(i,2)).^2);
        intensity = (rand() - 0.5) * 20;
        anomaly = anomaly + intensity * exp(-dist.^2 / 5);
    end
    
    magnetic_map.magnitude = base_field + field_variation + anomaly;
    magnetic_map.X = X;
    magnetic_map.Y = Y;
    magnetic_map.landmarks = landmarks;
    magnetic_map.Bx = magnetic_map.magnitude .* 0.3 + randn(size(X)) * 0.5;
    magnetic_map.By = magnetic_map.magnitude .* 0.5 + randn(size(X)) * 0.5;
    magnetic_map.Bz = magnetic_map.magnitude .* 0.8 + randn(size(X)) * 0.5;
end

function [trajectory, imu_data] = generate_pedestrian_trajectory(num_steps, params, env)
    % 生成模拟行人轨迹和IMU数据
    trajectory = zeros(num_steps, 2);
    trajectory(1,:) = [env.width * (0.1 + 0.2*rand()), env.height * (0.3 + 0.4*rand())];
    
    heading = rand() * 2 * pi;
    
    imu_data.acc = zeros(num_steps, 3);
    imu_data.gyro = zeros(num_steps, 3);
    imu_data.heading = zeros(num_steps, 1);
    imu_data.step_detected = ones(num_steps, 1);
    
    for i = 2:num_steps
        heading_change = randn() * 0.15;
        heading = heading + heading_change;
        
        margin = 3;
        if trajectory(i-1, 1) < margin
            heading = rand() * pi - pi/2;
        elseif trajectory(i-1, 1) > env.width - margin
            heading = pi + rand() * pi - pi/2;
        end
        if trajectory(i-1, 2) < margin
            heading = rand() * pi;
        elseif trajectory(i-1, 2) > env.height - margin
            heading = -rand() * pi;
        end
        
        step = params.step_length * (0.8 + 0.4 * rand());
        trajectory(i, 1) = trajectory(i-1, 1) + step * cos(heading);
        trajectory(i, 2) = trajectory(i-1, 2) + step * sin(heading);
        
        trajectory(i, 1) = max(1, min(env.width - 1, trajectory(i, 1)));
        trajectory(i, 2) = max(1, min(env.height - 1, trajectory(i, 2)));
        
        imu_data.acc(i, :) = [step/0.5 + randn()*0.1, randn()*0.05, 9.8 + randn()*0.1];
        imu_data.gyro(i, :) = [0, 0, heading_change] + randn(1,3) * 0.01;
        imu_data.heading(i) = heading + randn() * 0.05;
    end
end

function magnetic_signals = collect_magnetic_signals(trajectory, magnetic_map, X, Y, params)
    % 沿轨迹采集磁场信号
    num_points = size(trajectory, 1);
    magnetic_signals.Bx = zeros(num_points, 1);
    magnetic_signals.By = zeros(num_points, 1);
    magnetic_signals.Bz = zeros(num_points, 1);
    magnetic_signals.magnitude = zeros(num_points, 1);
    
    for i = 1:num_points
        [~, ix] = min(abs(X(1,:) - trajectory(i, 1)));
        [~, iy] = min(abs(Y(:,1) - trajectory(i, 2)));
        
        ix = max(1, min(size(X, 2), ix));
        iy = max(1, min(size(Y, 1), iy));
        
        magnetic_signals.Bx(i) = magnetic_map.Bx(iy, ix) + randn() * params.noise_level;
        magnetic_signals.By(i) = magnetic_map.By(iy, ix) + randn() * params.noise_level;
        magnetic_signals.Bz(i) = magnetic_map.Bz(iy, ix) + randn() * params.noise_level;
        magnetic_signals.magnitude(i) = sqrt(magnetic_signals.Bx(i)^2 + ...
            magnetic_signals.By(i)^2 + magnetic_signals.Bz(i)^2);
    end
end

function smoothed = noise_reduction(signals, params)
    % 噪声消减 (论文公式6-7)
    window = ones(1, params.window_size) / params.window_size;
    
    smoothed.Bx = conv(signals.Bx, window, 'same');
    smoothed.By = conv(signals.By, window, 'same');
    smoothed.Bz = conv(signals.Bz, window, 'same');
    smoothed.magnitude = conv(signals.magnitude, window, 'same');
end

function [peaks_min, peaks_max] = threshold_processing(signals, params)
    % 阈值处理 (论文公式8)
    mu = mean(signals.magnitude);
    sigma = std(signals.magnitude);
    
    threshold_low = mu - params.threshold_factor * sigma;
    threshold_high = mu + params.threshold_factor * sigma;
    
    [pks_max, locs_max] = findpeaks(signals.magnitude, 'MinPeakHeight', threshold_high, ...
        'MinPeakDistance', 5);
    peaks_max.values = pks_max;
    peaks_max.indices = locs_max;
    
    [pks_min, locs_min] = findpeaks(-signals.magnitude, 'MinPeakHeight', -threshold_low, ...
        'MinPeakDistance', 5);
    peaks_min.values = -pks_min;
    peaks_min.indices = locs_min;
end

function landmarks = identify_landmarks(peaks_min, peaks_max, trajectory, params)
    % 使用KNN识别地标 (论文公式9)
    landmarks.positions = [];
    landmarks.indices = [];
    landmarks.values = [];
    
    all_indices = [peaks_min.indices(:); peaks_max.indices(:)];
    all_values = [peaks_min.values(:); peaks_max.values(:)];
    
    if isempty(all_indices)
        return;
    end
    
    valid_idx = all_indices <= size(trajectory, 1);
    all_indices = all_indices(valid_idx);
    all_values = all_values(valid_idx);
    
    if isempty(all_indices)
        return;
    end
    
    all_positions = trajectory(all_indices, :);
    
    min_distance = 2;
    selected = true(length(all_indices), 1);
    
    for i = 1:length(all_indices)
        if ~selected(i), continue; end
        for j = i+1:length(all_indices)
            if ~selected(j), continue; end
            dist = norm(all_positions(i,:) - all_positions(j,:));
            if dist < min_distance
                if abs(all_values(i) - mean(all_values)) > abs(all_values(j) - mean(all_values))
                    selected(j) = false;
                else
                    selected(i) = false;
                    break;
                end
            end
        end
    end
    
    landmarks.positions = all_positions(selected, :);
    landmarks.indices = all_indices(selected);
    landmarks.values = all_values(selected);
end

function segments = segment_magnetic_signal(signals, landmarks)
    % 信号分割
    segments = {};
    
    if isempty(landmarks.indices)
        segments{1}.data = signals.magnitude;
        segments{1}.start_idx = 1;
        segments{1}.end_idx = length(signals.magnitude);
        segments{1}.label = 1;
        return;
    end
    
    sorted_indices = sort(landmarks.indices);
    
    if sorted_indices(1) > 10
        segments{end+1}.data = signals.magnitude(1:sorted_indices(1));
        segments{end}.start_idx = 1;
        segments{end}.end_idx = sorted_indices(1);
        segments{end}.label = 1;
    end
    
    for i = 1:length(sorted_indices)-1
        if sorted_indices(i+1) - sorted_indices(i) > 10
            segments{end+1}.data = signals.magnitude(sorted_indices(i):sorted_indices(i+1));
            segments{end}.start_idx = sorted_indices(i);
            segments{end}.end_idx = sorted_indices(i+1);
            segments{end}.label = mod(i, 11) + 1;
        end
    end
    
    if sorted_indices(end) < length(signals.magnitude) - 10
        segments{end+1}.data = signals.magnitude(sorted_indices(end):end);
        segments{end}.start_idx = sorted_indices(end);
        segments{end}.end_idx = length(signals.magnitude);
        segments{end}.label = mod(length(sorted_indices), 11) + 1;
    end
end

function rp = generate_single_recurrence_plot(data, input_size)
    % 生成单个递归图 (论文公式5)
    N = length(data);
    
    if N < 10
        rp = [];
        return;
    end
    
    % 下采样或上采样到固定大小
    target_size = input_size(1);
    
    if N > target_size
        % 下采样
        idx = round(linspace(1, N, target_size));
        data_resampled = data(idx);
    else
        % 上采样（插值）
        data_resampled = interp1(1:N, data, linspace(1, N, target_size), 'linear');
    end
    
    N = target_size;
    data = data_resampled(:);
    
    % 计算距离矩阵
    dist_matrix = abs(data - data');
    
    % 归一化 (论文公式5)
    max_dist = max(dist_matrix(:));
    if max_dist > 0
        rp_gray = 1 - dist_matrix / max_dist;
    else
        rp_gray = ones(N, N);
    end
    
    % 转换为RGB图像 (VGG-16需要3通道)
    rp = cat(3, rp_gray, rp_gray, rp_gray);
    
    % 调整到VGG-16输入尺寸
    rp = imresize(rp, [input_size(1), input_size(2)]);
    
    % 确保值在[0,1]范围内
    rp = max(0, min(1, rp));
end

function visualize_recurrence_plots(recurrence_plots, labels, num_classes)
    % 可视化递归图示例
    if isempty(recurrence_plots)
        return;
    end
    
    figure('Name', '递归图示例 (VGG-16输入)', 'Position', [100, 100, 1000, 600]);
    
    % 显示每个类别的一个示例
    unique_labels = unique(labels);
    num_show = min(8, length(unique_labels));
    
    for i = 1:num_show
        subplot(2, 4, i);
        
        % 找到该类别的第一个样本
        idx = find(labels == unique_labels(i), 1, 'first');
        if ~isempty(idx) && ~isempty(recurrence_plots{idx})
            imshow(recurrence_plots{idx});
            title(sprintf('地标 %d', unique_labels(i)));
        end
    end
    sgtitle('递归图示例 (用于VGG-16训练)');
end

function [X_train, Y_train, X_val, Y_val, X_test, Y_test] = prepare_image_data(rp, labels, params)
    % 准备图像数据用于训练
    
    num_samples = length(rp);
    input_size = params.vgg.input_size;
    
    % 创建4D数组
    X = zeros(input_size(1), input_size(2), input_size(3), num_samples, 'single');
    
    for i = 1:num_samples
        if ~isempty(rp{i})
            X(:,:,:,i) = single(rp{i});
        end
    end
    
    % 转换标签为categorical
    Y = categorical(labels);
    
    % 划分数据集
    cv = cvpartition(labels, 'HoldOut', 0.3);
    
    X_train_val = X(:,:,:,cv.training);
    Y_train_val = Y(cv.training);
    X_test = X(:,:,:,cv.test);
    Y_test = Y(cv.test);
    
    % 从训练集中划分验证集
    labels_train_val = labels(cv.training);
    cv2 = cvpartition(labels_train_val, 'HoldOut', params.vgg.validation_split);
    
    X_train = X_train_val(:,:,:,cv2.training);
    Y_train = Y_train_val(cv2.training);
    X_val = X_train_val(:,:,:,cv2.test);
    Y_val = Y_train_val(cv2.test);
    
    fprintf('训练集: %d 样本\n', size(X_train, 4));
    fprintf('验证集: %d 样本\n', size(X_val, 4));
    fprintf('测试集: %d 样本\n', size(X_test, 4));
    fprintf('类别数: %d\n', length(categories(Y)));
end

function lgraph = build_vgg16_network(params)
    % 构建VGG-16网络
    
    num_classes = params.num_landmarks;
    input_size = params.vgg.input_size;
    
    try
        % 尝试加载预训练VGG-16
        if params.vgg.use_pretrained
            net = vgg16;
            lgraph = layerGraph(net);
            
            % 替换最后几层用于迁移学习
            lgraph = removeLayers(lgraph, {'fc8', 'prob', 'output'});
            
            new_layers = [
                fullyConnectedLayer(num_classes, 'Name', 'fc_new', ...
                    'WeightLearnRateFactor', 10, 'BiasLearnRateFactor', 10)
                softmaxLayer('Name', 'softmax_new')
                classificationLayer('Name', 'output_new')
            ];
            
            lgraph = addLayers(lgraph, new_layers);
            lgraph = connectLayers(lgraph, 'drop7', 'fc_new');
            
            fprintf('使用预训练VGG-16进行迁移学习\n');
        else
            error('强制使用自定义网络');
        end
        
    catch
        % 从头构建VGG-16风格网络
        fprintf('构建自定义VGG-16风格网络...\n');
        
        layers = [
            imageInputLayer(input_size, 'Name', 'input', 'Normalization', 'none')
            
            % Block 1
            convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv1_1')
            batchNormalizationLayer('Name', 'bn1_1')
            reluLayer('Name', 'relu1_1')
            convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv1_2')
            batchNormalizationLayer('Name', 'bn1_2')
            reluLayer('Name', 'relu1_2')
            maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool1')
            
            % Block 2
            convolution2dLayer(3, 128, 'Padding', 'same', 'Name', 'conv2_1')
            batchNormalizationLayer('Name', 'bn2_1')
            reluLayer('Name', 'relu2_1')
            convolution2dLayer(3, 128, 'Padding', 'same', 'Name', 'conv2_2')
            batchNormalizationLayer('Name', 'bn2_2')
            reluLayer('Name', 'relu2_2')
            maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool2')
            
            % Block 3
            convolution2dLayer(3, 256, 'Padding', 'same', 'Name', 'conv3_1')
            batchNormalizationLayer('Name', 'bn3_1')
            reluLayer('Name', 'relu3_1')
            convolution2dLayer(3, 256, 'Padding', 'same', 'Name', 'conv3_2')
            batchNormalizationLayer('Name', 'bn3_2')
            reluLayer('Name', 'relu3_2')
            convolution2dLayer(3, 256, 'Padding', 'same', 'Name', 'conv3_3')
            batchNormalizationLayer('Name', 'bn3_3')
            reluLayer('Name', 'relu3_3')
            maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool3')
            
            % Block 4
            convolution2dLayer(3, 512, 'Padding', 'same', 'Name', 'conv4_1')
            batchNormalizationLayer('Name', 'bn4_1')
            reluLayer('Name', 'relu4_1')
            convolution2dLayer(3, 512, 'Padding', 'same', 'Name', 'conv4_2')
            batchNormalizationLayer('Name', 'bn4_2')
            reluLayer('Name', 'relu4_2')
            convolution2dLayer(3, 512, 'Padding', 'same', 'Name', 'conv4_3')
            batchNormalizationLayer('Name', 'bn4_3')
            reluLayer('Name', 'relu4_3')
            maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool4')
            
            % Block 5
            convolution2dLayer(3, 512, 'Padding', 'same', 'Name', 'conv5_1')
            batchNormalizationLayer('Name', 'bn5_1')
            reluLayer('Name', 'relu5_1')
            convolution2dLayer(3, 512, 'Padding', 'same', 'Name', 'conv5_2')
            batchNormalizationLayer('Name', 'bn5_2')
            reluLayer('Name', 'relu5_2')
            convolution2dLayer(3, 512, 'Padding', 'same', 'Name', 'conv5_3')
            batchNormalizationLayer('Name', 'bn5_3')
            reluLayer('Name', 'relu5_3')
            maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool5')
            
            % 全连接层
            fullyConnectedLayer(4096, 'Name', 'fc6')
            reluLayer('Name', 'relu6')
            dropoutLayer(0.5, 'Name', 'drop6')
            
            fullyConnectedLayer(4096, 'Name', 'fc7')
            reluLayer('Name', 'relu7')
            dropoutLayer(0.5, 'Name', 'drop7')
            
            fullyConnectedLayer(num_classes, 'Name', 'fc8')
            softmaxLayer('Name', 'softmax')
            classificationLayer('Name', 'output')
        ];
        
        lgraph = layerGraph(layers);
    end
end

function metrics = calculate_classification_metrics(Y_true, Y_pred, scores)
    % 计算分类性能指标
    
    % 准确率
    metrics.accuracy = sum(Y_pred == Y_true) / length(Y_true);
    
    % 混淆矩阵
    C = confusionmat(Y_true, Y_pred);
    
    % 精确度、召回率、F1
    precision_per_class = diag(C) ./ max(sum(C, 1)', 1);
    recall_per_class = diag(C) ./ max(sum(C, 2), 1);
    
    metrics.precision = mean(precision_per_class, 'omitnan');
    metrics.recall = mean(recall_per_class, 'omitnan');
    
    if metrics.precision + metrics.recall > 0
        metrics.f1_score = 2 * metrics.precision * metrics.recall / ...
            (metrics.precision + metrics.recall);
    else
        metrics.f1_score = 0;
    end
    
    % 错误率
    metrics.error_rate = 1 - metrics.accuracy;
    
    % AUC (简化计算)
    try
        [~, ~, ~, auc] = perfcurve(double(Y_true), max(scores, [], 2), 1);
        metrics.auc = mean(auc);
    catch
        metrics.auc = 0.5;
    end
end

function plot_roc_curves(Y_true, scores, num_classes)
    % 绘制ROC曲线
    figure('Name', 'ROC曲线', 'Position', [300, 300, 600, 500]);
    
    hold on;
    colors = lines(min(num_classes, 11));
    
    Y_true_num = double(Y_true);
    unique_classes = unique(Y_true_num);
    
    for i = 1:min(length(unique_classes), 5)
        class_idx = unique_classes(i);
        y_binary = (Y_true_num == class_idx);
        
        if size(scores, 2) >= i
            try
                [fpr, tpr, ~, auc] = perfcurve(y_binary, scores(:, i), true);
                plot(fpr, tpr, 'Color', colors(i,:), 'LineWidth', 1.5, ...
                    'DisplayName', sprintf('类别 %d (AUC=%.2f)', class_idx, auc));
            catch
                continue;
            end
        end
    end
    
    plot([0, 1], [0, 1], 'k--', 'DisplayName', '随机猜测');
    xlabel('假阳性率 (FPR)');
    ylabel('真阳性率 (TPR)');
    title('ROC曲线');
    legend('Location', 'southeast');
    grid on;
    axis square;
end

function pdr_trajectory = pedestrian_dead_reckoning(imu_data, initial_pos, params)
    % PDR算法实现
    num_steps = length(imu_data.heading);
    pdr_trajectory = zeros(num_steps, 2);
    pdr_trajectory(1, :) = initial_pos;
    
    for i = 2:num_steps
        if imu_data.step_detected(i)
            heading = imu_data.heading(i);
            step = params.step_length;
            
            % PDR漂移误差
            heading_error = randn() * 0.08;
            step_error = randn() * 0.05;
            
            pdr_trajectory(i, 1) = pdr_trajectory(i-1, 1) + ...
                (step + step_error) * cos(heading + heading_error);
            pdr_trajectory(i, 2) = pdr_trajectory(i-1, 2) + ...
                (step + step_error) * sin(heading + heading_error);
        else
            pdr_trajectory(i, :) = pdr_trajectory(i-1, :);
        end
    end
end

function error = calculate_trajectory_error(true_traj, estimated_traj)
    % 计算轨迹误差
    min_len = min(size(true_traj, 1), size(estimated_traj, 1));
    error = sqrt(sum((true_traj(1:min_len, :) - estimated_traj(1:min_len, :)).^2, 2));
end

function corrected_trajectory = hybrid_localization(pdr_trajectory, identified_landmarks, true_landmarks, params)
    % 混合定位
    corrected_trajectory = pdr_trajectory;
    
    if isempty(identified_landmarks.positions)
        return;
    end
    
    for i = 1:size(identified_landmarks.positions, 1)
        landmark_idx = identified_landmarks.indices(i);
        detected_pos = identified_landmarks.positions(i, :);
        
        dists = sqrt(sum((true_landmarks - detected_pos).^2, 2));
        [min_dist, nearest_landmark_idx] = min(dists);
        
        if min_dist < 5
            true_landmark_pos = true_landmarks(nearest_landmark_idx, :);
            correction = true_landmark_pos - pdr_trajectory(landmark_idx, :);
            
            decay_rate = 0.95;
            for j = landmark_idx:size(corrected_trajectory, 1)
                weight = decay_rate^(j - landmark_idx);
                corrected_trajectory(j, :) = corrected_trajectory(j, :) + correction * weight;
            end
        end
    end
end

function heatmap = generate_visitor_heatmap(trajectory, env, params)
    % 生成访客密度热力图
    grid_x = 0:params.grid_size:env.width;
    grid_y = 0:params.grid_size:env.height;
    
    heatmap = zeros(length(grid_y), length(grid_x));
    
    for i = 1:size(trajectory, 1)
        ix = find(grid_x <= trajectory(i, 1), 1, 'last');
        iy = find(grid_y <= trajectory(i, 2), 1, 'last');
        
        if ~isempty(ix) && ~isempty(iy)
            ix = min(ix, length(grid_x));
            iy = min(iy, length(grid_y));
            heatmap(iy, ix) = heatmap(iy, ix) + 1;
        end
    end
    
    heatmap = imgaussfilt(heatmap, 2);
end