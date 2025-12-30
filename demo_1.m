%% 基于磁场的室内行人定位系统 - 论文复现
% 论文: Infrastructure-Free Indoor Localization for Cultural Heritage Sites
% IEEE THMS, 2025
% 
% 作者复现: MATLAB实现版本
% 日期: 2025年12月

clear; clc; close all;

%% ==================== 第一部分: 参数设置 ====================
fprintf('====== 基于磁场的室内定位系统 ======\n\n');

% 系统参数
params.sampling_freq = 20;          % 磁场采样频率 (Hz)
params.step_length = 0.65;          % 平均步长 (m)
params.grid_size = 0.5;             % 网格大小 (m)
params.num_landmarks = 11;          % 地标数量
params.noise_level = 1.4;           % 磁力计噪声水平 (μT)
params.threshold_factor = 0.5;      % 阈值因子 (用于峰值检测)
params.k_neighbors = 5;             % KNN中的K值
params.window_size = 5;             % 平滑窗口大小

%% ==================== 第二部分: 模拟数据生成 ====================
fprintf('正在生成模拟磁场数据...\n');

% 定义室内环境尺寸 (模拟Exeter大教堂)
env.width = 50;   % 宽度 (m)
env.height = 30;  % 高度 (m)

% 生成磁场地图 (模拟真实环境中的磁场分布)
[X, Y] = meshgrid(0:params.grid_size:env.width, 0:params.grid_size:env.height);
magnetic_map = generate_magnetic_field_map(X, Y, params.num_landmarks);

% 可视化磁场地图
figure('Name', '磁场分布图', 'Position', [100, 100, 800, 600]);
imagesc([0 env.width], [0 env.height], magnetic_map.magnitude);
colorbar;
xlabel('X (m)');
ylabel('Y (m)');
title('室内磁场强度分布图 (μT)');
axis xy;
hold on;

% 标记地标位置
scatter(magnetic_map.landmarks(:,1), magnetic_map.landmarks(:,2), ...
    100, 'r', 'filled', 'MarkerEdgeColor', 'k');
for i = 1:size(magnetic_map.landmarks, 1)
    text(magnetic_map.landmarks(i,1)+0.5, magnetic_map.landmarks(i,2), ...
        sprintf('L%d', i), 'FontSize', 10, 'FontWeight', 'bold');
end
legend('地标位置');

%% ==================== 第三部分: 模拟行人轨迹 ====================
fprintf('正在生成模拟行人轨迹...\n');

% 生成真实轨迹
num_steps = 200;
[true_trajectory, imu_data] = generate_pedestrian_trajectory(num_steps, params, env);

% 可视化真实轨迹
figure('Name', '行人轨迹', 'Position', [150, 150, 800, 600]);
plot(true_trajectory(:,1), true_trajectory(:,2), 'b-', 'LineWidth', 2);
hold on;
scatter(true_trajectory(1,1), true_trajectory(1,2), 100, 'g', 'filled');
scatter(true_trajectory(end,1), true_trajectory(end,2), 100, 'r', 'filled');
xlabel('X (m)');
ylabel('Y (m)');
title('模拟行人轨迹');
legend('轨迹', '起点', '终点');
grid on;
axis equal;
xlim([0, env.width]);
ylim([0, env.height]);

%% ==================== 第四部分: 磁场信号采集与处理 ====================
fprintf('正在处理磁场信号...\n');

% 沿轨迹采集磁场信号
magnetic_signals = collect_magnetic_signals(true_trajectory, magnetic_map, X, Y, params);

% 4.1 噪声消减 (公式6-7)
smoothed_signals = noise_reduction(magnetic_signals, params);

% 4.2 阈值处理 (公式8)
[peaks_min, peaks_max] = threshold_processing(smoothed_signals, params);

% 4.3 地标识别 (使用KNN, 公式9)
identified_landmarks = identify_landmarks(peaks_min, peaks_max, true_trajectory, params);

% 可视化磁场信号处理结果
figure('Name', '磁场信号处理', 'Position', [200, 200, 1000, 400]);

subplot(2,1,1);
plot(magnetic_signals.magnitude, 'b-', 'LineWidth', 1);
hold on;
plot(smoothed_signals.magnitude, 'r-', 'LineWidth', 1.5);
xlabel('采样点');
ylabel('磁场强度 (μT)');
title('原始信号 vs 平滑后信号');
legend('原始信号', '平滑后信号');
grid on;

subplot(2,1,2);
plot(smoothed_signals.magnitude, 'b-', 'LineWidth', 1);
hold on;
if ~isempty(peaks_max.indices)
    scatter(peaks_max.indices, peaks_max.values, 50, 'r', 'filled');
end
if ~isempty(peaks_min.indices)
    scatter(peaks_min.indices, peaks_min.values, 50, 'g', 'filled');
end
xlabel('采样点');
ylabel('磁场强度 (μT)');
title('检测到的峰值 (地标候选)');
legend('磁场信号', '局部最大值', '局部最小值');
grid on;

%% ==================== 第五部分: PDR算法实现 ====================
fprintf('正在运行PDR算法...\n');

% 使用IMU数据进行PDR定位
pdr_trajectory = pedestrian_dead_reckoning(imu_data, true_trajectory(1,:), params);

% 计算PDR误差
pdr_error = calculate_trajectory_error(true_trajectory, pdr_trajectory);
fprintf('PDR平均定位误差: %.2f m\n', mean(pdr_error));

%% ==================== 第六部分: 特征工程与分类 ====================
fprintf('正在进行特征提取...\n');

% 6.1 信号分割
segments = segment_magnetic_signal(smoothed_signals, identified_landmarks);

% 6.2 特征提取 (时域、频域、统计特征)
features = extract_features(segments);

% 6.3 生成递归图 (Recurrence Plot, 公式5)
recurrence_plots = generate_recurrence_plots(segments);

% 可视化递归图示例
if ~isempty(recurrence_plots)
    figure('Name', '递归图示例', 'Position', [250, 250, 800, 300]);
    num_plots = min(4, length(recurrence_plots));
    for i = 1:num_plots
        subplot(1, num_plots, i);
        imagesc(recurrence_plots{i});
        colormap(gray);
        title(sprintf('段 %d', i));
        axis square;
    end
    sgtitle('磁场信号递归图');
end

%% ==================== 第七部分: 简化的深度学习分类器 ====================
fprintf('正在训练分类器...\n');

% 注意: 完整的VGG-16需要Deep Learning Toolbox
% 这里使用简化的神经网络或SVM进行演示

if ~isempty(features) && size(features, 1) > 5
    % 准备训练数据
    [train_data, train_labels, test_data, test_labels] = prepare_training_data(features, segments);
    
    % 训练分类器 (使用简化方法)
    classifier = train_landmark_classifier(train_data, train_labels);
    
    % 测试分类器
    if ~isempty(test_data)
        predictions = predict_landmarks(classifier, test_data);
        accuracy = sum(predictions == test_labels) / length(test_labels) * 100;
        fprintf('分类器准确率: %.2f%%\n', accuracy);
    end
else
    fprintf('特征数据不足,跳过分类器训练\n');
    classifier = [];
end

%% ==================== 第八部分: 混合定位 (PDR + 磁场校正) ====================
fprintf('正在运行混合定位算法...\n');

% 使用磁场地标校正PDR误差
corrected_trajectory = hybrid_localization(pdr_trajectory, identified_landmarks, ...
    magnetic_map.landmarks, params);

% 计算校正后误差
corrected_error = calculate_trajectory_error(true_trajectory, corrected_trajectory);
fprintf('校正后平均定位误差: %.2f m\n', mean(corrected_error));

% 误差改善百分比
improvement = (mean(pdr_error) - mean(corrected_error)) / mean(pdr_error) * 100;
fprintf('误差改善: %.1f%%\n', improvement);

%% ==================== 第九部分: 结果可视化 ====================
fprintf('正在生成结果可视化...\n');

% 轨迹对比图
figure('Name', '定位结果对比', 'Position', [300, 300, 1000, 500]);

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
title('定位误差对比');
legend(sprintf('PDR误差 (平均: %.2fm)', mean(pdr_error)), ...
       sprintf('校正后误差 (平均: %.2fm)', mean(corrected_error)));
grid on;

% 误差分布直方图
figure('Name', '误差分布', 'Position', [350, 350, 800, 400]);

subplot(1,2,1);
histogram(pdr_error, 20, 'FaceColor', 'r', 'FaceAlpha', 0.7);
hold on;
histogram(corrected_error, 20, 'FaceColor', 'g', 'FaceAlpha', 0.7);
xlabel('定位误差 (m)');
ylabel('频次');
title('误差分布直方图');
legend('PDR', '校正后');
grid on;

subplot(1,2,2);
boxplot([pdr_error(:), corrected_error(:)], {'PDR', '磁场校正'});
ylabel('定位误差 (m)');
title('误差箱线图');
grid on;

%% ==================== 第十部分: 热力图生成 (访客密度) ====================
fprintf('正在生成访客密度热力图...\n');

% 模拟不同规模的游览路径
figure('Name', '访客密度热力图', 'Position', [400, 400, 1200, 400]);

tour_types = {'小型游览', '中型游览', '大型游览'};
tour_steps = [50, 100, 200];

for t = 1:3
    [tour_traj, ~] = generate_pedestrian_trajectory(tour_steps(t), params, env);
    heatmap_data = generate_visitor_heatmap(tour_traj, env, params);
    
    subplot(1,3,t);
    imagesc([0 env.width], [0 env.height], heatmap_data);
    colorbar;
    xlabel('X (m)');
    ylabel('Y (m)');
    title(tour_types{t});
    axis xy;
end
sgtitle('访客密度热力图 (图17复现)');

%% ==================== 第十一部分: 性能评估 ====================
fprintf('\n====== 性能评估总结 ======\n');

% 计算各项性能指标
metrics = evaluate_performance(true_trajectory, corrected_trajectory, ...
    identified_landmarks, magnetic_map.landmarks);

fprintf('精确度 (Precision): %.2f\n', metrics.precision);
fprintf('召回率 (Recall): %.2f\n', metrics.recall);
fprintf('F1分数: %.2f\n', metrics.f1_score);
fprintf('平均定位误差: %.2f m\n', metrics.mean_error);
fprintf('误差标准差: %.2f m\n', metrics.std_error);
fprintf('90%%置信区间误差: %.2f m\n', metrics.error_90);

fprintf('\n====== 复现完成 ======\n');

%% ==================== 辅助函数定义 ====================

function magnetic_map = generate_magnetic_field_map(X, Y, num_landmarks)
    % 生成模拟磁场地图
    % 基础磁场强度 (地磁场约40-60 μT)
    base_field = 45;
    
    % 添加空间变化
    field_variation = 5 * sin(X/10) .* cos(Y/8);
    
    % 随机放置地标 (磁场异常点)
    [rows, cols] = size(X);
    landmarks = zeros(num_landmarks, 2);
    
    for i = 1:num_landmarks
        landmarks(i, 1) = rand() * max(X(:)) * 0.8 + max(X(:)) * 0.1;
        landmarks(i, 2) = rand() * max(Y(:)) * 0.8 + max(Y(:)) * 0.1;
    end
    
    % 在地标位置添加磁场异常
    anomaly = zeros(size(X));
    for i = 1:num_landmarks
        dist = sqrt((X - landmarks(i,1)).^2 + (Y - landmarks(i,2)).^2);
        intensity = (rand() - 0.5) * 20;  % 随机正负异常
        anomaly = anomaly + intensity * exp(-dist.^2 / 5);
    end
    
    % 组合磁场
    magnetic_map.magnitude = base_field + field_variation + anomaly;
    magnetic_map.X = X;
    magnetic_map.Y = Y;
    magnetic_map.landmarks = landmarks;
    
    % 生成三轴分量
    magnetic_map.Bx = magnetic_map.magnitude .* 0.3 + randn(size(X)) * 0.5;
    magnetic_map.By = magnetic_map.magnitude .* 0.5 + randn(size(X)) * 0.5;
    magnetic_map.Bz = magnetic_map.magnitude .* 0.8 + randn(size(X)) * 0.5;
end

function [trajectory, imu_data] = generate_pedestrian_trajectory(num_steps, params, env)
    % 生成模拟行人轨迹和IMU数据
    
    % 初始位置
    trajectory = zeros(num_steps, 2);
    trajectory(1,:) = [env.width * 0.1, env.height * 0.5];
    
    % 初始方向
    heading = 0;  % 弧度
    
    % IMU数据
    imu_data.acc = zeros(num_steps, 3);
    imu_data.gyro = zeros(num_steps, 3);
    imu_data.mag = zeros(num_steps, 3);
    imu_data.heading = zeros(num_steps, 1);
    imu_data.step_detected = zeros(num_steps, 1);
    
    for i = 2:num_steps
        % 随机改变方向 (模拟真实行走)
        heading_change = randn() * 0.1;
        heading = heading + heading_change;
        
        % 边界处理 - 如果接近边界，转向
        if trajectory(i-1, 1) < 2
            heading = 0;
        elseif trajectory(i-1, 1) > env.width - 2
            heading = pi;
        end
        if trajectory(i-1, 2) < 2
            heading = pi/2;
        elseif trajectory(i-1, 2) > env.height - 2
            heading = -pi/2;
        end
        
        % 计算新位置
        step = params.step_length * (0.9 + 0.2 * rand());
        trajectory(i, 1) = trajectory(i-1, 1) + step * cos(heading);
        trajectory(i, 2) = trajectory(i-1, 2) + step * sin(heading);
        
        % 确保在边界内
        trajectory(i, 1) = max(1, min(env.width - 1, trajectory(i, 1)));
        trajectory(i, 2) = max(1, min(env.height - 1, trajectory(i, 2)));
        
        % 模拟IMU数据
        imu_data.acc(i, :) = [step/0.5 + randn()*0.1, randn()*0.05, 9.8 + randn()*0.1];
        imu_data.gyro(i, :) = [0, 0, heading_change] + randn(1,3) * 0.01;
        imu_data.heading(i) = heading + randn() * 0.05;  % 添加噪声
        imu_data.step_detected(i) = 1;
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
        % 找到最近的网格点
        [~, ix] = min(abs(X(1,:) - trajectory(i, 1)));
        [~, iy] = min(abs(Y(:,1) - trajectory(i, 2)));
        
        % 确保索引有效
        ix = max(1, min(size(X, 2), ix));
        iy = max(1, min(size(Y, 1), iy));
        
        % 获取磁场值并添加噪声
        magnetic_signals.Bx(i) = magnetic_map.Bx(iy, ix) + randn() * params.noise_level;
        magnetic_signals.By(i) = magnetic_map.By(iy, ix) + randn() * params.noise_level;
        magnetic_signals.Bz(i) = magnetic_map.Bz(iy, ix) + randn() * params.noise_level;
        magnetic_signals.magnitude(i) = sqrt(magnetic_signals.Bx(i)^2 + ...
            magnetic_signals.By(i)^2 + magnetic_signals.Bz(i)^2);
    end
end

function smoothed = noise_reduction(signals, params)
    % 噪声消减 (公式6-7)
    % 使用加权平均滤波器
    
    a = 1;
    b = 2;
    kernel = [a a a; a b a; a a a] / (8*a + b);
    
    % 对于1D信号，使用移动平均
    window = ones(1, params.window_size) / params.window_size;
    
    smoothed.Bx = conv(signals.Bx, window, 'same');
    smoothed.By = conv(signals.By, window, 'same');
    smoothed.Bz = conv(signals.Bz, window, 'same');
    smoothed.magnitude = conv(signals.magnitude, window, 'same');
end

function [peaks_min, peaks_max] = threshold_processing(signals, params)
    % 阈值处理 (公式8)
    
    mu = mean(signals.magnitude);
    sigma = std(signals.magnitude);
    
    threshold_low = mu - params.threshold_factor * sigma;
    threshold_high = mu + params.threshold_factor * sigma;
    
    % 找局部最大值
    [pks_max, locs_max] = findpeaks(signals.magnitude, 'MinPeakHeight', threshold_high);
    peaks_max.values = pks_max;
    peaks_max.indices = locs_max;
    
    % 找局部最小值 (对负信号找最大值)
    [pks_min, locs_min] = findpeaks(-signals.magnitude, 'MinPeakHeight', -threshold_low);
    peaks_min.values = -pks_min;
    peaks_min.indices = locs_min;
end

function landmarks = identify_landmarks(peaks_min, peaks_max, trajectory, params)
    % 使用KNN识别地标 (公式9)
    
    landmarks.positions = [];
    landmarks.indices = [];
    landmarks.values = [];
    
    % 合并所有峰值
    all_indices = [peaks_min.indices(:); peaks_max.indices(:)];
    all_values = [peaks_min.values(:); peaks_max.values(:)];
    
    if isempty(all_indices)
        return;
    end
    
    % 获取对应位置
    all_positions = trajectory(all_indices, :);
    
    % 使用距离聚类去除冗余
    min_distance = 2;  % 最小地标间距
    
    selected = true(length(all_indices), 1);
    for i = 1:length(all_indices)
        if ~selected(i)
            continue;
        end
        for j = i+1:length(all_indices)
            if ~selected(j)
                continue;
            end
            dist = norm(all_positions(i,:) - all_positions(j,:));
            if dist < min_distance
                % 保留磁场值更极端的那个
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

function pdr_trajectory = pedestrian_dead_reckoning(imu_data, initial_pos, params)
    % PDR算法实现 (公式1-2)
    
    num_steps = length(imu_data.heading);
    pdr_trajectory = zeros(num_steps, 2);
    pdr_trajectory(1, :) = initial_pos;
    
    for i = 2:num_steps
        if imu_data.step_detected(i)
            % 使用航向和步长更新位置
            heading = imu_data.heading(i);
            step = params.step_length;
            
            % 添加PDR漂移误差
            heading_error = randn() * 0.08;  % 航向误差
            step_error = randn() * 0.05;     % 步长误差
            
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
    
    % 确保长度一致
    min_len = min(size(true_traj, 1), size(estimated_traj, 1));
    
    error = sqrt(sum((true_traj(1:min_len, :) - estimated_traj(1:min_len, :)).^2, 2));
end

function segments = segment_magnetic_signal(signals, landmarks)
    % 信号分割
    
    segments = {};
    
    if isempty(landmarks.indices)
        segments{1}.data = signals.magnitude;
        segments{1}.start_idx = 1;
        segments{1}.end_idx = length(signals.magnitude);
        segments{1}.label = 0;
        return;
    end
    
    sorted_indices = sort(landmarks.indices);
    
    % 第一段
    if sorted_indices(1) > 1
        segments{end+1}.data = signals.magnitude(1:sorted_indices(1));
        segments{end}.start_idx = 1;
        segments{end}.end_idx = sorted_indices(1);
        segments{end}.label = 1;
    end
    
    % 中间段
    for i = 1:length(sorted_indices)-1
        segments{end+1}.data = signals.magnitude(sorted_indices(i):sorted_indices(i+1));
        segments{end}.start_idx = sorted_indices(i);
        segments{end}.end_idx = sorted_indices(i+1);
        segments{end}.label = i + 1;
    end
    
    % 最后一段
    if sorted_indices(end) < length(signals.magnitude)
        segments{end+1}.data = signals.magnitude(sorted_indices(end):end);
        segments{end}.start_idx = sorted_indices(end);
        segments{end}.end_idx = length(signals.magnitude);
        segments{end}.label = length(sorted_indices) + 1;
    end
end

function features = extract_features(segments)
    % 特征提取 (时域、频域、统计特征)
    
    num_segments = length(segments);
    
    if num_segments == 0
        features = [];
        return;
    end
    
    % 每个段提取的特征数量
    num_features = 10;
    features = zeros(num_segments, num_features);
    
    for i = 1:num_segments
        data = segments{i}.data;
        
        if length(data) < 3
            continue;
        end
        
        % 统计特征
        features(i, 1) = mean(data);
        features(i, 2) = std(data);
        features(i, 3) = max(data);
        features(i, 4) = min(data);
        features(i, 5) = max(data) - min(data);  % 范围
        features(i, 6) = skewness(data);
        features(i, 7) = kurtosis(data);
        
        % 时域特征
        features(i, 8) = sum(abs(diff(data)));  % 总变化量
        features(i, 9) = rms(data);             % 均方根
        
        % 频域特征 (简化)
        if length(data) > 10
            fft_data = abs(fft(data));
            features(i, 10) = max(fft_data(2:floor(end/2)));
        end
    end
end

function rp = generate_recurrence_plots(segments)
    % 生成递归图 (公式5)
    
    rp = {};
    
    for i = 1:length(segments)
        data = segments{i}.data;
        N = length(data);
        
        if N < 5
            continue;
        end
        
        % 计算距离矩阵
        dist_matrix = zeros(N, N);
        for j = 1:N
            for k = 1:N
                dist_matrix(j, k) = abs(data(j) - data(k));
            end
        end
        
        % 归一化 (公式5)
        max_dist = max(dist_matrix(:));
        if max_dist > 0
            rp{end+1} = 1 - dist_matrix / max_dist;
        else
            rp{end+1} = ones(N, N);
        end
    end
end

function [train_data, train_labels, test_data, test_labels] = prepare_training_data(features, segments)
    % 准备训练数据
    
    num_samples = size(features, 1);
    
    if num_samples < 5
        train_data = features;
        train_labels = (1:num_samples)';
        test_data = [];
        test_labels = [];
        return;
    end
    
    % 80% 训练, 20% 测试
    train_ratio = 0.8;
    num_train = floor(num_samples * train_ratio);
    
    % 随机打乱
    idx = randperm(num_samples);
    
    train_data = features(idx(1:num_train), :);
    train_labels = zeros(num_train, 1);
    for i = 1:num_train
        train_labels(i) = segments{idx(i)}.label;
    end
    
    test_data = features(idx(num_train+1:end), :);
    test_labels = zeros(num_samples - num_train, 1);
    for i = 1:(num_samples - num_train)
        test_labels(i) = segments{idx(num_train + i)}.label;
    end
end

function classifier = train_landmark_classifier(train_data, train_labels)
    % 训练分类器 (简化版本，使用KNN代替VGG-16)
    
    % 处理NaN值
    train_data(isnan(train_data)) = 0;
    
    if length(unique(train_labels)) < 2
        classifier.type = 'dummy';
        classifier.default_label = train_labels(1);
        return;
    end
    
    try
        % 尝试使用fitcknn
        classifier.model = fitcknn(train_data, train_labels, 'NumNeighbors', 3);
        classifier.type = 'knn';
    catch
        % 如果没有Statistics Toolbox，使用简单方法
        classifier.type = 'simple';
        classifier.train_data = train_data;
        classifier.train_labels = train_labels;
    end
end

function predictions = predict_landmarks(classifier, test_data)
    % 使用分类器预测
    
    test_data(isnan(test_data)) = 0;
    
    if strcmp(classifier.type, 'dummy')
        predictions = ones(size(test_data, 1), 1) * classifier.default_label;
    elseif strcmp(classifier.type, 'knn')
        predictions = predict(classifier.model, test_data);
    else
        % 简单最近邻
        predictions = zeros(size(test_data, 1), 1);
        for i = 1:size(test_data, 1)
            dists = sum((classifier.train_data - test_data(i,:)).^2, 2);
            [~, idx] = min(dists);
            predictions(i) = classifier.train_labels(idx);
        end
    end
end

function corrected_trajectory = hybrid_localization(pdr_trajectory, identified_landmarks, true_landmarks, params)
    % 混合定位：使用磁场地标校正PDR
    
    corrected_trajectory = pdr_trajectory;
    
    if isempty(identified_landmarks.positions)
        return;
    end
    
    % 对于每个识别到的地标，进行位置校正
    for i = 1:size(identified_landmarks.positions, 1)
        landmark_idx = identified_landmarks.indices(i);
        detected_pos = identified_landmarks.positions(i, :);
        
        % 找到最近的真实地标
        dists = sqrt(sum((true_landmarks - detected_pos).^2, 2));
        [min_dist, nearest_landmark_idx] = min(dists);
        
        if min_dist < 5  % 如果距离在阈值内
            % 校正当前位置到地标位置
            true_landmark_pos = true_landmarks(nearest_landmark_idx, :);
            
            % 计算校正量
            correction = true_landmark_pos - pdr_trajectory(landmark_idx, :);
            
            % 应用渐进式校正到后续轨迹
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
    
    % 创建网格
    grid_x = 0:params.grid_size:env.width;
    grid_y = 0:params.grid_size:env.height;
    
    heatmap = zeros(length(grid_y), length(grid_x));
    
    % 统计每个网格中的轨迹点
    for i = 1:size(trajectory, 1)
        ix = find(grid_x <= trajectory(i, 1), 1, 'last');
        iy = find(grid_y <= trajectory(i, 2), 1, 'last');
        
        if ~isempty(ix) && ~isempty(iy)
            ix = min(ix, length(grid_x));
            iy = min(iy, length(grid_y));
            heatmap(iy, ix) = heatmap(iy, ix) + 1;
        end
    end
    
    % 高斯平滑
    heatmap = imgaussfilt(heatmap, 2);
end

function metrics = evaluate_performance(true_traj, estimated_traj, identified_landmarks, true_landmarks)
    % 评估性能指标
    
    % 定位误差
    min_len = min(size(true_traj, 1), size(estimated_traj, 1));
    errors = sqrt(sum((true_traj(1:min_len, :) - estimated_traj(1:min_len, :)).^2, 2));
    
    metrics.mean_error = mean(errors);
    metrics.std_error = std(errors);
    metrics.error_90 = prctile(errors, 90);
    
    % 地标识别精确度和召回率
    if isempty(identified_landmarks.positions)
        metrics.precision = 0;
        metrics.recall = 0;
        metrics.f1_score = 0;
        return;
    end
    
    true_positives = 0;
    distance_threshold = 3;  % 米
    
    for i = 1:size(identified_landmarks.positions, 1)
        dists = sqrt(sum((true_landmarks - identified_landmarks.positions(i, :)).^2, 2));
        if min(dists) < distance_threshold
            true_positives = true_positives + 1;
        end
    end
    
    metrics.precision = true_positives / size(identified_landmarks.positions, 1);
    metrics.recall = true_positives / size(true_landmarks, 1);
    
    if metrics.precision + metrics.recall > 0
        metrics.f1_score = 2 * metrics.precision * metrics.recall / (metrics.precision + metrics.recall);
    else
        metrics.f1_score = 0;
    end
end