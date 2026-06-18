clc; clear; close all;

%% Setting
tr = 2;

%% Data
n = 200;
x = (0:1/n:1)';

theta      = 0.379291149762689;
u_analytic = 2*log(cosh(theta)./cosh(theta*(1-2*x)));

max_iteration = 4000;

global MSE_hist time_hist
MSE_hist  = [];
time_hist = [];

%% NN
disp('=== NN Murni ===');

nn = [1 19 19 1];
sw = position_weights(nn);

w0 = readmatrix("w0_tr" + tr + "_nn.csv");
w0 = w0(:);

MSE_hist  = [];
time_hist = [];

problem_nn       = @(w) problem_bratu1(w, x, nn, sw);
outfun_nn_handle = @(w, optimValues, state) ...
    outfun_nn(w, optimValues, state, x, nn, sw);

options_nn = optimoptions('fminunc', ...
    'Algorithm',              'quasi-newton', ...
    'HessianApproximation',   'bfgs', ...
    'SpecifyObjectiveGradient', true, ...
    'Display',                'iter', ...
    'MaxIterations',          max_iteration, ...
    'MaxFunctionEvaluations', 1e10, ...
    'OutputFcn',              outfun_nn_handle);

tic;
[w_nn, ~, ~, out_nn] = fminunc(problem_nn, w0, options_nn);
t_nn = toc;

MSE_hist_nn  = MSE_hist;
time_hist_nn = time_hist;
u_nn         = NN(w_nn, x, nn, sw);
err_nn       = sqrt(sum((u_nn-u_analytic).^2)) / sqrt(sum(u_analytic.^2));
mse_nn = mean((u_nn - u_analytic).^2);

fprintf('NN selesai. Iter: %d | MSE: %.3e | L2: %.3e | Time: %.2fs\n', ...
        out_nn.iterations, mse_nn, err_nn, t_nn);
fprintf('NN selesai. Iter: %d | L2: %.3e | Time: %.2fs\n', ...
        out_nn.iterations, err_nn, t_nn);

%%  NN-ELM
disp('=== NN-ELM ===');

nn_elm    = [1 5 50 1];
sw_nn_elm = position_weights_nn_elm(nn_elm);

w0_elm = readmatrix("w0_tr" + tr + "_nn_elm.csv");
w0_elm = w0_elm(:);

MSE_hist  = [];  
time_hist = [];

%  Phase 1: Train semua bobot
disp('--- Phase 1: Train semua bobot ---');

max_iter = round(max_iteration / 2);

problem_p1       = @(w) problem_bratu2(w, x, nn_elm, sw_nn_elm);
outfun_p1_handle = @(w, optimValues, state) ...
    outfun_bratu(w, optimValues, state, x, nn_elm, sw_nn_elm);

options_p1 = optimoptions('fminunc', ...
    'Algorithm',              'quasi-newton', ...
    'HessianApproximation',   'bfgs', ...
    'SpecifyObjectiveGradient', true, ...
    'Display',                'iter', ...
    'MaxIterations',          max_iter, ...
    'MaxFunctionEvaluations', 1e10, ...
    'OutputFcn',              outfun_p1_handle);

tic;  
[w_stage1, ~, ~, out_p1] = fminunc(problem_p1, w0_elm, options_p1);
t_stage1 = toc;

idx_end_p1 = length(MSE_hist);
MSE_phase1 = MSE_hist(1:idx_end_p1);
time_p1    = time_hist(1:idx_end_p1);

fprintf('Phase 1 selesai. Iter: %d | Time: %.2fs\n', out_p1.iterations, t_stage1);

%  Phase 2: Freeze W1,B1 → Train W2,B2,W3,B3
disp('--- Phase 2: Freeze W1,B1 ---');

% Ekstrak dan freeze W1, B1
W1 = reshape(w_stage1(sw_nn_elm(1,1):sw_nn_elm(1,2)), nn_elm(1), nn_elm(2));
B1 = reshape(w_stage1(sw_nn_elm(2,1):sw_nn_elm(2,2)), 1,          nn_elm(2));

h1        = x * W1 + B1;
H1        = g(h1);
H1_aug    = [x, H1];

h1_x      = ones(size(x)) * W1;
H1_x      = dg(h1)  .* h1_x;
H1_xx     = d2g(h1) .* (h1_x.^2);
H1_x_aug  = [ones(size(x)),  H1_x];
H1_xx_aug = [zeros(size(x)), H1_xx];

w2_init  = w_stage1(sw_nn_elm(3,1):sw_nn_elm(6,2));
w2_init  = w2_init(:);
sw_p2    = sw_nn_elm(3:6, :) - (sw_nn_elm(3,1) - 1);

% problem_p2 = @(w) problem_bratu_phase2(w, x, nn_elm, sw_p2, ...
%                     H1_aug, H1_x_aug, H1_xx_aug);

problem_p2 = @(w) problem_bratu_phase2(w, x, nn_elm, sw_p2, ...
                    H1_aug, H1_x_aug, H1_xx_aug);

outfun_p2 = @(w, optimValues, state) outfun_bratu_phase2( ...
                    w, optimValues, state, x, nn_elm, sw_p2, ...
                    H1_aug, H1_x_aug, H1_xx_aug);

options_p2 = optimoptions('fminunc', ...
    'Algorithm',              'quasi-newton', ...
    'HessianApproximation',   'bfgs', ...
    'SpecifyObjectiveGradient', true, ...
    'Display',                'iter', ...
    'MaxIterations',          max_iter, ...
    'MaxFunctionEvaluations', 1e10, ...
    'OutputFcn',              outfun_p2);

% options_p2 = optimoptions('fsolve', ...
%     'Algorithm', 'levenberg-marquardt', ...
%     'Display', 'iter', ...
%     'FunctionTolerance', 1e-12, ...
%     'StepTolerance', 1e-12, ...
%     'MaxIterations', 10^2, ...
%     'MaxFunctionEvaluations', 10^(10), 'SpecifyObjectiveGradient', true)

tic;
[w_p2, ~, ~, out_p2] = fminunc(problem_p2, w2_init, options_p2);
% [w_p2, ~, ~, out_p2] = fsolve(problem_p2, w2_init, options_p2);
t_stage2 = toc;

MSE_phase2 = MSE_hist(idx_end_p1+1:end);
time_p2    = time_hist(idx_end_p1+1:end);

fprintf('Phase 2 selesai. Iter: %d | Time: %.2fs\n', out_p2.iterations, t_stage2);

%  Phase 3: Freeze W1,B1,W2,B2 → Update W3,B3 via Newton
disp('--- Phase 3: Newton- untuk W3,B3 ---');

w_p3 = [w_stage1(sw_nn_elm(1,1):sw_nn_elm(2,2)); w_p2];

W2 = reshape(w_p3(sw_nn_elm(3,1):sw_nn_elm(3,2)), nn_elm(2)+1, nn_elm(3));
B2 = reshape(w_p3(sw_nn_elm(4,1):sw_nn_elm(4,2)), 1,            nn_elm(3));

h2    = H1_aug * W2 + B2;
H2    = g(h2);
H2_x  = dg(h2)  .* (H1_x_aug  * W2);
H2_xx = d2g(h2) .* (H1_x_aug  * W2).^2 ...
          + dg(h2)  .* (H1_xx_aug * W2);

beta0 = w_p3(sw_nn_elm(5,1):sw_nn_elm(6,2));
beta0 = beta0(:);

tic;
[beta_opt, MSE_phase3, iter_n] = newton_phase3( ...
    beta0, x, H2, H2_x, H2_xx, 1e-8, 10);
t_stage3 = toc;

w_nn_elm = [w_p3(sw_nn_elm(1,1):sw_nn_elm(4,2)); beta_opt];
t_nn_elm = t_stage1 + t_stage2 + t_stage3;

u_nn_elm   = NN2(w_nn_elm, x, nn_elm, sw_nn_elm);
err_nn_elm = sqrt(sum((u_nn_elm-u_analytic).^2)) / sqrt(sum(u_analytic.^2));
mse_nn_elm = mean((u_nn_elm - u_analytic).^2);

fprintf('NN-ELM selesai. MSE: %.3e | L2: %.3e | Total Time: %.2fs\n', ...
        mse_nn_elm, err_nn_elm, t_nn_elm);
fprintf('Phase 3 selesai. Iter Newton: %d | Time: %.2fs\n', iter_n, t_stage3);
fprintf('NN-ELM selesai. L2: %.3e | Total Time: %.2fs\n', err_nn_elm, t_nn_elm);

%% ELM MURNI
disp('=== ELM Murni ===');

% Pakai w0_elm
W1_elm = reshape(w0_elm(sw_nn_elm(1,1):sw_nn_elm(1,2)), nn_elm(1), nn_elm(2));
B1_elm = reshape(w0_elm(sw_nn_elm(2,1):sw_nn_elm(2,2)), 1,          nn_elm(2));
W2_elm = reshape(w0_elm(sw_nn_elm(3,1):sw_nn_elm(3,2)), nn_elm(2)+1, nn_elm(3));
B2_elm = reshape(w0_elm(sw_nn_elm(4,1):sw_nn_elm(4,2)), 1,           nn_elm(3));

h1_elm        = x * W1_elm + B1_elm;
H1_elm        = g(h1_elm);
H1_elm_aug    = [x, H1_elm];
h1_x_elm      = ones(size(x)) * W1_elm;
H1_x_elm      = dg(h1_elm)  .* h1_x_elm;
H1_xx_elm     = d2g(h1_elm) .* (h1_x_elm.^2);
H1_x_aug_elm  = [ones(size(x)),  H1_x_elm];
H1_xx_aug_elm = [zeros(size(x)), H1_xx_elm];

h2_elm    = H1_elm_aug * W2_elm + B2_elm;
H2_elm    = g(h2_elm);
H2_x_elm  = dg(h2_elm)  .* (H1_x_aug_elm  * W2_elm);
H2_xx_elm = d2g(h2_elm) .* (H1_x_aug_elm  * W2_elm).^2 ...
          + dg(h2_elm)  .* (H1_xx_aug_elm * W2_elm);

beta0_elm = w0_elm(sw_nn_elm(5,1):sw_nn_elm(6,2));
beta0_elm = beta0_elm(:);

tic;
[beta_elm, MSE_elm_hist, iter_elm] = newton_phase3( ...
    beta0_elm, x, H2_elm, H2_x_elm, H2_xx_elm, 1e-8, 1000);
t_elm = toc;

w_elm_only = [w0_elm(sw_nn_elm(1,1):sw_nn_elm(4,2)); beta_elm];
u_elm      = NN2(w_elm_only, x, nn_elm, sw_nn_elm);
err_elm    = sqrt(sum((u_elm-u_analytic).^2)) / sqrt(sum(u_analytic.^2));
mse_elm = mean((u_elm - u_analytic).^2);

fprintf('ELM selesai. Iter N: %d | MSE: %.3e | L2: %.3e | Time: %.2fs\n', ...
        iter_elm, mse_elm, err_elm, t_elm);
fprintf('ELM selesai. Iter N: %d | L2: %.3e | Time: %.2fs\n', ...
        iter_elm, err_elm, t_elm);

%% PLOT

figure;
set(gcf, 'Position', [100, 100, 1050, 350]);

subplot(1,3,1);
plot(time_p1, MSE_phase1, 'b-', 'LineWidth', 1.5);
set(gca, 'YScale', 'log'); axis square; grid on;
title('Phase 1'); ylabel('Loss'); xlabel('Time (s)');

subplot(1,3,2);
plot(time_p2, MSE_phase2, 'b-', 'LineWidth', 1.5);
set(gca, 'YScale', 'log'); axis square; grid on;
title('Phase 2'); ylabel('Loss'); xlabel('Time (s)');

subplot(1,3,3);
plot(MSE_phase3, 'b-', 'LineWidth', 1.5);
set(gca, 'YScale', 'log'); axis square; grid on;
title('Phase 3'); ylabel('Loss'); xlabel('Iterasi Newton');

figure;

MSE_p1  = MSE_phase1(:);
MSE_p2  = MSE_phase2(:);
MSE_p3  = MSE_phase3(:);
MSE_combined = [MSE_p1; MSE_p2];

idx_p1_end = length(MSE_p1) - 1;
idx_p2_end = length(MSE_combined) - 1;
idx_p3_end = idx_p2_end + length(MSE_p3);

% NN
plot(0:length(MSE_hist_nn)-1, MSE_hist_nn, 'r-', 'LineWidth', 1.8);
hold on;

% NN-ELM Phase 1 & 2
plot(0:idx_p2_end, MSE_combined, 'b--', 'LineWidth', 1.8);

% NN-ELM Phase 3
plot(idx_p2_end + (0:length(MSE_p3)-1), MSE_p3, 'b:', 'LineWidth', 1.8);

% Tanda garis transisi
xline(idx_p1_end, '--k', 'Phase 1|2', ...
      'LabelVerticalAlignment','bottom', 'LineWidth', 1);
xline(idx_p2_end, '--m', 'Phase 2|3', ...
      'LabelVerticalAlignment','top', 'LineWidth', 1);

set(gca, 'YScale', 'log');
xlabel('Iterasi'); ylabel('Loss');
legend('NN Murni', 'NN-ELM (P1+P2)', 'NN-ELM (P3)', 'Location','best');
title('NN vs NN-ELM Training Curve');
grid on;

% --- Solusi ---
figure;
plot(x, u_analytic, 'k-',  'LineWidth', 2.5); hold on;
plot(x, u_nn,       'r-.', 'LineWidth', 1.5);
plot(x, u_nn_elm,   'b--', 'LineWidth', 1.5);
plot(x, u_elm,      'g:',  'LineWidth', 1.5);
legend('Analitik','NN','NN-ELM','ELM','Location','best');
xlabel('x'); ylabel('u(x)');
title('Solusi Bratu 1D: Perbandingan Metode');
grid on;

% --- Absolute Error ---
figure;
semilogy(x, abs(u_nn     - u_analytic), 'r-',  'LineWidth', 1.5); hold on;
semilogy(x, abs(u_nn_elm - u_analytic), 'b--', 'LineWidth', 1.5);
semilogy(x, abs(u_elm    - u_analytic), 'g:',  'LineWidth', 1.5);
legend('NN','NN-ELM','ELM','Location','best');
xlabel('x'); ylabel('|u - u_{analitik}|');
title('Absolute Error per Titik');
grid on;

% --- Bar L2 Error ---
figure;
bar([err_nn, err_nn_elm, err_elm]);
set(gca,'XTickLabel',{'NN','NN-ELM','ELM'});
ylabel('Relative L2 Error');
title('Perbandingan Error');
grid on;

% --- Summary ---

fprintf('\n============= SUMMARY =============\n');
fprintf('%-10s | MSE = %.3e | L2 err = %.3e | Time = %.2fs\n', ...
        'NN', mse_nn, err_nn, t_nn);
fprintf('%-10s | MSE = %.3e | L2 err = %.3e | Time = %.2fs\n', ...
        'NN-ELM', mse_nn_elm, err_nn_elm, t_nn_elm);
fprintf('%-10s | MSE = %.3e | L2 err = %.3e | Time = %.2fs\n', ...
        'ELM', mse_elm, err_elm, t_elm);

%% HELPER FUNCTIONS

function stop = outfun_nn(w, optimValues, state, x, nn, sw)
% outfun untuk NN murni (problem_bratu1)
    stop = false;
    global MSE_hist time_hist
    switch state
        case 'init'
            L = problem_bratu1(w, x, nn, sw);
            MSE_hist  = L;
            time_hist = toc;
        case 'iter'
            L = problem_bratu1(w, x, nn, sw);
            MSE_hist(end+1)  = L;
            time_hist(end+1) = toc;
    end
end

function stop = outfun_bratu(w, optimValues, state, x, nn_elm, sw_nn_elm)
% outfun untuk NN-ELM Phase 1 (problem_bratu2)
    stop = false;
    global MSE_hist time_hist
    switch state
        case 'init'
            L = problem_bratu2(w, x, nn_elm, sw_nn_elm);
            MSE_hist  = L;
            time_hist = toc;
        case 'iter'
            L = problem_bratu2(w, x, nn_elm, sw_nn_elm);
            MSE_hist(end+1)  = L;
            time_hist(end+1) = toc;
    end
end

function stop = outfun_bratu_phase2(w, optimValues, state, x, nn_elm, sw_p2, ...
                                     H1_aug, H1_x_aug, H1_xx_aug)
% outfun untuk NN-ELM Phase 2 (problem_bratu_phase2)
    stop = false;
    global MSE_hist time_hist
    switch state
        case 'init'
            L = problem_bratu_phase2(w, x, nn_elm, sw_p2, H1_aug, H1_x_aug, H1_xx_aug);
            MSE_hist(end+1)  = L;
            time_hist(end+1) = toc;
        case 'iter'
            L = problem_bratu_phase2(w, x, nn_elm, sw_p2, H1_aug, H1_x_aug, H1_xx_aug);
            MSE_hist(end+1)  = L;
            time_hist(end+1) = toc;
    end
end