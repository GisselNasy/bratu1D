% clc
% 
% % Check Gradient
% 
% w = [w0];
% 
% % options = optimoptions('fsolve', ...
% %     'Algorithm', 'levenberg-marquardt', ...
% %     'Display', 'iter', ...
% %     'MaxFunctionEvaluations', 1e+20, ...
% %     'MaxIterations', 0, ...
% %     'OutputFcn', @outfun, ...
% %     'SpecifyObjectiveGradient', false, ...
% %     'StepTolerance', 1e-12);
% 
% options = optimoptions('fminunc', ...
%     'Display', 'iter', ...
%     'HessianApproximation', 'bfgs', ...
%     'MaxFunctionEvaluations', 1e+20, ...
%     'MaxIterations', 0, ...
%     'SpecifyObjectiveGradient', false, ...
%     'StepTolerance', 1e-12);
% 
% 
% [w, fval, exitflag, output, jacobian] = fsolve(@problem_bratu1, w, options, x, nn, sw);
% 
% [F, J] = problem_bratu1(w, x, nn, sw);
% 
% selisihJ = J - jacobian;
% 
% dJ = max(max(abs(selisihJ(:, 1:66))))
% 

clc

%% Check Gradient
w = w0;
    w = w(:);  % paksa kolom
% Hitung gradien analitik
[L, G_analytic] = problem_bratu1(w, x, nn, sw);

% Hitung gradien numerik (central finite difference)
eps_fd   = 1e-5;
G_numeric = zeros(size(w));
for i = 1:length(w)
    w_plus  = w; w_plus(i)  = w_plus(i)  + eps_fd;
    w_minus = w; w_minus(i) = w_minus(i) - eps_fd;
    L_plus  = problem_bratu1(w_plus,  x, nn, sw);
    L_minus = problem_bratu1(w_minus, x, nn, sw);
    G_numeric(i) = (L_plus - L_minus) / (2*eps_fd);
end

%% Metrik
selisih    = G_analytic - G_numeric;
norm_error = norm(selisih) / (norm(G_numeric) + 1e-12);

fprintf('============================================================\n');
fprintf('Gradient Check Summary\n');
fprintf('============================================================\n');
fprintf('norm(G_analytic)            : %.6e\n', norm(G_analytic));
fprintf('norm(G_numeric)             : %.6e\n', norm(G_numeric));
fprintf('norm(selisih)               : %.6e\n', norm(selisih));
fprintf('Normalized gradient error   : %.6e\n', norm_error);
if norm_error < 1e-4
    fprintf('Status: PASSED\n');
elseif norm_error < 1e-2
    fprintf('Status: WARNING - periksa lebih lanjut\n');
else
    fprintf('Status: FAILED - ada bug di Jacobian\n');
end
fprintf('============================================================\n');

%% Sample 10 parameter pertama
fprintf('\nSample perbandingan (10 parameter pertama):\n');
fprintf('%5s %15s %15s %15s\n', 'idx','G_analytic','G_numeric','ratio');
for i = 1:10
    g_n = G_numeric(i);
    if abs(g_n) > 1e-10
        ratio = G_analytic(i) / g_n;
    else
        ratio = NaN;
    end
    fprintf('%5d %15.6e %15.6e %15.6e\n', i, G_analytic(i), g_n, ratio);
end

%% Per layer
fprintf('\nNormalized error per layer:\n');
fprintf('%5s %10s %10s %15s %15s %15s\n', ...
    'Layer','idx_start','idx_end','norm_analitik','norm_numerik','norm_error');
layer_names = {'W1','B1','W2','B2','W3','B3'};
for k = 1:size(sw,1)
    idx  = sw(k,1):sw(k,2);
    g_a  = G_analytic(idx);
    g_n  = G_numeric(idx);
    nerr = norm(g_a - g_n) / (norm(g_n) + 1e-12);
    fprintf('%5s %10d %10d %15.6e %15.6e %15.6e\n', ...
        layer_names{k}, sw(k,1), sw(k,2), norm(g_a), norm(g_n), nerr);
end

%% Visualisasi 1: Scatter analitik vs numerik
figure;
scatter(G_numeric, G_analytic, 5, 'filled');
hold on;
lim_min = min([G_numeric(:); G_analytic(:)]);
lim_max = max([G_numeric(:); G_analytic(:)]);
plot([lim_min lim_max], [lim_min lim_max], 'r--', LineWidth=1.5);
xlabel('G numeric');
ylabel('G analytic');
title(sprintf('Gradient Check: Analitik vs Numerik (err=%.2e)', norm_error));
legend('parameter', 'ideal y=x', Location='northwest');
grid on;

% Cek apakah selisih berpola (bukan random noise)
figure;
subplot(2,1,1);
plot(G_analytic, 'r-'); hold on; plot(G_numeric, 'b--');
legend('Analitik','Numerik'); title('Nilai Gradient');

subplot(2,1,2);
plot(selisih, 'k-');
title('Selisih (G\_analytic - G\_numeric)');
xlabel('Indeks parameter'); grid on;

% Cek apakah selisih = konstanta * G_numeric
ratio_all = G_analytic ./ (G_numeric + 1e-12);
figure;
plot(ratio_all);
title('Ratio G\_analytic / G\_numeric per elemen');
ylabel('ratio'); xlabel('indeks'); grid on;
yline(1,'r--'); yline(-1,'b--');

% Statistik ratio untuk elemen non-kecil
mask = abs(G_numeric) > 1e-3 * max(abs(G_numeric));
fprintf('Ratio stats (elemen signifikan):\n');
fprintf('  min  : %.6f\n', min(ratio_all(mask)));
fprintf('  max  : %.6f\n', max(ratio_all(mask)));
fprintf('  mean : %.6f\n', mean(ratio_all(mask)));
fprintf('  std  : %.6f\n', std(ratio_all(mask)));

% Cek indeks dengan selisih terbesar
[~, bad_idx] = sort(abs(selisih), 'descend');
fprintf('\n10 parameter dengan selisih terbesar:\n');
fprintf('%5s %15s %15s %15s\n','idx','G_analytic','G_numeric','selisih');
for i = 1:10
    j = bad_idx(i);
    fprintf('%5d %15.6e %15.6e %15.6e\n', j, G_analytic(j), G_numeric(j), selisih(j));
end
G_analytic = G_analytic(:);  % paksa kolom
G_numeric  = G_numeric(:);   % paksa kolom
selisih    = G_analytic - G_numeric;  % sekarang 411x1
% Tambahkan diagnosis ini PERTAMA:
fprintf('size w          : %d x %d\n', size(w));
fprintf('size G_analytic : %d x %d\n', size(G_analytic));
fprintf('size G_numeric  : %d x %d\n', size(G_numeric));
fprintf('size selisih    : %d x %d\n', size(selisih));

