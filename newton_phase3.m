% function [beta, MSE_hist, iter] = newton_phase3( ...
%     beta0, x, H2, H2_x, H2_xx, tol, max_iter)
% 
% %   Update beta = [W3; B3] via Newton-Raphson iteratif
% %   W1,B1,W2,B2 frozen (H2, H2_x, H2_xx sudah tetap)
% %   Update: beta_{k+1} = beta_k - (J'J + muI)^{-1} J'F
% 
%     lambda   = 1;
%     beta     = beta0(:);
%     n3       = size(H2, 2);
%     N        = length(x);
%     MSE_hist = zeros(max_iter, 1);
% 
%     phi    = x - x.^2;
%     phi_x  = 1 - 2*x;
%     phi_xx = -2*ones(N, 1);
% 
%     % fprintf('  NR iter |   ||F||^2\n');
%     % fprintf('  --------|-----------\n');
% 
%     % Ekstrak W3 dan B3 dari vektor beta
% 
%     for iter = 1:max_iter
% 
%         W3 = beta(1:n3);
%         B3 = beta(n3+1:end);
% 
%     % Hitung prediksi U dan turunannya berdasarkan bobot saat ini
%         u_raw    = H2    * W3 + B3;
%         u_raw_x  = H2_x  * W3;
%         u_raw_xx = H2_xx * W3;
% 
%         U    = u_raw    .* phi;
%         U_xx = u_raw_xx .* phi + 2*u_raw_x .* phi_x + u_raw .* phi_xx;
% 
%     % Evaluasi error (F) terhadap persamaan fisika yang dituju
%         F = U_xx + lambda * exp(U);
%         L = sum(F.^2);
%         MSE_hist(iter) = L;
% 
%         % if mod(iter, 10) == 0 || iter == 1
%         %     fprintf('  %7d | %.6e\n', iter, L);
%         % end
% 
%     % Cek Konvergensi: Jika error lebih kecil dari tol, berhenti
%         % if L < tol
%         %     fprintf('  Konvergen pada iterasi %d, ||F||^2 = %.3e\n', iter, L);
%         %     break;
%         % end
% 
%         % Jacobian dF/dbeta (eksak)
%         dU_dW3    = H2    .* phi;
%         dU_xx_dW3 = H2_xx .* phi + 2*H2_x .* phi_x + H2 .* phi_xx;
%         J_W3      = dU_xx_dW3 + lambda * exp(U) .* dU_dW3;   % [N x n3]
% 
%         dU_dB3    = phi;
%         dU_xx_dB3 = phi_xx;
%         J_B3      = dU_xx_dB3 + lambda * exp(U) .* dU_dB3;   % [N x 1]
% 
%         J_beta = [J_W3, J_B3];                               % [N x (n3+1)]
% 
%         % Newton-Raphson step
%         JtJ        = J_beta' * J_beta;
%         mu         = 1e-10 * norm(JtJ, 'fro'); %regularisasi
%         delta_beta = (JtJ + mu * eye(size(J_beta,2))) \ (J_beta' * F);
% 
%         beta = beta - delta_beta;
%     end
% 
%     MSE_hist = MSE_hist(1:iter);
%     % fprintf('  NR selesai: %d iterasi, Loss = %.3e\n', iter, L);
% end

function [beta, MSE_hist, iter] = newton_phase3( ...
    beta0, x, H2, H2_x, H2_xx, tol, max_iter)

% ==========================================================
% Phase 3 PINN-ELM
% Newton update sesuai paper Fabiani
% J(beta) * d_beta = -F(beta)
% beta_{k+1} = beta_k + d_beta
% ==========================================================

    lambda = 1;

    beta = beta0(:);

    n3 = size(H2,2);
    N  = length(x);

    MSE_hist = zeros(max_iter,1);

    phi    = x - x.^2;
    phi_x  = 1 - 2*x;
    phi_xx = -2*ones(N,1);

    for iter = 1:max_iter

        % =====================================
        % Ekstrak parameter output layer
        % =====================================
        W3 = beta(1:n3);
        B3 = beta(n3+1);

        % =====================================
        % Hitung solusi dan turunannya
        % =====================================
        u_raw    = H2    * W3 + B3;
        u_raw_x  = H2_x  * W3;
        u_raw_xx = H2_xx * W3;

        U    = u_raw    .* phi;
        U_xx = u_raw_xx .* phi ...
             + 2*u_raw_x .* phi_x ...
             + u_raw .* phi_xx;

        % =====================================
        % Residual Bratu
        % =====================================
        F = U_xx + lambda * exp(U);

        loss = mean(F.^2);

        MSE_hist(iter) = loss;

        % =====================================
        % Cek konvergensi
        % =====================================
        if loss < tol
            break;
        end

        % =====================================
        % Jacobian dF/d(beta)
        % =====================================
        dU_dW3    = H2 .* phi;

        dU_xx_dW3 = H2_xx .* phi ...
                  + 2*H2_x .* phi_x ...
                  + H2 .* phi_xx;

        J_W3 = dU_xx_dW3 ...
             + lambda * exp(U) .* dU_dW3;

        dU_dB3    = phi;

        dU_xx_dB3 = phi_xx;

        J_B3 = dU_xx_dB3 ...
             + lambda * exp(U) .* dU_dB3;

        J_beta = [J_W3 , J_B3];

        % =====================================
        % Newton step sesuai paper
        % J_beta * d_beta = -F
        % =====================================
        d_beta = -pinv(J_beta) * F;

        % update
        beta = beta + d_beta;

    end

    MSE_hist = MSE_hist(1:iter);

end
