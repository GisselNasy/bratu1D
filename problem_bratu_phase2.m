function [L, G] = problem_bratu_phase2(w, x, nn, sw, H1_aug, H1_x_aug, H1_xx_aug)
% PROBLEM_BRATU_PHASE2
%   Loss function Phase 2 NN-ELM Bratu 1D.
%   W1,B1 frozen. Optimasi: W2, B2, W3, B3.
%
%   sw masuk [4 x 2], urutan baris: W2, B2, W3, B3

    lambda = 1;
    w = w(:);

    n2 = nn(2) + 1;
    n3 = nn(3);

    W2 = reshape(w(sw(1,1):sw(1,2)), n2, n3);
    B2 = reshape(w(sw(2,1):sw(2,2)), 1,  n3);
    W3 = reshape(w(sw(3,1):sw(3,2)), n3, nn(4));
    B3 = w(sw(4,1):sw(4,2));

    h2    = H1_aug * W2 + B2;
    H2    = g(h2);
    h2_x  = H1_x_aug  * W2;
    h2_xx = H1_xx_aug * W2;
    H2_x  = dg(h2)  .* h2_x;
    H2_xx = d2g(h2) .* (h2_x.^2) + dg(h2) .* h2_xx;

    u_raw    = H2    * W3 + B3;
    u_raw_x  = H2_x  * W3;
    u_raw_xx = H2_xx * W3;

    phi    = x - x.^2;
    phi_x  = 1 - 2*x;
    phi_xx = -2*ones(size(x));

    U    = u_raw    .* phi;
    U_xx = u_raw_xx .* phi + 2*u_raw_x .* phi_x + u_raw .* phi_xx;

    F = U_xx + lambda * exp(U);
    L = sum(F.^2);

    if nargout > 1
        N_pts = length(x);
        J     = zeros(N_pts, length(w));

        dgh2  = dg(h2);
        d2gh2 = d2g(h2);
        d3gh2 = d3g(h2);
        h2x2  = h2_x.^2;
        expU  = exp(U);

        for j = 1:n3
            W3j = W3(j);
            for i = 1:n2
                du    = H1_aug(:,i)    .* dgh2(:,j)   * W3j;
                du_x  = H1_aug(:,i)    .* d2gh2(:,j)  .* h2_x(:,j)  * W3j ...
                      + H1_x_aug(:,i)  .* dgh2(:,j)   * W3j;
                du_xx = H1_aug(:,i)    .* d3gh2(:,j)  .* h2x2(:,j)  * W3j ...
                      + H1_x_aug(:,i)  .* d2gh2(:,j)  .* h2_x(:,j)  * W3j * 2 ...
                      + H1_aug(:,i)    .* d2gh2(:,j)  .* h2_xx(:,j) * W3j ...
                      + H1_xx_aug(:,i) .* dgh2(:,j)   * W3j;

                dU    = du    .* phi;
                dU_xx = du_xx .* phi + 2*du_x .* phi_x + du .* phi_xx;

                col = sw(1,1) + (j-1)*n2 + (i-1);
                J(:, col) = dU_xx + lambda * expU .* dU;
            end
        end

        for j = 1:n3
            W3j   = W3(j);
            du    = dgh2(:,j)  * W3j;
            du_x  = d2gh2(:,j) .* h2_x(:,j)  * W3j;
            du_xx = d3gh2(:,j) .* h2x2(:,j)  * W3j ...
                  + d2gh2(:,j) .* h2_xx(:,j) * W3j;

            dU    = du    .* phi;
            dU_xx = du_xx .* phi + 2*du_x .* phi_x + du .* phi_xx;

            col = sw(2,1) + (j-1);
            J(:, col) = dU_xx + lambda * expU .* dU;
        end

        dU    = H2    .* phi;
        dU_xx = H2_xx .* phi + 2*H2_x .* phi_x + H2 .* phi_xx;
        J(:, sw(3,1):sw(3,2)) = dU_xx + lambda * expU .* dU;

        dU    = phi;
        dU_xx = phi_xx;
        J(:, sw(4,1):sw(4,2)) = dU_xx + lambda * expU .* dU;

        G = 2 * (J' * F);
        G = G(:);
    end
end
