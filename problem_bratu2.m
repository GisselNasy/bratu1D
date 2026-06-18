function [L, G] = problem_bratu2(w, x, nn_elm, sw_nn_elm)
    lambda = 1;
    [U, U_x, U_xx, h1, H1, h2, H2, h1_x, H1_x, h2_x, H2_x, h1_xx, H1_xx, h2_xx, H2_xx, W1, B1, W2, B2, W3, B3] = NN2(w, x, nn_elm, sw_nn_elm);
    % [U, h1, H1, h2, H2, W1, B1, W2, B2, W3, B3] = NN(w, x, nn, sw)

    alpha = 10^2;
    h = 7.5*10^(-4);

    % U = NN(w, x, nn, sw);
    % u_left = NN(w, x-h, nn, sw);
    % u_right = NN(w, x+h, nn, sw);
    % u_x = (u_right - u_left)/(2*h);
    % u_xx = (u_left - 2*U + u_right)/(h^2);

    F = U_xx + lambda*exp(U);
    L = sum(F.^2);

    if nargout > 1
        %% Jacobian

        J = zeros(size(F,1), length(w)); 

        % X = [x y z];
        X = x;        
        X_x  = ones(size(x));
        X_xx  = zeros(size(x));

        % All spatial variables
        dgh1 = dg(h1);
		d2gh1 = d2g(h1);
		d3gh1 = d3g(h1);
		dgh2 = dg(h2);
		d2gh2 = d2g(h2);
		d3gh2 = d3g(h2);

        dgh2W3 = dgh2.*W3';

        W2_sub = W2(2:end, :);
        dgh2W3W2 = (dgh2W3 * W2_sub'); 
        dgh1dgh2W3W2 = dgh1 .* dgh2W3W2;

        % dgh2W3W2 = ( ( dgh2W3 )*W2' );

        % dgh1dgh2W3W2 = dgh1.*dgh2W3W2;

        % Spatial variable: x
        h1x2 = (h1_x.^2);
		h2x2 = (h2_x.^2);

        d2gh2h2xW3 = d2gh2.*h2_x.*W3';
        d3gh2h2x2W3 = d3gh2.*h2x2.*W3';
        d2gh2h2xxW3 = d2gh2.*h2_xx.*W3';
        h2xd2gh2W32 = h2_x.*d2gh2.*W3'.*2;

        d2gh1h1x = d2gh1.*h1_x;

        dgh1d2gh2h2xW3W2 = dgh1.*( ( d2gh2h2xW3 )*W2_sub' );
        d2gh1h1xdgh2W3W2 = d2gh1h1x.*dgh2W3W2;
        dgh1d3gh2h2x2W3W2 = dgh1.*( ( d3gh2h2x2W3 )*W2_sub' );
        d2gh1h1xh2xd2gh2W32W2 = d2gh1h1x.*( ( h2xd2gh2W32 )*W2_sub' );
        dgh1d2gh2h2xxW3W2 = dgh1.*( ( d2gh2h2xxW3 )*W2_sub' );
        d3gh1h1x2dgh2W3W2 = d3gh1.*h1x2.*dgh2W3W2;
        d2gh1h1xxdgh2W3W2 = d2gh1.*h1_xx.*dgh2W3W2;
        dgh1h2xd2gh2W32W2 = dgh1.*( ( h2xd2gh2W32 )*W2_sub' );
        d2gh1h1x2dgh2W3W2 = d2gh1h1x.*2.*dgh2W3W2;

        %% Input --> First Hidden Layer

        % Weight
        n1 = size(W1,1);
        for i = 1:n1
            du = X(:,i).*dgh1dgh2W3W2;
            du_x = X(:,i).*dgh1d2gh2h2xW3W2 ...
                   + X(:,i).*d2gh1h1xdgh2W3W2 + X_x(:,i).*dgh1dgh2W3W2;
            du_xx = X(:,i).*dgh1d3gh2h2x2W3W2 ...
                    + X(:,i).*d2gh1h1xh2xd2gh2W32W2 + X_x(:,i).*dgh1h2xd2gh2W32W2 ...
                    + X(:,i).*dgh1d2gh2h2xxW3W2 ...
                    + X(:,i).*d3gh1h1x2dgh2W3W2 + X_x(:,i).*d2gh1h1x2dgh2W3W2 + X(:,i).*d2gh1h1xxdgh2W3W2 + X_xx(:,i).*dgh1dgh2W3W2;

            dU    = du .* (x - x.^2);
            dU_xx = du_xx .* (x - x.^2) + 2*du_x .* (1 - 2*x) + du .* (-2 * ones(size(x)));

            J(:, i:n1:sw_nn_elm(1,2)) = dU_xx + lambda*exp(U).*dU;
        end

        % Bias
        du = dgh1dgh2W3W2;
        du_x = dgh1d2gh2h2xW3W2 ...
               + d2gh1h1xdgh2W3W2;

        du_xx = dgh1d3gh2h2x2W3W2 ...
                + d2gh1h1xh2xd2gh2W32W2 ...
                + dgh1d2gh2h2xxW3W2 ...
                + d3gh1h1x2dgh2W3W2 + d2gh1h1xxdgh2W3W2;

            dU    = du .* (x - x.^2);
            dU_xx = du_xx .* (x - x.^2) + 2*du_x .* (1 - 2*x) + du .* (-2 * ones(size(x)));

        J(:, sw_nn_elm(2,1):sw_nn_elm(2,2)) = dU_xx + lambda*exp(U).*dU;

        %% First Hidden Layer --> Second Hidden Layer

        H1_aug = [x H1]; 
        H1_x_aug = [ones(size(x)) h1_x.*dg(h1)];
        H1_xx_aug = [zeros(size(x)) h1_xx.*dg(h1) + (h1_x.^2).*d2g(h1)];

        % Weight
        n2 = size(W2,1);
        for i = 1:n2
            du = H1_aug(:,i).*dgh2W3;
            du_x = H1_aug(:,i).*d2gh2h2xW3 + H1_x_aug(:,i).*dgh2W3;

            du_xx = H1_aug(:,i).*d3gh2h2x2W3 + H1_x_aug(:,i).*h2xd2gh2W32 + H1_aug(:,i).*d2gh2h2xxW3 + H1_xx_aug(:,i).*dgh2W3;

            dU    = du .* (x - x.^2);
            dU_xx = du_xx .* (x - x.^2) + 2*du_x .* (1 - 2*x) + du .* (-2 * ones(size(x)));

            J(:, sw_nn_elm(2,2)+i : n2 : sw_nn_elm(3,2)) = dU_xx + lambda*exp(U) .* dU;
        end

        % Bias
        du = dgh2W3;
        du_x = d2gh2h2xW3;
        du_xx = d3gh2h2x2W3 + d2gh2h2xxW3;

        dU    = du .* (x - x.^2);
        dU_xx = du_xx .* (x - x.^2) + 2*du_x .* (1 - 2*x) + du .* (-2 * ones(size(x)));

        J(:, sw_nn_elm(4,1):sw_nn_elm(4,2)) = dU_xx + lambda*exp(U).*dU;

        %% Second Hidden Layer --> Output

        % Weight
        du = H2;
        du_x = H2_x;
        du_xx = H2_xx;

        dU    = du .* (x - x.^2);
        dU_xx = du_xx .* (x - x.^2) + 2*du_x .* (1 - 2*x) + du .* (-2 * ones(size(x)));

        J(:, sw_nn_elm(5,1):sw_nn_elm(5,2)) = dU_xx + lambda*exp(U).*dU;

        % Bias
        du = ones(size(U));
        du_x = zeros(size(U));
        du_xx = zeros(size(U));

        dU    = du .* (x - x.^2);
        dU_xx = du_xx .* (x - x.^2) + 2*du_x .* (1 - 2*x) + du .* (-2 * ones(size(x)));

        J(:, sw_nn_elm(6,1):sw_nn_elm(6,2)) = dU_xx + lambda*exp(U).*dU;

        %%
        % G = J;
        G = 2 * (J' * F);
        G = G(:);
    end
end
