function [L, G] = problem_bratu1(w, x, nn, sw)
    lambda = 2;
    % [U, U_x, U_xx, h1, H1, h2, H2, h1_x, H1_x, h2_x, H2_x, h1_xx, H1_xx, h2_xx, H2_xx, W1, B1, W2, B2, W3, B3] = NN(w, x, nn, sw)
    % [U, h1, H1, h2, H2, W1, B1, W2, B2, W3, B3] = NN(w, x, nn, sw)

    alpha = 10^2;
    h = 7.5*10^(-4);

    u = NN(w, x, nn, sw);
    u_left = NN(w, x-h, nn, sw);
    u_right = NN(w, x+h, nn, sw);
    u_x = (u_right - u_left)/(2*h);
    u_xx = (u_left - 2*u + u_right)/(h^2);
 
    F = u_xx + lambda*exp(u);
    L = sum(F.^2);

    if nargout > 1
        %% Jacobian

        J = zeros(size(F,1), size(w,2));

        X = [x y z];
        X_x  = [ones(size(x)) zeros(size(y)) zeros(size(z))];
        X_xx  = [zeros(size(x)) zeros(size(y)) zeros(size(z))];
        X_y  = [zeros(size(x)) ones(size(y)) zeros(size(z))];
        X_yy  = [zeros(size(x)) zeros(size(y)) zeros(size(z))];
        X_z  = [zeros(size(x)) zeros(size(y)) ones(size(z))];
        X_zz  = [zeros(size(x)) zeros(size(y)) zeros(size(z))];
        
        % All spatial variables
        dgh1 = dg(h1);
		d2gh1 = d2g(h1);
		d3gh1 = d3g(h1);
		dgh2 = dg(h2);
		d2gh2 = d2g(h2);
		d3gh2 = d3g(h2);

        dgh2W3 = dgh2.*W3';

        dgh2W3W2 = ( ( dgh2W3 )*W2' );

        dgh1dgh2W3W2 = dgh1.*dgh2W3W2;

        % Spatial variable: x
        h1x2 = (h1_x.^2);
		h2x2 = (h2_x.^2);

        d2gh2h2xW3 = d2gh2.*h2_x.*W3';
        d3gh2h2x2W3 = d3gh2.*h2x2.*W3';
        d2gh2h2xxW3 = d2gh2.*h2_xx.*W3';
        h2xd2gh2W32 = h2_x.*d2gh2.*W3'.*2;

        d2gh1h1x = d2gh1.*h1_x;

        dgh1d2gh2h2xW3W2 = dgh1.*( ( d2gh2h2xW3 )*W2' );
        d2gh1h1xdgh2W3W2 = d2gh1h1x.*dgh2W3W2;
        dgh1d3gh2h2x2W3W2 = dgh1.*( ( d3gh2h2x2W3 )*W2' );
        d2gh1h1xh2xd2gh2W32W2 = d2gh1h1x.*( ( h2xd2gh2W32 )*W2' );
        dgh1d2gh2h2xxW3W2 = dgh1.*( ( d2gh2h2xxW3 )*W2' );
        d3gh1h1x2dgh2W3W2 = d3gh1.*h1x2.*dgh2W3W2;
        d2gh1h1xxdgh2W3W2 = d2gh1.*h1_xx.*dgh2W3W2;
        dgh1h2xd2gh2W32W2 = dgh1.*( ( h2xd2gh2W32 )*W2' );
        d2gh1h1x2dgh2W3W2 = d2gh1h1x.*2.*dgh2W3W2;

        % Spatial variable: y
        h1y2 = (h1_y.^2);
		h2y2 = (h2_y.^2);

        d2gh2h2yW3 = d2gh2.*h2_y.*W3';
        d3gh2h2y2W3 = d3gh2.*h2y2.*W3';
        d2gh2h2yyW3 = d2gh2.*h2_yy.*W3';
        h2yd2gh2W32 = h2_y.*d2gh2.*W3'.*2;

        d2gh1h1y = d2gh1.*h1_y;

        dgh1d2gh2h2yW3W2 = dgh1.*( ( d2gh2h2yW3 )*W2' );
        d2gh1h1ydgh2W3W2 = d2gh1h1y.*dgh2W3W2;
        dgh1d3gh2h2y2W3W2 = dgh1.*( ( d3gh2h2y2W3 )*W2' );
        d2gh1h1yh2yd2gh2W32W2 = d2gh1h1y.*( ( h2yd2gh2W32 )*W2' );
        dgh1d2gh2h2yyW3W2 = dgh1.*( ( d2gh2h2yyW3 )*W2' );
        d3gh1h1y2dgh2W3W2 = d3gh1.*h1y2.*dgh2W3W2;
        d2gh1h1yydgh2W3W2 = d2gh1.*h1_yy.*dgh2W3W2;
        dgh1h2yd2gh2W32W2 = dgh1.*( ( h2yd2gh2W32 )*W2' );
        d2gh1h1y2dgh2W3W2 = d2gh1h1y.*2.*dgh2W3W2;

        % Spatial variable: z
        h1z2 = (h1_z.^2);
		h2z2 = (h2_z.^2);

        d2gh2h2zW3 = d2gh2.*h2_z.*W3';
        d3gh2h2z2W3 = d3gh2.*h2z2.*W3';
        d2gh2h2zzW3 = d2gh2.*h2_zz.*W3';
        h2zd2gh2W32 = h2_z.*d2gh2.*W3'.*2;

        d2gh1h1z = d2gh1.*h1_z;

        dgh1d2gh2h2zW3W2 = dgh1.*( ( d2gh2h2zW3 )*W2' );
        d2gh1h1zdgh2W3W2 = d2gh1h1z.*dgh2W3W2;
        dgh1d3gh2h2z2W3W2 = dgh1.*( ( d3gh2h2z2W3 )*W2' );
        d2gh1h1zh2zd2gh2W32W2 = d2gh1h1z.*( ( h2zd2gh2W32 )*W2' );
        dgh1d2gh2h2zzW3W2 = dgh1.*( ( d2gh2h2zzW3 )*W2' );
        d3gh1h1z2dgh2W3W2 = d3gh1.*h1z2.*dgh2W3W2;
        d2gh1h1zzdgh2W3W2 = d2gh1.*h1_zz.*dgh2W3W2;
        dgh1h2zd2gh2W32W2 = dgh1.*( ( h2zd2gh2W32 )*W2' );
        d2gh1h1z2dgh2W3W2 = d2gh1h1z.*2.*dgh2W3W2;


        %% Input --> First Hidden Layer

        % Weight
        n1 = size(W1,1);
        for i = 1:n1
            du = X(:,i).*dgh1dgh2W3W2;
            du_x = X(:,i).*dgh1d2gh2h2xW3W2 ...
                   + X(:,i).*d2gh1h1xdgh2W3W2 + X_x(:,i).*dgh1dgh2W3W2;
            du_y = X(:,i).*dgh1d2gh2h2yW3W2 ...
                   + X(:,i).*d2gh1h1ydgh2W3W2 + X_y(:,i).*dgh1dgh2W3W2;
            du_z = X(:,i).*dgh1d2gh2h2zW3W2 ...
                   + X(:,i).*d2gh1h1zdgh2W3W2 + X_z(:,i).*dgh1dgh2W3W2;
            du_xx = X(:,i).*dgh1d3gh2h2x2W3W2 ...
                    + X(:,i).*d2gh1h1xh2xd2gh2W32W2 + X_x(:,i).*dgh1h2xd2gh2W32W2 ...
                    + X(:,i).*dgh1d2gh2h2xxW3W2 ...
                    + X(:,i).*d3gh1h1x2dgh2W3W2 + X_x(:,i).*d2gh1h1x2dgh2W3W2 + X(:,i).*d2gh1h1xxdgh2W3W2 + X_xx(:,i).*dgh1dgh2W3W2;
            du_yy = X(:,i).*dgh1d3gh2h2y2W3W2 ...
                    + X(:,i).*d2gh1h1yh2yd2gh2W32W2 + X_y(:,i).*dgh1h2yd2gh2W32W2 ...
                    + X(:,i).*dgh1d2gh2h2yyW3W2 ...
                    + X(:,i).*d3gh1h1y2dgh2W3W2 + X_y(:,i).*d2gh1h1y2dgh2W3W2 + X(:,i).*d2gh1h1yydgh2W3W2 + X_yy(:,i).*dgh1dgh2W3W2;
            du_zz = X(:,i).*dgh1d3gh2h2z2W3W2 ...
                    + X(:,i).*d2gh1h1zh2zd2gh2W32W2 + X_z(:,i).*dgh1h2zd2gh2W32W2 ...
                    + X(:,i).*dgh1d2gh2h2zzW3W2 ...
                    + X(:,i).*d3gh1h1z2dgh2W3W2 + X_z(:,i).*d2gh1h1z2dgh2W3W2 + X(:,i).*d2gh1h1zzdgh2W3W2 + X_zz(:,i).*dgh1dgh2W3W2;
            
            dU  = du.*(x-x.^2).*(y-y.^2).*(z-z.^2);
            dU_xx  = du_xx.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_x.*(1-2*x).*(y-y.^2).*(z-z.^2) + du.*(-2).*(y-y.^2).*(z-z.^2);
            dU_yy  = du_yy.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_y.*(x-x.^2).*(1-2*y).*(z-z.^2) + du.*(x-x.^2).*(-2).*(z-z.^2);
            dU_zz  = du_zz.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_z.*(x-x.^2).*(y-y.^2).*(1-2*z) + du.*(x-x.^2).*(y-y.^2).*(-2);
            
            J(:, i:n1:sw(1,2)) = dU_xx + dU_yy + dU_zz + lambda*exp(U).*dU;
        end

        % Bias
        du = dgh1dgh2W3W2;
        du_x = dgh1d2gh2h2xW3W2 ...
               + d2gh1h1xdgh2W3W2;
        du_y = dgh1d2gh2h2yW3W2 ...
               + d2gh1h1ydgh2W3W2;
        du_z = dgh1d2gh2h2zW3W2 ...
               + d2gh1h1zdgh2W3W2;
        du_xx = dgh1d3gh2h2x2W3W2 ...
                + d2gh1h1xh2xd2gh2W32W2 ...
                + dgh1d2gh2h2xxW3W2 ...
                + d3gh1h1x2dgh2W3W2 + d2gh1h1xxdgh2W3W2;
        du_yy = dgh1d3gh2h2y2W3W2 ...
                + d2gh1h1yh2yd2gh2W32W2 ...
                + dgh1d2gh2h2yyW3W2 ...
                + d3gh1h1y2dgh2W3W2 + d2gh1h1yydgh2W3W2;
        du_zz = dgh1d3gh2h2z2W3W2 ...
                + d2gh1h1zh2zd2gh2W32W2 ...
                + dgh1d2gh2h2zzW3W2 ...
                + d3gh1h1z2dgh2W3W2 + d2gh1h1zzdgh2W3W2;
        
        dU  = du.*(x-x.^2).*(y-y.^2).*(z-z.^2);
        dU_xx  = du_xx.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_x.*(1-2*x).*(y-y.^2).*(z-z.^2) + du.*(-2).*(y-y.^2).*(z-z.^2);
        dU_yy  = du_yy.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_y.*(x-x.^2).*(1-2*y).*(z-z.^2) + du.*(x-x.^2).*(-2).*(z-z.^2);
        dU_zz  = du_zz.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_z.*(x-x.^2).*(y-y.^2).*(1-2*z) + du.*(x-x.^2).*(y-y.^2).*(-2);
        
        J(:, sw(2,1):sw(2,2)) = dU_xx + dU_yy + dU_zz + lambda*exp(U).*dU;

        %% First Hidden Layer --> Second Hidden Layer

        % Weight
        n1 = size(W2,1);
        for i = 1:n1
            du = H1(:,i).*dgh2W3;
            du_x = H1(:,i).*d2gh2h2xW3 + H1_x(:,i).*dgh2W3;
            du_y = H1(:,i).*d2gh2h2yW3 + H1_y(:,i).*dgh2W3;
            du_z = H1(:,i).*d2gh2h2zW3 + H1_z(:,i).*dgh2W3;
            du_xx = H1(:,i).*d3gh2h2x2W3 + H1_x(:,i).*h2xd2gh2W32 + H1(:,i).*d2gh2h2xxW3 + H1_xx(:,i).*dgh2W3;
            du_yy = H1(:,i).*d3gh2h2y2W3 + H1_y(:,i).*h2yd2gh2W32 + H1(:,i).*d2gh2h2yyW3 + H1_yy(:,i).*dgh2W3;
            du_zz = H1(:,i).*d3gh2h2z2W3 + H1_z(:,i).*h2zd2gh2W32 + H1(:,i).*d2gh2h2zzW3 + H1_zz(:,i).*dgh2W3;
            
            dU  = du.*(x-x.^2).*(y-y.^2).*(z-z.^2);
            dU_xx  = du_xx.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_x.*(1-2*x).*(y-y.^2).*(z-z.^2) + du.*(-2).*(y-y.^2).*(z-z.^2);
            dU_yy  = du_yy.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_y.*(x-x.^2).*(1-2*y).*(z-z.^2) + du.*(x-x.^2).*(-2).*(z-z.^2);
            dU_zz  = du_zz.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_z.*(x-x.^2).*(y-y.^2).*(1-2*z) + du.*(x-x.^2).*(y-y.^2).*(-2);
            
            J(:, sw(2,2)+i:n1:sw(3,2)) = dU_xx + dU_yy + dU_zz + lambda*exp(U).*dU;
        end

        % Bias
        du = dgh2W3;
        du_x = d2gh2h2xW3;
        du_y = d2gh2h2yW3;
        du_z = d2gh2h2zW3;
        du_xx = d3gh2h2x2W3 + d2gh2h2xxW3;
        du_yy = d3gh2h2y2W3 + d2gh2h2yyW3;
        du_zz = d3gh2h2z2W3 + d2gh2h2zzW3;
        
        dU  = du.*(x-x.^2).*(y-y.^2).*(z-z.^2);
        dU_xx  = du_xx.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_x.*(1-2*x).*(y-y.^2).*(z-z.^2) + du.*(-2).*(y-y.^2).*(z-z.^2);
        dU_yy  = du_yy.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_y.*(x-x.^2).*(1-2*y).*(z-z.^2) + du.*(x-x.^2).*(-2).*(z-z.^2);
        dU_zz  = du_zz.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_z.*(x-x.^2).*(y-y.^2).*(1-2*z) + du.*(x-x.^2).*(y-y.^2).*(-2);
        
        J(:, sw(4,1):sw(4,2)) = dU_xx + dU_yy + dU_zz + lambda*exp(U).*dU;

        %% Second Hidden Layer --> Output

        % Weight
        du = H2;
        du_x = H2_x;
        du_y = H2_y;
        du_z = H2_z;
        du_xx = H2_xx;
        du_yy = H2_yy;
        du_zz = H2_zz;
        
        dU  = du.*(x-x.^2).*(y-y.^2).*(z-z.^2);
        dU_xx  = du_xx.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_x.*(1-2*x).*(y-y.^2).*(z-z.^2) + du.*(-2).*(y-y.^2).*(z-z.^2);
        dU_yy  = du_yy.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_y.*(x-x.^2).*(1-2*y).*(z-z.^2) + du.*(x-x.^2).*(-2).*(z-z.^2);
        dU_zz  = du_zz.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_z.*(x-x.^2).*(y-y.^2).*(1-2*z) + du.*(x-x.^2).*(y-y.^2).*(-2);
        
        J(:, sw(5,1):sw(5,2)) = dU_xx + dU_yy + dU_zz + lambda*exp(U).*dU;

        % Bias
        du = ones(size(U));
        du_x = zeros(size(U));
        du_y = zeros(size(U));
        du_z = zeros(size(U));
        du_xx = zeros(size(U));
        du_yy = zeros(size(U));
        du_zz = zeros(size(U));
        
        dU  = du.*(x-x.^2).*(y-y.^2).*(z-z.^2);
        dU_xx  = du_xx.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_x.*(1-2*x).*(y-y.^2).*(z-z.^2) + du.*(-2).*(y-y.^2).*(z-z.^2);
        dU_yy  = du_yy.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_y.*(x-x.^2).*(1-2*y).*(z-z.^2) + du.*(x-x.^2).*(-2).*(z-z.^2);
        dU_zz  = du_zz.*(x-x.^2).*(y-y.^2).*(z-z.^2) + 2*du_z.*(x-x.^2).*(y-y.^2).*(1-2*z) + du.*(x-x.^2).*(y-y.^2).*(-2);
        
        J(:, sw(6,1):sw(6,2)) = dU_xx + dU_yy + dU_zz + lambda*exp(U).*dU;

        %%
        G = J;
    end
end