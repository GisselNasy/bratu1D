function [U, U_x, U_xx, h1, H1, h2, H2, h1_x, H1_x, h2_x, H2_x, h1_xx, H1_xx, h2_xx, H2_xx, W1, B1, W2, B2, W3, B3] = NN2(w, x, nn_elm, sw_nn_elm)

% function [U, h1, H1, h2, H2, W1, B1, W2, B2, W3, B3] = NN(w, x, nn, sw)
    % weights and biasses
    W1 = reshape(w(sw_nn_elm(1,1):sw_nn_elm(1,2)), nn_elm(1), nn_elm(2));
    B1 = reshape(w(sw_nn_elm(2,1):sw_nn_elm(2,2)), 1, nn_elm(2));
    W2 = reshape(w(sw_nn_elm(3,1):sw_nn_elm(3,2)), nn_elm(2)+1, nn_elm(3));
    B2 = reshape(w(sw_nn_elm(4,1):sw_nn_elm(4,2)), 1, nn_elm(3));
    W3 = reshape(w(sw_nn_elm(5,1):sw_nn_elm(5,2)), nn_elm(3), nn_elm(4));
    B3 = w(sw_nn_elm(6,1):sw_nn_elm(6,2));
    
    % u
    X = [x];
    h1 = X*W1 + B1;
    H1 = g(h1);

    H1_aug = [x H1];
    h2 = H1_aug*W2 + B2;
    H2 = g(h2);
    u  = H2*W3 + B3;

    % u_x
    X_x  = [ones(size(x))];
    h1_x = X_x*W1;
    H1_x = dg(h1).*h1_x;

    H1_x_aug = [ones(size(x)) H1_x];
    h2_x = H1_x_aug*W2;
    H2_x = dg(h2).*h2_x;
    u_x  = H2_x*W3;

    % u_xx
    X_xx  = [zeros(size(x))];
    h1_xx = X_xx*W1;
    H1_xx = d2g(h1).*(h1_x.^2) + dg(h1).*h1_xx;
    
    H1_xx_aug = [zeros(size(x)) H1_xx];
    h2_xx = H1_xx_aug*W2;
    H2_xx = d2g(h2).*(h2_x.^2) + dg(h2).*h2_xx;
    u_xx  = H2_xx*W3;

    % Initial and Boundary Conditions
    U  = u.*(x-x.^2);
    
    U_x  = u_x.*(x-x.^2) + u.*(1-2*x); 
    U_xx  = u_xx.*(x-x.^2) + 2*u_x.*(1-2*x) + u.*(-2);
end