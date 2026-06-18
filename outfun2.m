% Define the Output Function
function stop = outfun2(w, optimValues, state, x, t, nn, sw)
    global mse_history;
    
    % Compute SSE at the current iteration
    MSE = optimValues.fval;
    
    % Store it in the global variable
    mse_history = [mse_history; MSE];
    
    stop = false;  % Continue iterations
end