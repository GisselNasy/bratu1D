% Define the Output Function
function stop = outfun(w, optimValues, state, x, y, z, nn, sw)
    global mse_history;
    
    % Compute SSE at the current iteration
    MSE = mean(optimValues.fval.^2);
    
    % Store it in the global variable
    mse_history = [mse_history; MSE];
    
    stop = false;  % Continue iterations
end