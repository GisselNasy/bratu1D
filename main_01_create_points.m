clc
clear
close all

% Trial
tr = 1;


%% Data

% Collocation Points
n = 100;
X = (0:1/n:1)';

writematrix(X, "X_tr" + tr + ".csv", 'Delimiter', ';');

figure
plot(X)