%% Simulation of n * D2_hat(G) for MA(1) process
%clear; clc; rng(1);  % fix seed for reproducibility


% Convention for Patterns enumeration: For instance, for length 3:
% 1->[3     2     1]
% 2->[3     1     2]
% 3->[2     3     1]
% 4->[2     1     3]
% 5->[1     3     2]
% 6->[1     2     3]


% Parameters
N      = 1000;        % number of independent replications
n      = 4000;        % length of time series
d      = 3;           % embedding dimension
theta  = 0.5;         % MA(1) parameter
G      = { [1 2], [6 5,3 4] };  % under the alternative for Gaussian
%G = { [5,2,3,4], [1,6] };      % under the hypothesis if Gaussian process


stats  = zeros(N,1);   % This contains the values of n* D_2

% Generate N time series, each being a MA, and then compute D_2
for rep = 1:N
    eps = randn(n+1,1);            
    X(1)=randn;
    for j=2:n
        X(j)= eps(j)+theta*eps(j-1);
    end
    % --- Compute test statistic ---
    Dhat = D2_statistic(X, d, G);
    stats(rep) = n* Dhat;
end

%% --- Plot histogram with KDE overlay ---
% figure;
% histogram(stats, 'Normalization', 'pdf', 'FaceColor', [0.7 0.7 0.9], ...
%           'EdgeColor', 'none'); 
% %set(gca, 'XLim', [-1, 1]);  % same as xlim([-1,1])
% fprintf('mean and variance %.4f %.4f\n', mean(stats), var(stats));
% hold on;
% 
% % Kernel density estimate
% [f, xi] = ksdensity(stats);
% plot(xi, f, 'b-', 'LineWidth', 2);
% % Labels (LaTeX)
% xlabel('$ \hat{D}_2(\mathcal{G})$', 'Interpreter', 'latex', 'FontSize', 20);
% ylabel('Density', 'Interpreter', 'latex', 'FontSize', 20);
% title('$\hat{D}_2(\mathcal{G}) $ convegence ', ...
%        'Interpreter', 'latex', 'FontSize', 25);
% %legend
% 
% %set(gca, 'FontSize', 12);  
% box on; grid on;

%% --- Plot histogram with KDE overlay ---
histogram(stats,'Normalization','pdf','FaceColor',[0.7 0.7 0.9],'EdgeColor','none'); 
hold on;

% Kernel density estimates
[f, xi]  = ksdensity(stats);
h1 = plot(xi, f, 'b-.', 'LineWidth', 2);   % blue dash-dot

[f2, xi2] = ksdensity(Svals);             % example second dataset
h2 = plot(xi2, f2, 'r-', 'LineWidth', 2);  % red solid

% Labels (LaTeX)
xlabel('$ n\hat{D}_2(\mathcal{G})$', 'Interpreter', 'latex', 'FontSize', 20);
ylabel('Density', 'Interpreter', 'latex', 'FontSize', 20);
title('$n\hat{D}_2(\mathcal{G}) $ and density under $\mathcal{H}_0$', ...
       'Interpreter', 'latex', 'FontSize', 25);

% Legend (only curves)
legend([h1 h2], {'Empirical KDE','Null density'}, 'Interpreter','latex','FontSize',16);

