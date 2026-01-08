%% Testing for Data Generating Process
clear; clc; rng(1);

%% ---------------- Parameters --------------------------------
N       = 1000;          % number of replications (1000 later)
n       = 1000;         % sample length
d       = 3;            % embedding dimension
thetaX  = 0.5;          % AR(1) parameter for X
thetaY  = 0.8;          % AR(1) parameter for Y
G       = { [5 2 3 1], [4 6] };   % partition (time-reversal classes)
alpha   = 0.05;

%% ---------------- Storage -----------------------------------
D2_X   = zeros(N,1);
D2_Y   = zeros(N,1);
T_n    = zeros(N,1);

%% ---------------- Simulation loop ----------------------------
for rep = 1:N

    %% ----- Generate X_t (choose one DGP) -----
    epsX = randn(n+1,1);
    X = zeros(n,1); X(1) = randn;
    for t = 2:n
       X(t) =0.5*epsX(t)+epsX(t-1);              %DGP 1
       %X(t)=0.5*X(t-1)+0.8*epsX(t);              %DGP 2
       %X(t) = 0.5*abs(X(t-1))^(0.8)+epsX(t-1);   %DGP 3
       %X(t) = sqrt(1+0.8*(X(t-1))^2)*epsX(t);    %DPG 4
    end

    %% ----- Generate Y_t (different DGP) -----
    epsY = randn(n+1,1);
    Y = zeros(n,1); Y(1) = randn;
    for t = 2:n
      %Y(t) = thetaY * epsY(t) + epsY(t-1);      %DGP 1
      %Y(t)=0.5*Y(t-1)+0.8*epsY(t);              %DGP 2
      Y(t) = 0.8*abs(Y(t-1))^(0.8)+epsY(t-1);   %DGP 3
      %Y(t) = sqrt(1+0.5*(Y(t-1))^2)*epsY(t);    %DPG 4
    end

    %% ----- Compute D2 statistics -----
    D2_X(rep) = D2_statistic(X, d, G);
    D2_Y(rep) = D2_statistic(Y, d, G);

    %% ----- Estimate long-run variances ------------------------
    % build embedding of order d for h1 estimation
    %X_emb = buffer(X, d, d-1, 'nodelay')';
    %Y_emb = buffer(Y, d, d-1, 'nodelay')';
    h1_X  = estimate_h1(X, G);
    h1_Y  = estimate_h1(Y, G);

    sigma2_X = long_run_variance(h1_X);
    sigma2_Y = long_run_variance(h1_Y);

    %% ----- Studentized statistic ------------------------------
    % T_n(rep) = sqrt(n) * (D2_X(rep) - D2_Y(rep)) ...
    %            / (2 * sqrt(sigma2_X + sigma2_Y));
     T_n(rep) = (D2_X(rep) - D2_Y(rep));
               
    

end
T_n = (sqrt(n)/((2 * sqrt(sigma2_X + sigma2_Y))))*T_n;
%% ---------------- Inference ---------------------------------
reject_vec = abs(T_n) > norminv(1 - alpha/2);
empirical_power = mean(reject_vec);

fprintf('\nEmpirical rejection rate (power) = %.4f\n', empirical_power);
fprintf('Mean(D2_X) = %.4g   Mean(D2_Y) = %.4g\n', mean(D2_X), mean(D2_Y));

%% ---------------- Plot: empirical vs. normal density ----------
figure(1); clf;

% Histogram of simulated T_n values
histogram(T_n, 'Normalization','pdf', ...
    'FaceColor',[0.7 0.7 0.9], 'EdgeColor','none');
hold on;

% Theoretical standard normal density
xgrid = linspace(min(T_n)-1, max(T_n)+1, 400);
plot(xgrid, normpdf(xgrid,0,1), 'k-', 'LineWidth', 2);

% Two-sided critical lines
crit = norminv(1 - alpha/2);
xline(-crit, 'r--', 'LineWidth', 2);
xline( crit, 'r--', 'LineWidth', 2);

% Labels and style
xlabel('$T_n$', 'Interpreter','latex','FontSize',22);
ylabel('Density', 'Interpreter','latex','FontSize',20);
title(sprintf('Studentized two-sample test, power = %.3f', empirical_power), ...
      'Interpreter','latex','FontSize',20);
legend({'Empirical $T_n$', '$\mathcal{N}(0,1)$', 'Critical values'}, ...
       'Interpreter','latex','FontSize',14,'Location','northwest');
grid on; box on;


%% ---------  long-run variance (Bartlett kernel) -------
function sigma2_hat = long_run_variance(h1_values)
    n = numel(h1_values);
    if nargin<2, bn=floor(log(n)); end
    h1_tilde = h1_values - mean(h1_values);
    gamma_hat = zeros(bn+1,1);
    for k = 0:bn
        gamma_hat(k+1) = (1/n) * sum(h1_tilde(1:n-k) .* h1_tilde(1+k:n));
    end
    kappa = 1 - (1:bn)'/bn;  % Bartlett weights
    sigma2_hat = gamma_hat(1) + 2 * sum(kappa .* gamma_hat(2:end));
end

%% --------- estimate h1(X_i) --------------------------
function h1_values = estimate_h1(X, G)
    % X is a vector (time series)
    n = numel(X);
    d = 3;
    m = n - d + 1;              % number of ordinal patterns
    h1_values = zeros(m,1);

    % Compute ordinal patterns of all sliding windows
    patterns = zeros(m,1);
    for t = 1:m
        [~,~,perm_idx] = unique(X(t:t+d-1), 'sorted');
        patterns(t) = pattern_id(perm_idx);
    end

    % Map each pattern to its group
    pattern_group = zeros(1,factorial(d));
    for g = 1:numel(G)
        pattern_group(G{g}) = g;
    end

    % Compute h1(X_t) using the local pattern sequence
    for i = 1:m
        gi = pattern_group(patterns(i));
        same_pattern = (patterns == patterns(i));
        same_group   = (pattern_group(patterns)' == gi);
        h_vals = (1/numel(G{gi})) * same_group - same_pattern;
        h1_values(i) = mean(h_vals);
    end
end


%% --------- encode permutation to numeric ID ----------
function id = pattern_id(perm)
    d = numel(perm);
    id = 1;
    for k = 1:d
        smaller = sum(perm(k) > perm(k+1:end));
        id = id + smaller * factorial(d-k);
    end
end
