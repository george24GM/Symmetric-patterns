%% Simulation study for ordinal-pattern symmetry tests (Settings A–D)
%
% This script performs a Monte Carlo simulation study for the statistic
% \hat{D}_2(\mathcal{G}) based on ordinal pattern distributions.
% It compares:
%   (i) the finite-sample distribution of n * \hat{D}_2(\mathcal{G}), and
%   (ii) its asymptotic null distribution S_t,
% obtained from the corresponding limiting quadratic form.
%
% The script is designed to reproduce and illustrate the behavior of the test
% under both the null hypothesis (symmetry within groups of ordinal patterns)
% and alternatives, for different data-generating processes and innovation
% distributions.
%
% -------------------------------------------------------------------------
% MAIN FEATURES
% -------------------------------------------------------------------------
% - Generates N independent time series of length n
% - Supports AR(1), MA(1), and nonlinear data-generating processes
% - Allows for Gaussian and non-Gaussian innovations
% - Optional static monotone marginal transformations (preserving ordinal patterns)
% - Computes:
%     * \hat{D}_2(\mathcal{G}) for each replication
%     * empirical distribution of n * \hat{D}_2(\mathcal{G})
%     * simulated asymptotic null distribution S_t
% - Produces diagnostic plots comparing empirical and asymptotic behavior
%
% -------------------------------------------------------------------------
% ORDINAL PATTERN CONVENTION
% -------------------------------------------------------------------------
% Ordinal patterns are indexed according to the following convention.
% For d = 3:
%   1 -> [3 2 1]
%   2 -> [3 1 2]
%   3 -> [2 3 1]
%   4 -> [2 1 3]
%   5 -> [1 3 2]
%   6 -> [1 2 3]
%
% This convention is used consistently throughout the script and helper
% functions.
%
% -------------------------------------------------------------------------
% REQUIRED FUNCTIONS
% -------------------------------------------------------------------------
% The following helper functions must be available on the MATLAB path:
%   - D2_statistic
%   - omega_hat
%   - eigVectors
%   - simulate_S
%   - ordinal_patterns
%   - g_transform   (optional, for marginal transformations)
%
% -------------------------------------------------------------------------
% USAGE
% -------------------------------------------------------------------------
% 1. Set the parameters in the "Parameters" section (N, n, d, G, DGP, etc.).
% 2. Select the desired data-generating process and innovation distribution.
% 3. Run the script.
%
% The script produces:
%   - empirical power estimates
%   - histograms and KDEs for finite-sample and asymptotic distributions
%   - diagnostic plots for \hat{D}_2(\mathcal{G}) under different scalings
%
% -------------------------------------------------------------------------
% REMARKS
% -------------------------------------------------------------------------
% - Static monotone transformations affect marginal distributions but preserve
%   ordinal patterns and rank-based statistics.
% - Under the null hypothesis, n * \hat{D}_2(\mathcal{G}) converges in
%   distribution to S_t.
% - Under alternatives, \hat{D}_2(\mathcal{G}) converges to a nonzero limit.
%
% -------------------------------------------------------------------------
% Author: Giorgio Micali
% Last update: 08-01-2026


clear; clc; rng(1); 

%% Parameters
N      = 2000;        % number of independent replications
n      =1000;        % length of each time series
d      = 3;           % embedding dimension
theta  = 0.5;         % MA(1) parameter, AR(1) parameter
param_logistc = struct('mu',100,'s',1);  % standard logistic %if we want to make the marginals non gaussian
param_pareto = struct('xm',1,'alpha',2);
param_lap     = struct('mu',1,'b',4) ;   %mu, b
param_cauchy     = struct('mu',1,'gamma',12) ;   %mu, gamma
% Partition of ordinal patterns into groups:
% Example choices:
 %G = { [1 2], [6 5 3 4] };    % under the alternative if Gaussian
 G = { [5 2 3 4], [1 6] };    % under the null if Gaussian
 %G = { [1 6], [5 3], [2 4] }; % under the nulll (another partition)


% Storage for the test statistics
Dhat_values  = zeros(N,1);   % This contains the values of n * D2_hat(G)


%% Simulate Data
% Generate N time series and compute D2_hat for each
for rep = 1:N
    eps = randn(n+1,1);   % Gaussian innovations
    %eps = lognrnd(0, 1, n+1, 1) - exp(0.5);  % zero-mean, highly skewed
    %eps = trnd(10, n+1, 1);   % Student-t with 5 d.f.
    %eps = trnd(1, n +1,1);
    %eps = chi2rnd(1, n+1, 1) - 1;  % mean zero, heavy right tail
    %eps = exprnd(1, n+1, 1) - 1;   % mean zero, skewed right
    %eps=g_transform(eps,'pareto',param_pareto);


    X(1) = randn;         % initialization

    % MA(1): X_t = eps_t + theta * eps_{t-1}
    % (commented out here for reference)
    % for j=2:n      
    %     X(j) = eps(j) + theta*eps(j-1);
    % end

    % AR(1): X_t = theta * X_{t-1} + eps_t
    for j=2:n       
        %X(j) = theta*X(j-1) + eps(j); %AR(1)
        X(j) = theta* eps(j) + eps(j+1); %MA(1)
        %X(j) =(eps(j))*(eps(j-1));  %DGP 1
    end
    
    %X = g_transform(X,'logistic',param_logistic);
    %X=g_transform(X,'pareto',param_pareto);
    %X=g_transform(X,'laplace',param_lap);
    %X=g_transform(X,'cauchy',param_cauchy);
    %X=X.^3.*cos(X);
    % Compute test statistic for this replication
    Dhat = D2_statistic(X, d, G);
    Dhat_values(rep) =  Dhat;
end


%% Simulate limiting distribution under H0
Omega_hat = omega_hat(X,d);      % estimate Omega_n from last series
V = eigVectors(G,d);             % construct Helmert-type contrasts
S_values = simulate_S(X,d,G,Omega_hat,V,30000);  % simulate from limit law


%% --- Histogram of ordinal-pattern probabilities (single time series) ---

% Use the last generated time series X
% (alternatively, regenerate a fresh one if you prefer)
X_plot = X;

% Number of ordinal patterns
num_patterns = factorial(d);

% Compute empirical ordinal-pattern probabilities
% Assumes you have a function returning pattern indices in {1,...,d!}
% e.g. Pi = ordinal_patterns(X_plot, d);
Pi = ordinal_patterns(X_plot', d);   % length n-d+1

% Empirical probabilities
p_hat = accumarray(Pi(:), 1, [num_patterns 1]);
p_hat = p_hat / sum(p_hat);
%p_hat=[0.2304461 0.1364273 0.1320264 0.1385277 0.1342268 0.2283457 ]';

% Plot histogram of probabilities
% --- Ordinal-pattern probabilities: one bar per pattern ---

num_patterns = factorial(d);

% p_hat is assumed to be a d! x 1 vector
% p_hat(i) = empirical probability of pattern i

figure(6); clf;

bar(1:num_patterns, p_hat, ...
    'FaceColor', [0.7 0.7 0.9], ...
    'EdgeColor', 'k');
hold on;

% Uniform reference line
p_unif = 1 / num_patterns;
yline(p_unif, 'r--', 'LineWidth', 2);

% ----- Pattern labels -----
% Explicit permutation labels 
% For d = 3, this matches:
% 1 -> [3 2 1], 2 -> [3 1 2], ..., 6 -> [1 2 3]
perms_d = perms(1:d);
perms_d = flipud(perms_d);   % IMPORTANT: same ordering as OP convention

pattern_labels = strings(num_patterns,1);
for i = 1:num_patterns
    pattern_labels(i) = sprintf('[%s]', num2str(perms_d(i,:)));
end

set(gca, ...
    'XTick', 1:num_patterns, ...
    'XTickLabel', pattern_labels, ...
    'FontSize', 14);

xtickangle(45);

title('$\hat p_n(\pi)$ for Exp(1) innovations', ...
      'Interpreter', 'latex', 'FontSize', 24);

legend({'$\hat p(\pi)$', 'Uniform $1/d!$'}, ...
       'Interpreter', 'latex', ...
       'FontSize', 16, ...
       'Orientation', 'horizontal');

grid on; box on;
hold off;



%% Compute critical value
        c_alpha = quantile(S_values, 0.05);

        reject_vec = (n*Dhat_values < c_alpha);
        empirical_power = mean(reject_vec);
fprintf('Power: %.4f\n', empirical_power);

% Report mean and variance of simulated limiting distribution and empirical statistic
fprintf('mean and variance of S_t (dist. under null): (%.4f , %.4f)\n', mean(S_values), var(S_values));
fprintf('mean and variance of the estimator of D2(G): (%.4f, %.4f)\n', mean(n*Dhat_values), var(n*Dhat_values));


%% --- Plot histogram with KDE overlay (n * D2_hat vs limiting distribution) ---
figure(1); clf;  
z = n*Dhat_values;
histogram(z,'Normalization','pdf','FaceColor',[0.7 0.7 0.9],'EdgeColor','none'); 
hold on;

% Kernel density of empirical n*D2_hat
[f, xi]  = ksdensity(z);
h1 = plot(xi, f, 'b-', 'LineWidth', 2);

% Kernel density of simulated limit S_t
[f2, xi2] = ksdensity(S_values);
h2 = plot(xi2, f2, 'r-', 'LineWidth', 2);

% Labels and title
%xlabel('$ n\hat{D}_2(\mathcal{G})$', 'Interpreter', 'latex', 'FontSize', 20);
ylabel('Density', 'Interpreter', 'latex', 'FontSize', 20);
title('Density of $n\hat{D}_2(\mathcal{G}) $ and $S_t+c$', ...
       'Interpreter', 'latex', 'FontSize', 25);

% Legend only for the curves

legend([h1 h2], {'Empirical KDE','Null density'}, ...
       'Interpreter','latex','FontSize',16, 'Location','northwest');


%% ---- Plot sqrt(n) * D2_hat(G) ---
% Under H0 this should follow a Gaussian distribution
figure(2); clf;  
z = Dhat_values * sqrt(n);

[f3, xi3] = ksdensity(z);
c = mean(z); v = std(z);

% Histogram + density estimate
histogram(z, 'Normalization', 'pdf', 'FaceColor', [0.7 0.7 0.9], 'EdgeColor', 'none', 'NumBins', 40); 
hold on;
plot(xi3, f3, 'b-', 'LineWidth', 2);

xlim([c - v - 0.5, c + v + 0.5]);  % axis limits

%xlabel('$ \sqrt{n}\hat{D}_2(\mathcal{G})$', 'Interpreter', 'latex', 'FontSize', 20);
ylabel('Density', 'Interpreter', 'latex', 'FontSize', 20);
title('$\sqrt{n}\hat{D}_2(\mathcal{G})$', 'Interpreter', 'latex', 'FontSize', 25);

grid on; box on; set(gca, 'FontSize', 16);
hold off;


%% ---- Plot D2_hat(G) itself ---
% Under H0 it should look like a Dirac delta centered at 0
% Under H1 it should converge to a finite negative value (shifted Dirac)
figure(3); clf;  
z = Dhat_values ;

[f4, xi4] = ksdensity(z);
c = mean(z); v = std(z);

% Histogram + density
histogram(z, 'Normalization', 'pdf', 'FaceColor', [0.7 0.7 0.9], 'EdgeColor', 'none', 'NumBins', 40); 
hold on;
plot(xi4, f4, 'b-', 'LineWidth', 2);

xlim([c - v - 0.5, c + v + 0.5]);

xlabel('$ \hat{D}_2(\mathcal{G})$', 'Interpreter', 'latex', 'FontSize', 25);
ylabel('Density', 'Interpreter', 'latex', 'FontSize', 20);
title('$\hat{D}_2(\mathcal{G})$', 'Interpreter', 'latex', 'FontSize', 22);

grid on; box on; set(gca, 'FontSize', 16);
hold off;
%% --- Plot single histograms (n * D2_hat vs limiting distribution) ---
figure(4); clf;  
z = n*Dhat_values;
histogram(z,'Normalization','pdf','FaceColor',[0.7 0.7 0.9],'EdgeColor','none'); 
hold on;
xlim([-3,1.1])
% Kernel density of empirical n*D2_hat
[f4, xi4]  = ksdensity(z);
h4 = plot(xi4, f4, 'b-', 'LineWidth', 2);
% Labels and title
xlabel('$ n\hat{D}_2(\mathcal{G})$', 'Interpreter', 'latex', 'FontSize', 25);
ylabel('Density', 'Interpreter', 'latex', 'FontSize', 20);
title('Test Statistics ', ...
       'Interpreter', 'latex', 'FontSize', 25);


%% --- Plot single histograms (S_t) ---
figure(5); clf;
% Kernel density of simulated limit S_t
histogram(S_values,'Normalization','pdf','FaceColor',[0.7 0.7 0.9],'EdgeColor','none'); 
hold on;
xlim([-3,1.1])
[f5, xi5] = ksdensity(S_values);
h5 = plot(xi5, f5, 'r-', 'LineWidth', 2);

% Labels and title
xlabel('$S_t+c $', 'Interpreter', 'latex', 'FontSize', 25);
ylabel('Density', 'Interpreter', 'latex', 'FontSize', 20);
title('Asymptotic density under $\mathcal{H}_0$', ...
       'Interpreter', 'latex', 'FontSize', 25);

% Legend only for the curves



function Pi = ordinal_patterns(X, d)
    n = length(X);
    Pi = zeros(n-d+1,1);

    % All permutations in lexicographic order
    perms_d = perms(1:d);
    perms_d = flipud(perms_d);  % to match common OP conventions

    for t = 1:(n-d+1)
        [~, ord] = sort(X(t:t+d-1), 'descend');  % or 'ascend'
        [~, Pi(t)] = ismember(ord', perms_d, 'rows');
    end
end
