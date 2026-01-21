function [reject, p_value, Dhat] = test_reversibility(X, d, alpha)
%TEST_REVERSIBILITY Perform symmetry/reversibility test based on D2_hat(G)
%
%   [reject, p_value, Dhat] = TEST_REVERSIBILITY(X, d, alpha)
%
%   INPUT:
%       X      - input time series (vector)
%       d      - embedding dimension (e.g. 3)
%       alpha  - significance level (default 0.05)
%
%   OUTPUT:
%       reject - 1 if H0 rejected (irreversibility detected)
%       p_value - Monte Carlo p-value
%       Dhat   - observed statistic D2_hat(G)

    if nargin < 3, alpha = 0.05; end

    % Partition for reversibility test (d=3)
    if d == 3
        G = { [1 6], [2 4], [3 5] };
    else
        error('Partition not implemented for d ≠ 3');
    end

    % Step 1: compute observed D2_hat(G)
    Dhat = D2_statistic(X, d, G);

    % Step 2: estimate long-run covariance
    Omega_hat = omega_hat(X, d);

    % Step 3: eigenvectors
    V = eigVectors(G, d);

    % Step 4: simulate null distribution
    nSim = 10000;
    S_values = simulate_S(X, d, G, Omega_hat, V, nSim);

    % Step 5: critical value (alpha-quantile)
    c_alpha = quantile(S_values, alpha);

    % Step 6: test decision (reject if statistic is too small)
    n = length(X);
    reject = (n * Dhat < c_alpha);


    % Step 7: Monte Carlo p-value (left tail)
    p_value = mean(S_values <= n * Dhat);
end
