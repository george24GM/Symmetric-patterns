function EW = WW_estimator(X, d, G, Omega, V)
% WW_estimator: compute E[W_i W_j] using group contrasts
%
% INPUT:
%   X     : time series
%   d     : embedding dimension
%   G     : cell array of groups
%   Omega : HAC covariance matrix (Omega_hat_n)
%   V     : contrast vectors (M x (M-m)), from groupVectors()
%
% OUTPUT:
%   EW : estimated covariance matrix of W

T = length(X);
n = T - d + 1;
M = factorial(d);

% Step 1: empirical pattern frequencies
all_perms = perms(1:d);
pattern_ids = zeros(n,1);
for t = 1:n
    [~, pat] = sort(X(t:t+d-1));
    [~, loc] = ismember(pat', all_perms, 'rows');
    pattern_ids(t) = loc;
end
counts = histcounts(pattern_ids, 0.5:1:(M+0.5));
p_hat = counts / n;

% Step 2: group probabilities
pG = zeros(1,length(G));
for g = 1:length(G)
    idx = G{g};
    pG(g) = mean(p_hat(idx));
end

% Step 3: scale V columns by 1/sqrt(pG)
V_scaled = V; 
col = 1;
for g = 1:length(G)
    di = length(G{g});
    for k = 1:(di-1)
        V_scaled(:,col) = V_scaled(:,col) / sqrt(pG(g));
        col = col + 1;
    end
end

% Step 4: compute E[W W^T]
EW = V_scaled' * Omega * V_scaled;

end
