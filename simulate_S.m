function Svals = simulate_S(X, d, G, Omega, V, Nsim)
% simulate_S: Simulate draws from S_t(p) under the null
%
% INPUT:
%   X     : time series
%   d     : embedding dimension
%   G     : cell array of groups
%   Omega : Omega_hat_n
%   V     : contrast vectors (M x (M-m))
%   Nsim  : number of simulations
%
% OUTPUT:
%   Svals : vector of simulated values of S_t(p)

T = length(X);
n = T - d + 1;
M = factorial(d);

% --- Step 1: empirical frequencies
all_perms = perms(1:d);
pattern_ids = zeros(n,1);
for t = 1:n
    [~, pat] = sort(X(t:t+d-1));
    [~, loc] = ismember(pat, all_perms, 'rows');
    pattern_ids(t) = loc;
end
counts = histcounts(pattern_ids, 0.5:1:(M+0.5));
p_hat = counts / n;

% --- Step 2: group probabilities
pG = zeros(1,length(G));
for g = 1:length(G)
    idx = G{g};
    pG(g) = mean(p_hat(idx));
end
pG_expanded = [];
for g = 1:length(G)
    di = length(G{g});
    pG_expanded = [pG_expanded repmat(pG(g),1,di-1)];
end

% --- Step 3: scaled contrasts (same as WW_estimator)


%EXACT
% theta=0.5;
% % Compute rho_nabla(1)
% rho_diff1 = 0.5 * (theta - 1)^2 / (-theta + theta^2 + 1);
% 
% % Group probabilities
% p1 = (1/pi) * acos(rho_diff1);   % group G1
% p2 = 1 - p1;                     % group G2
% pG_exact = [ p1,p2];
% 
% % Scale V using exact p(G)
% V_scaled = V;
% col = 1;
% for g = 1:length(G)
%     di = length(G{g});
%     for k = 1:(di-1)
%         V_scaled(:,col) = V_scaled(:,col) / sqrt(pG_exact(g));
%         col = col + 1;
%     end
% end

V_scaled = V;
col = 1;
for g = 1:length(G)
    di = length(G{g});
    for k = 1:(di-1)
        V_scaled(:,col) = V_scaled(:,col) / sqrt(pG(g));
        col = col + 1;
    end
end
disp(V_scaled)
% --- Step 4: covariance matrix of W
Sigma = V_scaled' * Omega * V_scaled;
Sigma=round(Sigma,3);
%disp(Sigma)
t = size(Sigma,1);

% --- Step 5: simulate Gaussian vectors W
W = mvnrnd(zeros(t,1), Sigma, Nsim);

% --- Step 6: compute S_t(p)
Svals = zeros(Nsim,1);
for r = 1:Nsim
    Svals(r) = -sum(pG_expanded .* (W(r,:).^2 - 1));
end
val = extra_estimator(X, d, G);
Svals=Svals+val;

end
