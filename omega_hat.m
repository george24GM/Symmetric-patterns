function Omega = omega_hat(X, d)
% omega_hat: Bartlett HAC estimator of Omega_n
% 
% INPUT:
%   X : time series (vector length T)
%   d : embedding dimension
%
% OUTPUT:
%   Omega : (d! x d!) HAC covariance matrix

T = length(X);
n = T - d + 1;
M = factorial(d);
gamma_n = sqrt(n);

% Step 1: compute ordinal pattern indices
all_perms = perms(1:d);   % enumeration (descending lexicographic)
pattern_ids = zeros(n,1);
for t = 1:n
    [~, pat] = sort(X(t:t+d-1));
    for k = 1:M
        if isequal(pat, all_perms(k,:))
            pattern_ids(t) = k;
            break;
        end
    end
end


% Step 2: construct R_{n,t} = Y_t / sqrt(n)
R = zeros(M, n);
for t = 1:n
    e = zeros(M,1);
    e(pattern_ids(t)) = 1;
    R(:,t) = e / sqrt(n);
end

% Step 3: compute Omega using Bartlett kernel
Omega = zeros(M);
for s = 1:n
    for t = 1:n
        lag = (t-s)/gamma_n;
        w = max(0, 1 - abs(lag));   % Bartlett kernel
        Omega = Omega + R(:,s) * R(:,t)' * w;
    end
end
end
