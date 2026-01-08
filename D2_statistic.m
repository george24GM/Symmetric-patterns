function Dhat = D2_statistic(X, d, G)
% Compute test statistic \hat{D}_2(G) for time series X
%
% INPUT:
%   X : time series (vector of length T)
%   d : embedding dimension
%   G : cell array of groups of permutations (each group = array of permutations)
%
% OUTPUT:
%   Dhat : value of \hat{D}_2(G)

T = length(X);
n = T - d + 1; % number of ordinal patterns

% --- Step 1: compute all ordinal patterns
patterns = zeros(n, d);
for t = 1:n
    [~, pat] = sort(X(t:t+d-1));  % permutation pattern
    patterns(t,:) = pat;
end

% Encode patterns as integers (1..d!)
all_perms = perms(1:d);
d_factorial = factorial(d);
pattern_ids = zeros(n,1);

for t = 1:n
    for k = 1:d_factorial
        if isequal(patterns(t,:), all_perms(k,:))
            pattern_ids(t) = k;
            break;
        end
    end
end

% --- Step 2: empirical frequencies p_hat_n
counts = histcounts(pattern_ids, 0.5:1:(d_factorial+0.5));
p_hat_n = counts / n;

% --- Step 3: symmetrized frequencies p_hat_G
p_hat_G = zeros(1, d_factorial);
for k = 1:d_factorial
    % find group G that contains permutation k
    for g = 1:length(G)
        if ismember(k, G{g})
            % average over group
            p_hat_G(k) = mean(p_hat_n(G{g}));
            break;
        end
    end
end

% --- Step 4: compute S_n^d (symbolic correlation integral)
Sn_d = 0;
for j = 1:n-1
    for k = j+1:n
        if pattern_ids(j) == pattern_ids(k)
            Sn_d = Sn_d + 1;
        end
    end
end
Sn_d = 2 * Sn_d / (n * (n-1));

% --- Step 5: compute \hat{D}_2(G)
Dhat = sum(p_hat_G.^2) - Sn_d;
end
