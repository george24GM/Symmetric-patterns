function val = extra_estimator(X, d, G)
% extra_estimator: compute the expression in user formula
%
% INPUT:
%   X : time series
%   d : embedding dimension
%   G : cell array of groups (indices)
%
% OUTPUT:
%   val : value of the estimator

T = length(X);
n = T - d + 1;
M = factorial(d);

% Step 1: compute ordinal pattern indices
all_perms = perms(1:d);
pattern_ids = zeros(n,1);
for t = 1:n
    [~, pat] = sort(X(t:t+d-1));
    [~, loc] = ismember(pat , all_perms, 'rows');
    pattern_ids(t) = loc;
end

% Step 2: first term (group contribution)
term1 = 0;
for g = 1:length(G)
    idx = G{g};
    group_count = sum(ismember(pattern_ids, idx));
    term1 = term1 + (1/length(idx)) * group_count;
end
term1 = term1 / n;

% Step 3: second term (pairwise coincidences)
count_pairs = 0;
for i = 1:n-1
    for j = i+1:n
        if pattern_ids(i) == pattern_ids(j)
            count_pairs = count_pairs + 1;
        end
    end
end

term2 =  - 1/(n*(n-1)) * (2 * count_pairs); 
% factor 2 because sum is over k1 != k2, not k1<k2

% Final result
val = term1 + term2;

end
