function V = eigVectors(G,d)
% Construct orthonormal Helmert-type vectors for partition G
%
% INPUT:
%   G : cell array of groups, each group is a vector of indices
%   d : embedding dimension (so M = d!)
%
% OUTPUT:
%   V : (M x (M - length(G))) matrix of orthonormal vectors

M = factorial(d);
m = length(G);
V = zeros(M, M - m);
col = 1;

for g = 1:m
    idx = G{g};
    di = length(idx);
    
    % generate Helmert contrasts inside this group
    for k = 1:(di-1)
        u = zeros(1,M);
        u(idx(1:k)) = 1;
        u(idx(k+1)) = -k;
        u = u / sqrt(k*(k+1));   % normalize
        V(:,col) = u';
        col = col + 1;
    end
end
end
