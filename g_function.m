function gx = g_function(x, dist, params)
% g_transform computes g(x) = F^{-1}(Phi(x))
% where Phi is the standard normal cdf
% 
% INPUTS:
%   x      - vector of real values
%   dist   - target distribution name (string)
%            options: 'uniform', 'exponential', 'logistic', 'laplace', 'cauchy', 'pareto'
%   params - parameters of the distribution, as struct
%
% OUTPUT:
%   gx     - transformed values

% Standard Gaussian cdf
u = normcdf(x); 

switch lower(dist)
    case 'uniform' % params: a, b
        a = params.a; b = params.b;
        gx = a + (b - a) .* u;

    case 'exponential' % params: lambda
        lambda = params.lambda;
        gx = -log(1 - u) ./ lambda;

    case 'logistic' % params: mu, s
        mu = params.mu; s = params.s;
        gx = mu + s .* log(u ./ (1 - u));

    case 'laplace' % params: mu, b
        mu = params.mu; b = params.b;
        gx = mu + b .* ( (u < 0.5) .* log(2 .* u) ...
                       + (u >= 0.5) .* (-log(2 .* (1 - u))) );

    case 'cauchy' % params: mu, gamma
        mu = params.mu; gamma = params.gamma;
        gx = mu + gamma .* tan(pi .* (u - 0.5));

    case 'pareto' % params: xm, alpha
        xm = params.xm; alpha = params.alpha;
        gx = xm .* (1 - u).^(-1 ./ alpha);

    otherwise
        error('Unknown distribution name.')
end
end
