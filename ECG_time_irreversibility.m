%% RR-INTERVAL TIME-REVERSIBILITY ANALYSIS (BLOCKWISE)
%
% This script applies a time-reversibility test based on ordinal patterns
% to RR-interval time series obtained from long-term Holter ECG recordings.
%
% For each subject, the RR-interval series is divided into non-overlapping
% blocks of fixed length. Within each block, a quadratic-form statistic
% based on grouped ordinal pattern frequencies (D2 statistic) is computed.
% The null distribution of the test statistic under time-reversibility is
% approximated via Monte Carlo simulation using a Gaussian limit with an
% estimated long-run covariance matrix.
%
% The procedure yields, for each block:
%   - a p-value for the null hypothesis of time-reversibility,
%   - a rejection decision at significance level alpha.
%
% Summary measures (average p-value and rejection rate) are reported for
% each subject, allowing assessment of temporal variability in
% time-reversibility across the recording.
%
% DATA:
%   Input files contain sequences of RR intervals (in seconds), one value
%   per heartbeat. Each file corresponds to a single subject.
%
% PARAMETERS:
%   d         : embedding dimension for ordinal patterns
%   block_len : length of each non-overlapping block (in observations)
%   alpha     : significance level of the test
%   G         : partition of ordinal patterns into time-reversed pairs
%
% OUTPUT:
%   Printed summary statistics for each subject and, optionally,
%   diagnostic plots of the simulated null distribution.
%
% DEPENDENCIES:
%   D2_statistic.m
%   omega_hat.m
%   eigVectors.m
%   simulate_S.m
%
% Reproducibility is ensured by fixing the random number generator seed.



clear; clc; close all; rng(1);


%% === Load and plot data ===
clear; clc; close all;

%% === Load RR-interval data ===
 %x = load('011.txt'); % Age 17, Male
 %y = load('006.txt'); % Age 32, Male
 %z = load('000.txt'); % Age 53, Male

 x = load('413.txt'); % Age 12, Female
 y = load('005.txt'); % Age 38, Female
 z = load('007.txt'); % Age 51, Male


% Optional subrange (define a, b if desired)
% a = 1; b = 15000; 
% x = x(a:b); y = y(a:b); z = z(a:b);

figure(1); clf;

subplot(3,1,1)
plot(x, 'k', 'LineWidth', 1)
xlim([1, length(x)])
xlabel(''); % remove label from individual subplots
ylabel('RR intervals (s)')
title('Age 17, Male')
set(gca, 'XTick', []); % remove x-axis ticks

subplot(3,1,2)
plot(y, 'k', 'LineWidth', 1)
xlim([1, length(y)])
xlabel('');
ylabel('RR intervals (s)')
title('Age 32, Male')
set(gca, 'XTick', []);

subplot(3,1,3)
plot(z, 'k', 'LineWidth', 1)
xlim([1, length(z)])
xlabel('time')
ylabel('RR intervals (s)')
title('Age 53, Male')

sgtitle('RR Interval Series')


%% === Parameters for test ===
d     = 3;       % embedding dimension
alpha = 0.05;    % significance level
block_len = 1500;

% Partition for time-reversibility
G = { [1 6], [2 4], [3 5] }; 

datasets = {x, y, z};
% names    = {'Age 17, Male', 'Age 32, Male', 'Age 53, Male'};

% names    = {'Age 17, Female', 'Age 38, Female', 'Age 51, Female'};

names    = {'Age 12, Female', 'Age 24, Female', 'Age 39, Female'};

%% === Loop over datasets ===
for i = 1:length(datasets)
    X = datasets{i};
    n  = length(X);
    n_blocks = floor(n / block_len);

    pvals = nan(1, n_blocks);
    reject_vec = false(1, n_blocks);

    %fprintf('\n---- %s ----\n', names{i});

    for b = 1:n_blocks
        idx_start = (b-1)*block_len + 1;
        idx_end   = b*block_len;
        X_block   = X(idx_start:idx_end);

        % Step 1: compute D2_hat(G)
        Dhat_X = D2_statistic(X_block, d, G);

        % Step 2: null distribution simulation
        Omega_hat = omega_hat(X_block', d);
        V = eigVectors(G, d);
        S_values = simulate_S(X_block', d, G, Omega_hat, V, 5000);

        % Step 3: critical value and p-value
        c_alpha = quantile(S_values, alpha);
        pval = mean(S_values < length(X_block)*Dhat_X);
        reject = (length(X_block)*Dhat_X < c_alpha);

        pvals(b) = pval;
        reject_vec(b) = reject;

        %fprintf('Block %2d/%2d: p = %.4f, %s\n', ...
         %   b, n_blocks, pval, ternary(reject,'Reject','Keep'));
    end

    % --- Summary statistics ---
    avg_p = mean(pvals);
    perc_reject = 100 * mean(reject_vec);

    fprintf('\nSummary for %s:\n', names{i});
    fprintf('  Average p-value = %.4f\n', avg_p);
    fprintf('  Rejection rate  = %.1f%% (α = %.2f)\n', perc_reject, alpha);
end

%% === Small helper function (inline) ===
function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end

%% --- Plot single histograms (S_t) ---
% figure(2); clf;
% 
% % Kernel density / histogram of simulated limit S_t
% histogram(S_values, 'Normalization', 'pdf', ...
%     'FaceColor', [0.7 0.7 0.9], 'EdgeColor', 'none'); 
% hold on;
% 
% % KDE smooth overlay
% [f5, xi5] = ksdensity(S_values);
% plot(xi5, f5, 'r-', 'LineWidth', 2);
% 
% % --- Critical value and observed statistic ---
% xline(c_alpha, '--b', 'LineWidth', 2, ...
%        'DisplayName', '$c_{\alpha}$', ...
%        'Interpreter', 'latex');
% 
% xline(length(X)*Dhat_X, 'black-.', 'LineWidth', 2, ...
%        'DisplayName', '$n\,\widehat{D}_2(\mathcal{G})$', ...
%        'Interpreter', 'latex');
% 
% % Axes and limits
% xlim([-3, 1.1]);
% xlabel('$S_t + c$', 'Interpreter', 'latex', 'FontSize', 22);
% ylabel('Density', 'Interpreter', 'latex', 'FontSize', 20);
% title('Asymptotic density under $\mathcal{H}_0$', ...
%        'Interpreter', 'latex', 'FontSize', 24);
% 
% % Legend
% legend('Simulated $S_t$', '$c_{\alpha}$', '$n\widehat{D}_2(\mathcal{G})$', ...
%        'Interpreter', 'latex', 'FontSize', 16, 'Location', 'northwest');
% 
% grid on; box on;


