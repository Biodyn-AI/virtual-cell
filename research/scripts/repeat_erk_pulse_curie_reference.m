% Reproduce the Curie authors' deterministic, unchanged ODE using their final posterior.
args = argv();
addpath(args{1});
parameter_table = dlmread(fullfile(args{1}, "results_posterior.txt"));
parameters = parameter_table(end, :)';
initial = zeros(17, 1);
initial([1, 6, 7, 8, 10, 12, 14, 16]) = 1;
timing = 0:1:39;
options = odeset("RelTol", 1e-8, "AbsTol", 1e-10);
% The two recorded Curie series have overlapping illumination-duration labels.
% Do not interpret illumination duration as comparable across instruments.
recorded = [50 100 150 200 300 500 700 800 1000 1500 2000];
levels = recorded .* 1000 ./ (1000 + recorded);
curves = CORE_simulations_run(1, 1, 1, 0, 1, parameters, levels, 0.1, 5, initial, timing, options);
out = fopen(args{2}, "w");
fprintf(out, "logged_duration,minutes,reporter_ratio,log2_nuclear_change\n");
for j = 1:numel(recorded)
    ratio = curves{j, 1}(:, 1);
    % Total reporter is conserved by the original two reporter-state equations.
    delta = log2((1 + ratio) ./ (1 + ratio(1)));
    if any(~isfinite(delta)) || abs(delta(1)) > 1e-10
        error("Original ODE returned an invalid reporter trajectory");
    endif
    for i = 1:numel(timing)
        fprintf(out, "%.0f,%.0f,%.17g,%.17g\n", recorded(j), timing(i), ratio(i), delta(i));
    endfor
endfor
fclose(out);
