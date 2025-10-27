% Gauss-Newton fitting with Levenberg-Marquardt damping 
function [params, converged, chi_history] = cone_fit(points, max_iter, tol, lambda0)
if nargin < 2, max_iter = 100; end
if nargin < 3, tol = 1e-6; end
if nargin < 4, lambda0 = 0.001; end

% Initialize parameters 
params = compute_initial_cone_params(points);
lambda = lambda0;
prev_chi = inf;
chi_history = [];
converged = false;

for iter = 1:max_iter
    [residuals, temp] = compute_cone_residuals(params, points);
    chi = sum(residuals.^2);
    chi_history(end+1) = chi;

    if iter > 1 && abs(prev_chi - chi) < tol * (1 + chi)
        converged = true;
        break;
    end

    J = compute_cone_jacobian(params, points, temp);

    JtJ = J' * J;
    Jtr = J' * residuals;

    step_found = false;
    lambda_try = lambda;

    for attempt = 1:10
        H = JtJ + lambda_try * diag(diag(JtJ));

        if rcond(H) < 1e-14
            lambda_try = lambda_try * 10;
            continue;
        end

        delta = -H \ Jtr;

        new_params = params + delta';
        new_params = normalize_params(new_params);

        [new_residuals, ~] = compute_cone_residuals(new_params, points);
        new_chi = sum(new_residuals.^2);

        if new_chi < chi
            params = new_params;
            prev_chi = chi;
            lambda = max(lambda_try / 10, 1e-10);
            step_found = true;
            break;
        else
            lambda_try = lambda_try * 10;
            if lambda_try > 1e8
                break;
            end
        end
    end

    % No step improved the fit, increase lambda and continue
    if ~step_found
        lambda = min(lambda * 10, 1e8);
        if lambda >= 1e8
            break;
        end
    end
end

params = check_axis_direction(params, points);
end

function params = normalize_params(params)
axis_norm = norm(params(4:6));
params(4:6) = params(4:6) / axis_norm;

params(7) = mod(params(7), 2*pi);

% flip axis and adjust angle
if params(7) > pi
    params(7) = mod(params(7), pi);
    params(4:6) = -params(4:6);
end

% use supplementary angle
if params(7) > pi/2
    params(7) = pi - params(7);
end

params(7) = max(1e-6, min(pi/2 - 1e-6, params(7)));
end


function params = check_axis_direction(params, points)
apex = params(1:3);
axis = params(4:6);

height_sum = 0;
for i = 1:size(points, 1)
    v = points(i, :) - apex;
    height_sum = height_sum + dot(v, axis);
end

% flip axis
if height_sum < 0
    params(4:6) = -params(4:6);
end
end


function params = compute_initial_cone_params(points)
n = size(points, 1);

centroid = mean(points, 1);

centered = points - centroid;
cov_mat = (centered' * centered) / n;

[V, D] = eig(cov_mat);
eigenvalues = diag(D);
[~, sort_idx] = sort(eigenvalues, 'descend');

axis_candidates = [V(:, sort_idx(1)), V(:, sort_idx(3))];

variances = zeros(2, 1);
for k = 1:2
    test_axis = axis_candidates(:, k);
    projections = centered * test_axis;

    perp_dists = zeros(n, 1);
    for j = 1:n
        v_perp = centered(j, :) - projections(j) * test_axis';
        perp_dists(j) = norm(v_perp);
    end

    variances(k) = var(perp_dists ./ (abs(projections) + 0.1));
end

[~, best_idx] = min(variances);
axis = axis_candidates(:, best_idx);
axis = axis / norm(axis); 

projections = centered * axis;

[~, min_idx] = min(projections);
apex_estimate = points(min_idx, :);

angles = zeros(n, 1);
for i = 1:n
    v = points(i, :) - apex_estimate;
    proj_len = dot(v, axis);

    if proj_len > 1e-6
        perp_dist = norm(v - proj_len * axis');
        angles(i) = atan(perp_dist / proj_len);
    end
end

cone_angle = median(angles(angles > 0));

apex = refine_apex_algebraic(points, axis, cone_angle);

params = [apex, axis', cone_angle];
end


function apex = refine_apex_algebraic(points, axis, angle)
n = size(points, 1);
cos2_alpha = cos(angle)^2;

centroid = mean(points, 1);

projections = (points - centroid) * axis;
[~, min_idx] = min(projections);

apex_init = points(min_idx, :);

max_iterations = 5;
apex = apex_init;

for iter = 1:max_iterations
    A_mat = zeros(n, 3);
    b_vec = zeros(n, 1);
    weights = zeros(n, 1);

    for i = 1:n
        v = points(i, :) - apex;
        h = dot(v, axis);

        if h < 0.01
            continue;
        end

        v_perp = v - h * axis';
        perp_dist = norm(v_perp);

        residual = perp_dist - h * tan(angle);

        weights(i) = h;

        if perp_dist > 1e-6
            n_perp = v_perp / perp_dist;
            A_mat(i, :) = -n_perp + tan(angle) * axis';
            b_vec(i) = -residual;
        end
    end

    W = diag(weights);
    delta = (A_mat' * W * A_mat) \ (A_mat' * W * b_vec);

    apex = apex + delta';

    if norm(delta) < 1e-6
        break;
    end
end
end


function [residuals, temp] = compute_cone_residuals(params, points)
n = size(points, 1);
residuals = zeros(n, 1);
temp = zeros(n, 1);

apex = params(1:3);
axis = params(4:6);
axis = axis / norm(axis);
angle = params(7);

cos_phi = cos(angle);
sin_phi = sin(angle);

for i = 1:n
    s = points(i, :) - apex;
    g = abs(dot(s, axis));

    f_squared = sum(s.^2) - g*g;
    if f_squared <= 0
        f = 0;
    else
        f = sqrt(f_squared);
    end

    temp(i) = f;  
    residuals(i) = cos_phi * f - sin_phi * g;
end
end


function J = compute_cone_jacobian(params, points, temp)
n = size(points, 1);
J = zeros(n, 7);

apex = params(1:3);
axis = params(4:6);
axis = axis / norm(axis);
angle = params(7);

sin_phi = -sin(angle);
cos_phi = cos(angle);

for i = 1:n
    s = points(i, :) - apex;
    g = abs(dot(s, axis));

    g_gradient = zeros(1, 6);
    g_gradient(1:3) = -axis;  
    g_gradient(4:6) = s - g * axis; 

    f_gradient = zeros(1, 6);
    if temp(i) < 1e-6
        % Special case: point near axis
        f_gradient(1) = sqrt(1 - axis(1)^2);
        f_gradient(2) = sqrt(1 - axis(2)^2);
        f_gradient(3) = sqrt(1 - axis(3)^2);
    else
        % Normal case
        f_gradient(1) = (axis(1) * g - s(1)) / temp(i);
        f_gradient(2) = (axis(2) * g - s(2)) / temp(i);
        f_gradient(3) = (axis(3) * g - s(3)) / temp(i);
    end
    f_gradient(4) = g * f_gradient(1);
    f_gradient(5) = g * f_gradient(2);
    f_gradient(6) = g * f_gradient(3);

    for j = 1:6
        J(i, j) = cos_phi * f_gradient(j) + sin_phi * g_gradient(j);
    end

    % Derivative with respect to angle
    J(i, 7) = temp(i) * sin_phi - g * cos_phi;
end
end
