function [params, converged, chi_history] = cylinder_fit(points, max_iter, tol, lambda0)
% Parameters: [center_x, center_y, center_z, axis_x, axis_y, axis_z, radius]
if nargin < 2, max_iter = 100; end
if nargin < 3, tol = 1e-6; end
if nargin < 4, lambda0 = 0.001; end

% Initialize parameters
params = compute_initial_cylinder_params(points);
lambda = lambda0;
prev_chi = inf;
chi_history = [];
converged = false;

for iter = 1:max_iter
    residuals = compute_cylinder_residuals(params, points);
    chi = sum(residuals.^2);
    chi_history(end+1) = chi;

    if iter > 1 && abs(prev_chi - chi) < tol * (1 + chi)
        converged = true;
        break;
    end

    J = compute_cylinder_jacobian(params, points);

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

        new_params = normalize_cylinder_params(new_params);

        new_residuals = compute_cylinder_residuals(new_params, points);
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

    if ~step_found
        lambda = min(lambda * 10, 1e8);
        if lambda >= 1e8
            break;
        end
    end
end
end


function params = normalize_cylinder_params(params)
axis_norm = norm(params(4:6));
params(4:6) = params(4:6) / axis_norm;

params(7) = abs(params(7));
if params(7) < 1e-6
    params(7) = 1e-6;
end
end

function params = compute_initial_cylinder_params(points)
n = size(points, 1);

centroid = mean(points, 1);
centered = points - centroid;

% principal axis
cov_mat = (centered' * centered) / n;
[V, D] = eig(cov_mat);
eigenvalues = diag(D);
[~, sort_idx] = sort(eigenvalues, 'descend');

% axis = direction of maximum variance
axis = V(:, sort_idx(1));
axis = axis / norm(axis);

% Project points onto plane perpendicular to axis to estimate radius
% and refine center
radii = zeros(n, 1);
for i = 1:n
    v = centered(i, :);
    proj_on_axis = dot(v, axis);
    v_perp = v - proj_on_axis * axis';
    radii(i) = norm(v_perp);
end

radius = median(radii);

center = refine_cylinder_center(points, axis, radius, centroid);

params = [center, axis', radius];
end


function center = refine_cylinder_center(points, axis, radius, center_init)
center = center_init;

for iter = 1:5
    n = size(points, 1);
    A = zeros(3, 3);
    b = zeros(3, 1);

    for i = 1:n
        v = points(i, :) - center;
        proj_on_axis = dot(v, axis);
        v_perp = v - proj_on_axis * axis';
        d_perp = norm(v_perp);

        if d_perp < 1e-8
            continue;
        end

        n_perp = v_perp / d_perp;
        residual = d_perp - radius;

        A = A + n_perp' * n_perp;
        b = b + n_perp' * residual;
    end

    if rcond(A) < 1e-12
        break;
    end

    delta = A \ b;
    center = center - delta';

    if norm(delta) < 1e-6
        break;
    end
end
end


function residuals = compute_cylinder_residuals(params, points)
n = size(points, 1);
residuals = zeros(n, 1);

center = params(1:3);
axis = params(4:6);
axis = axis / norm(axis);
radius = params(7);

for i = 1:n
    v = points(i, :) - center;
    proj_on_axis = dot(v, axis);
    v_perp = v - proj_on_axis * axis;
    d_perp = norm(v_perp);

    % Signed distance
    residuals(i) = d_perp - radius;
end
end


function J = compute_cylinder_jacobian(params, points)
n = size(points, 1);
J = zeros(n, 7);

center = params(1:3);
axis = params(4:6);
axis = axis / norm(axis);
radius = params(7);

eps_fd = 1e-7;

for i = 1:n
    v = points(i, :) - center;
    proj_on_axis = dot(v, axis);
    v_perp = v - proj_on_axis * axis;
    d_perp = norm(v_perp);

    if d_perp > 1e-10
        n_perp = v_perp / d_perp;

        J(i, 1:3) = -n_perp;

        r = d_perp - radius;
        for k = 1:3
            axis_pert = axis;
            axis_pert(k) = axis_pert(k) + eps_fd;
            axis_pert = axis_pert / norm(axis_pert);

            proj_pert = dot(v, axis_pert);
            v_perp_pert = v - proj_pert * axis_pert;
            d_perp_pert = norm(v_perp_pert);
            r_pert = d_perp_pert - radius;

            J(i, 3+k) = (r_pert - r) / eps_fd;
        end

        J(i, 7) = -1;
    else
        perp_dir = [1, 0, 0];
        if abs(dot(perp_dir, axis)) > 0.9
            perp_dir = [0, 1, 0];
        end
        n_perp = perp_dir - dot(perp_dir, axis) * axis;
        n_perp = n_perp / norm(n_perp);

        J(i, 1:3) = -n_perp;
        J(i, 4:6) = 0;
        J(i, 7) = -1;
    end
end
end
