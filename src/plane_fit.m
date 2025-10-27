% Parameters: [normal_x, normal_y, normal_z, d]
% Plane equation: n x + d = 0 where n is unit normal
function [params, converged, chi_history] = plane_fit(points, max_iter, tol, lambda0)
if nargin < 2, max_iter = 100; end
if nargin < 3, tol = 1e-6; end
if nargin < 4, lambda0 = 0.001; end

params = compute_initial_plane_params(points);
lambda = lambda0;
prev_chi = inf;
chi_history = [];
converged = false;

for iter = 1:max_iter
    residuals = compute_plane_residuals(params, points);
    chi = sum(residuals.^2);
    chi_history(end+1) = chi;

    if iter > 1 && abs(prev_chi - chi) < tol * (1 + chi)
        converged = true;
        break;
    end

    J = compute_plane_jacobian(params, points);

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

        new_params = normalize_plane_params(new_params);

        new_residuals = compute_plane_residuals(new_params, points);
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

function params = normalize_plane_params(params)
normal_norm = norm(params(1:3));
params(1:4) = params(1:4) / normal_norm;
end

function params = compute_initial_plane_params(points)
n = size(points, 1);

centroid = mean(points, 1);
centered = points - centroid;

% normal direction (smallest eigenvector)
cov_mat = (centered' * centered) / n;
[V, D] = eig(cov_mat);
eigenvalues = diag(D);
[~, sort_idx] = sort(eigenvalues, 'ascend');

normal = V(:, sort_idx(1));
normal = normal / norm(normal);

d = -dot(normal, centroid);

params = [normal', d];
end


function residuals = compute_plane_residuals(params, points)
n = size(points, 1);
residuals = zeros(n, 1);

normal = params(1:3);
normal = normal / norm(normal);
d = params(4);

for i = 1:n
    residuals(i) = dot(normal, points(i, :)) + d;
end
end


function J = compute_plane_jacobian(params, points)
n = size(points, 1);
J = zeros(n, 4);

normal = params(1:3);
normal = normal / norm(normal);
d = params(4);

eps_fd = 1e-7;

for i = 1:n
    p = points(i, :);
    r = dot(normal, p) + d;

    for k = 1:3
        normal_pert = normal;
        normal_pert(k) = normal_pert(k) + eps_fd;
        normal_pert = normal_pert / norm(normal_pert);

        d_pert = d / (norm(params(1:3)) / norm([params(1:3) + (k==1:3)*eps_fd]));

        r_pert = dot(normal_pert, p) + d_pert;
        J(i, k) = (r_pert - r) / eps_fd;
    end

    J(i, 4) = 1;
end
end
