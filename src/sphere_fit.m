function [params, converged, chi_history] = sphere_fit(points, max_iter, tol, lambda0)
if nargin < 3, max_iter = 100; end
if nargin < 4, tol = 1e-6; end
if nargin < 5, lambda0 = 0.001; end

params = compute_initial_sphere_params(points);
lambda = lambda0;
prev_chi = inf;
chi_history = [];
converged = false;

for iter = 1:max_iter
    residuals = compute_sphere_residuals(params, points);
    chi = sum(residuals.^2);
    chi_history(end+1) = chi;

    if abs(prev_chi - chi) < tol * (1 + chi)
        converged = true;
        break;
    end

    if chi > prev_chi
        lambda = lambda * 10;
        if lambda > 1e6
            break;
        end
    else
        lambda = lambda * 0.1;
        if lambda < 1e-10
            lambda = 1e-10;
        end
    end

    prev_chi = chi;

    J = compute_sphere_jacobian(params, points);

    JtJ = J' * J;
    JtJ = JtJ + lambda * diag(diag(JtJ));

    Jtr = -J' * residuals;

    delta = JtJ \ Jtr;

    new_params = params + delta';

    if new_params(4) < 0
        new_params(4) = abs(new_params(4));
    end

    new_residuals = compute_sphere_residuals(new_params, points);
    new_chi = sum(new_residuals.^2);

    if new_chi < chi
        params = new_params;
    end
end
end


function params = compute_initial_sphere_params(points)
n = size(points, 1);

A = [points, ones(n, 1)];
b = -sum(points.^2, 2);
coeffs = A \ b;

center = -coeffs(1:3)' / 2;
radius = sqrt(sum(coeffs(1:3).^2) - 4 * coeffs(4)) / 2;

params = [center, radius];
end


function residuals = compute_sphere_residuals(params, points)
n = size(points, 1);
residuals = zeros(n, 1);

center = params(1:3);
radius = params(4);

for i = 1:n
    dist = norm(points(i, :) - center);

    % Signed distance 
    residuals(i) = dist - radius;
end
end


function J = compute_sphere_jacobian(params, points)
n = size(points, 1);
J = zeros(n, 4);  

center = params(1:3);

for i = 1:n
    d = points(i, :) - center;
    dist = norm(d);

    if dist < 1e-10
        J(i, 1:3) = [1, 0, 0];
    else
        J(i, 1:3) = -d / dist;
    end

    J(i, 4) = -1;
end
end
