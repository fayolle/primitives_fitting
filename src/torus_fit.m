% Gauss-Newton fitting with Levenberg-Marquardt damping
function [params, converged, chi_history] = torus_fit(points, max_iter, tol, lambda0)
if nargin < 3, max_iter = 100; end
if nargin < 4, tol = 1e-6; end
if nargin < 5, lambda0 = 0.001; end

params = compute_initial_torus_params(points);
lambda = lambda0;
prev_chi = inf;
chi_history = [];
converged = false;

for iter = 1:max_iter
    [residuals, temp] = compute_residuals(params, points);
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

    J = compute_jacobian(params, points, temp);
    JtJ = J' * J;
    JtJ = JtJ + lambda * diag(diag(JtJ));
    Jtr = -J' * residuals;
    delta = JtJ \ Jtr;
    new_params = params + delta';

    new_params(4:6) = new_params(4:6) / norm(new_params(4:6));

    [new_residuals, ~] = compute_residuals(new_params, points);
    new_chi = sum(new_residuals.^2);

    if new_chi < chi
        params = new_params;
    end
end
end


function params = compute_initial_torus_params(points)
n = size(points, 1);
centroid = mean(points, 1);
centered = points - centroid;
cov_mat = (centered' * centered) / n;
[V, D] = eig(cov_mat);
[~, idx] = min(diag(D));
axis = V(:, idx);
axis = axis / norm(axis); 
[u, v] = create_orthonormal_basis(axis);
proj_x = centered * u;
proj_y = centered * v;
[cx, cy, major_radius] = fit_circle_2d(proj_x, proj_y);
center = centroid + cx * u' + cy * v';
sum_sq_dist = 0;
for i = 1:n
    dp = points(i, :) - center;
    axial_dist = dot(dp, axis);
    perp_dist = sqrt(sum(dp.^2) - axial_dist^2);
    dist_to_torus = perp_dist - major_radius;
    sum_sq_dist = sum_sq_dist + dist_to_torus^2 + axial_dist^2;
end
minor_radius = sqrt(sum_sq_dist / n);

params = [center, axis', major_radius, minor_radius];
end


function [residuals, temp] = compute_residuals(params, points)
n = size(points, 1);
residuals = zeros(n, 1);
temp = zeros(n, 1);

center = params(1:3);
axis = params(4:6);
R = params(7); 
r = params(8); 

for i = 1:n
    s = points(i, :) - center;
    g = dot(s, axis);
    cross_prod = cross(s, axis);
    f = norm(cross_prod);
    temp(i) = f;
    residuals(i) = sqrt(g^2 + (f - R)^2) - r;
end
end


function J = compute_jacobian(params, points, temp)
n = size(points, 1);
J = zeros(n, 8);

center = params(1:3);
axis = params(4:6);
R = params(7);

for i = 1:n
    s = points(i, :) - center;
    g = dot(s, axis);

    dg = zeros(1, 6);
    dg(1:3) = -axis;
    dg(4:6) = s - axis * g;

    df = zeros(1, 6);
    df(1:3) = (axis * g - s) / temp(i);
    df(4:6) = g * df(1:3);

    fr = temp(i) - R;
    dr = sqrt(g^2 + fr^2); 

    for j = 1:6
        J(i, j) = (g * dg(j) + fr * df(j)) / dr;
    end
    J(i, 7) = -fr / dr;
    J(i, 8) = -1;
end
end


function [u, v] = create_orthonormal_basis(n)
[~, min_idx] = min(abs(n));

u = zeros(3, 1);
u(min_idx) = 1;

% Gram-Schmidt 
u = u - dot(u, n) * n;
u = u / norm(u);

v = cross(n, u);
end


function [cx, cy, r] = fit_circle_2d(x, y)
n = length(x);

sum_x = sum(x);
sum_y = sum(y);
sum_x2 = sum(x.^2);
sum_y2 = sum(y.^2);
sum_xy = sum(x .* y);
sum_x3 = sum(x.^3);
sum_y3 = sum(y.^3);
sum_x2y = sum(x.^2 .* y);
sum_xy2 = sum(x .* y.^2);

A = n * sum_x2 - sum_x^2;
B = n * sum_xy - sum_x * sum_y;
C = n * sum_y2 - sum_y^2;
D = 0.5 * (n * (sum_x3 + sum_xy2) - sum_x * (sum_x2 + sum_y2));
E = 0.5 * (n * (sum_x2y + sum_y3) - sum_y * (sum_x2 + sum_y2));

denom = A * C - B^2;

if abs(denom) < 1e-10
    cx = 0;
    cy = 0;
    r = sqrt(mean(x.^2 + y.^2));
else
    cx = (D * C - B * E) / denom;
    cy = (A * E - B * D) / denom;
    r = sqrt(mean((x - cx).^2 + (y - cy).^2));
end
end
