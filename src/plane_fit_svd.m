% Parameters: [normal_x, normal_y, normal_z, d]
% Plane equation: n x + d = 0 where n is unit normal
function params = plane_fit_svd(points)
centroid = mean(points, 1);
centered = points - centroid;

[~, ~, V] = svd(centered, 0);

% Normal = direction of minimum variance
normal = V(:, 3);
normal = normal / norm(normal);

d = -dot(normal, centroid);

params = [normal', d];
end
