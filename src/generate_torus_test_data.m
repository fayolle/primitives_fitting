function generate_torus_test_data(filename, noise_level)
% Generate synthetic torus point cloud 
if nargin < 2, noise_level = 0.01; end

true_center = [1, 2, 3];
true_axis = [0.2, 0.3, 0.9];
true_axis = true_axis / norm(true_axis);
true_R = 2.0;
true_r = 0.5;

n_points = 1000;
u = rand(n_points, 1) * 2 * pi;
v = rand(n_points, 1) * 2 * pi;

X_local = (true_R + true_r * cos(v)) .* cos(u);
Y_local = (true_R + true_r * cos(v)) .* sin(u);
Z_local = true_r * sin(v);

z_axis = [0; 0; 1];
axis_col = true_axis(:);
k = cross(z_axis, axis_col);
k = k / norm(k);
K = [0, -k(3), k(2); k(3), 0, -k(1); -k(2), k(1), 0];
theta = acos(dot(z_axis, axis_col));
rot_matrix = eye(3) + sin(theta) * K + (1 - cos(theta)) * (K * K);

points = [X_local, Y_local, Z_local];
points = (rot_matrix * points')' + true_center;
points = points + noise_level * randn(size(points));

save(filename, 'points', '-ascii');

fprintf('Generated test data with %d points\n', n_points);
end
