function generate_cylinder_test_data(filename)
% Generate points on a cylinder surface

center = [1.0, 2.0, 3.0];
axis = [0.2, 0.3, 0.9];
axis = axis / norm(axis);
radius = 1.5;
height = 5.0;
n_points = 1000;
noise_std = 0.00;

if nargin < 2, noise_std = 0; end

axis = axis / norm(axis);

if abs(axis(1)) < 0.9
    u = cross(axis, [1, 0, 0]);
else
    u = cross(axis, [0, 1, 0]);
end
u = u / norm(u);
v = cross(axis, u);
v = v / norm(v);

points = zeros(n_points, 3);
normals = zeros(n_points, 3);

for i = 1:n_points
    theta = 2 * pi * rand();
    h = (rand() - 0.5) * height;
    p_local = radius * cos(theta) * u + radius * sin(theta) * v + h * axis;
    p = center + p_local;

    if noise_std > 0
        p = p + noise_std * randn(1, 3);
    end

    points(i, :) = p;

    normal = cos(theta) * u + sin(theta) * v;
    normals(i, :) = normal / norm(normal);
end

fid = fopen(filename, 'w');
for i = 1:n_points
    fprintf(fid, '%.6f %.6f %.6f %.6f %.6f %.6f\n', ...
        points(i, 1), points(i, 2), points(i, 3), ...
        normals(i, 1), normals(i, 2), normals(i, 3));
end
fclose(fid);

fprintf('Generated %d points on cylinder\n', n_points);
fprintf('Written to: %s\n', filename);
end
