function generate_plane_test_data(filename)
% Generate points on a plane surface

normal = [0.3, 0.5, 0.8];
normal = normal / norm(normal);
point_on_plane = [1.0, 2.0, 3.0];
width = 10.0;
height = 8.0;
n_points = 1000;
noise_std = 0.0;

if nargin < 2, noise_std = 0; end

normal = normal / norm(normal);

if abs(normal(1)) < 0.9
    u = cross(normal, [1, 0, 0]);
else
    u = cross(normal, [0, 1, 0]);
end
u = u / norm(u);
v = cross(normal, u);
v = v / norm(v);

points = zeros(n_points, 3);
normals = zeros(n_points, 3);

for i = 1:n_points
    s = (rand() - 0.5) * width;
    t = (rand() - 0.5) * height;
    p = point_on_plane + s * u + t * v;

    if noise_std > 0
        p = p + noise_std * randn() * normal;
    end

    points(i, :) = p;
    normals(i, :) = normal;
end

fid = fopen(filename, 'w');
for i = 1:n_points
    fprintf(fid, '%.6f %.6f %.6f %.6f %.6f %.6f\n', ...
        points(i, 1), points(i, 2), points(i, 3), ...
        normals(i, 1), normals(i, 2), normals(i, 3));
end
fclose(fid);

fprintf('Generated %d points on plane\n', n_points);
fprintf('Written to: %s\n', filename);
end
