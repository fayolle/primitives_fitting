function test_cylinder_fit(xyz_filename, off_filename)
points = load(xyz_filename);

if (size(points,2)==6)
    % discard normals
    points = points(:,1:3);
end

fprintf('Loaded %d points from %s\n', size(points, 1), xyz_filename);

fprintf('Fitting cylinder...\n');
[params, converged, chi_history] = cylinder_fit(points);

center = params(1:3);
axis = params(4:6);
radius = params(7);

fprintf('\nFitted cylinder parameters:\n');
fprintf('  Center: [%.4f, %.4f, %.4f]\n', center);
fprintf('  Axis:   [%.4f, %.4f, %.4f]\n', axis);
fprintf('  Radius: %.4f\n', radius);
fprintf('  Converged: %d\n', converged);
fprintf('  Final chi-squared: %.6e\n', chi_history(end));

residuals = compute_cylinder_residuals(params, points);
rms_error = sqrt(mean(residuals.^2));
fprintf('  RMS error: %.6f\n', rms_error);

% estimate height from input point cloud 
projections = zeros(size(points, 1), 1);
for i = 1:size(points, 1)
    v = points(i, :) - center;
    projections(i) = dot(v, axis);
end
h_min = min(projections);
h_max = max(projections);
height = h_max - h_min;
h_center = (h_min + h_max) / 2;

center = center + h_center * axis;

fprintf('  Estimated height: %.4f\n', height);

fprintf('\nGenerating mesh...\n');
generate_cylinder_mesh(off_filename, center, axis, radius, height, 32, 2);

fprintf('Mesh written to: %s\n', off_filename);
end


function generate_cylinder_mesh(filename, center, axis, radius, height, n_theta, n_height)
axis = axis / norm(axis);

if abs(axis(1)) < 0.9
    u = cross(axis, [1, 0, 0]);
else
    u = cross(axis, [0, 1, 0]);
end
u = u / norm(u);
v = cross(axis, u);
v = v / norm(v);

vertices = [];
for j = 0:n_height
    h = -height/2 + (j / n_height) * height;
    for i = 0:n_theta-1
        theta = (i / n_theta) * 2 * pi;
        p = center + h * axis + radius * (cos(theta) * u + sin(theta) * v);
        vertices = [vertices; p];
    end
end

top_center_idx = size(vertices, 1) + 1;
vertices = [vertices; center + (height/2) * axis];

bottom_center_idx = size(vertices, 1) + 1;
vertices = [vertices; center - (height/2) * axis];

n_vertices = size(vertices, 1);

faces = [];
for j = 0:n_height-1
    for i = 0:n_theta-1
        i_next = mod(i + 1, n_theta);

        v1 = j * n_theta + i + 1;
        v2 = j * n_theta + i_next + 1;
        v3 = (j + 1) * n_theta + i_next + 1;
        v4 = (j + 1) * n_theta + i + 1;

        faces = [faces; v1, v2, v3];
        faces = [faces; v1, v3, v4];
    end
end

for i = 0:n_theta-1
    i_next = mod(i + 1, n_theta);
    v1 = n_height * n_theta + i + 1;
    v2 = n_height * n_theta + i_next + 1;
    faces = [faces; top_center_idx, v1, v2];
end

for i = 0:n_theta-1
    i_next = mod(i + 1, n_theta);
    v1 = i + 1;
    v2 = i_next + 1;
    faces = [faces; bottom_center_idx, v2, v1]; 
end

n_faces = size(faces, 1);

fid = fopen(filename, 'w');
fprintf(fid, 'OFF\n');
fprintf(fid, '%d %d 0\n', n_vertices, n_faces);

for i = 1:n_vertices
    fprintf(fid, '%.6f %.6f %.6f\n', vertices(i, 1), vertices(i, 2), vertices(i, 3));
end

for i = 1:n_faces
    fprintf(fid, '3 %d %d %d\n', faces(i, 1)-1, faces(i, 2)-1, faces(i, 3)-1);
end

fclose(fid);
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
