function test_plane_fit(xyz_filename, off_filename)
data = load(xyz_filename);
points = data(:, 1:3);

fprintf('Loaded %d points from %s\n', size(points, 1), xyz_filename);

fprintf('\nFitting plane (iterative L-M)...\n');
[params_lm, converged, chi_history] = plane_fit(points);

fprintf('Fitting plane (SVD closed-form)...\n');
params_svd = plane_fit_svd(points);

normal_lm = params_lm(1:3);
d_lm = params_lm(4);

normal_svd = params_svd(1:3);
d_svd = params_svd(4);

fprintf('\nL-M Fitted plane parameters:\n');
fprintf('  Normal: [%.6f, %.6f, %.6f]\n', normal_lm);
fprintf('  d:      %.6f\n', d_lm);
fprintf('  Converged: %d\n', converged);
fprintf('  Final chi-squared: %.6e\n', chi_history(end));

fprintf('\nSVD Fitted plane parameters:\n');
fprintf('  Normal: [%.6f, %.6f, %.6f]\n', normal_svd);
fprintf('  d:      %.6f\n', d_svd);

residuals_lm = compute_plane_residuals(params_lm, points);
rms_error_lm = sqrt(mean(residuals_lm.^2));

residuals_svd = compute_plane_residuals(params_svd, points);
rms_error_svd = sqrt(mean(residuals_svd.^2));

fprintf('\nRMS errors:\n');
fprintf('  L-M: %.6f\n', rms_error_lm);
fprintf('  SVD: %.6f\n', rms_error_svd);

% mesh generation (use LM) 
params = params_lm;
normal = params(1:3);
d = params(4);

centroid = mean(points, 1);
dist_to_plane = dot(normal, centroid) + d;
point_on_plane = centroid - dist_to_plane * normal;
verification = dot(normal, point_on_plane) + d;
fprintf('\nVerification (point on the plane should be ~0): n point + d = %.6e\n', verification);

if abs(normal(1)) < 0.9
    u = cross(normal, [1, 0, 0]);
else
    u = cross(normal, [0, 1, 0]);
end
u = u / norm(u);
v = cross(normal, u);
v = v / norm(v);

s_coords = zeros(size(points, 1), 1);
t_coords = zeros(size(points, 1), 1);

for i = 1:size(points, 1)
    dist = dot(normal, points(i, :)) + d;
    p_proj = points(i, :) - dist * normal;
    p_rel = p_proj - point_on_plane;
    s_coords(i) = dot(p_rel, u);
    t_coords(i) = dot(p_rel, v);
end

s_min = min(s_coords);
s_max = max(s_coords);
t_min = min(t_coords);
t_max = max(t_coords);

width = s_max - s_min;
height = t_max - t_min;

margin = 0.1;
width = width * (1 + margin);
height = height * (1 + margin);

fprintf('\nPlane extent: %.2f x %.2f\n', width, height);

fprintf('Generating mesh...\n');
generate_plane_mesh(off_filename, normal, point_on_plane, width, height, 10, 10);

fprintf('Mesh written to: %s\n', off_filename);
end


function residuals = compute_plane_residuals(params, points)
n = size(points, 1);
residuals = zeros(n, 1);

normal = params(1:3);
normal = normal / norm(normal);
d = params(4);

for i = 1:n
    % Signed distance
    residuals(i) = dot(normal, points(i, :)) + d;
end
end


function generate_plane_mesh(filename, normal, center, width, height, n_width, n_height)
normal = normal / norm(normal);

if abs(normal(1)) < 0.9
    u = cross(normal, [1, 0, 0]);
else
    u = cross(normal, [0, 1, 0]);
end
u = u / norm(u);
v = cross(normal, u);
v = v / norm(v);

vertices = [];

for j = 0:n_height
    for i = 0:n_width
        s = -width/2 + (i / n_width) * width;
        t = -height/2 + (j / n_height) * height;
        p = center + s * u + t * v;
        vertices = [vertices; p];
    end
end

n_vertices = size(vertices, 1);

faces = [];

for j = 0:n_height-1
    for i = 0:n_width-1
        v1 = j * (n_width + 1) + i + 1;
        v2 = j * (n_width + 1) + (i + 1) + 1;
        v3 = (j + 1) * (n_width + 1) + (i + 1) + 1;
        v4 = (j + 1) * (n_width + 1) + i + 1;

        faces = [faces; v1, v2, v3];
        faces = [faces; v1, v3, v4];
    end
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
