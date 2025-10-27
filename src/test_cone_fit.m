function test_cone_fit(input_file, output_file)
points = load(input_file);

if (size(points,2)==6)
    % Skip normals
    points = points(:,1:3);
end

[params, converged, chi_history] = cone_fit(points);

if converged
    fprintf('\nConverged after %d iterations\n', length(chi_history));
else
    fprintf('\nDid not converge (max iterations reached)\n');
end

fprintf('Final parameters:\n');
fprintf('  Apex: [%.3f, %.3f, %.3f]\n', params(1:3));
fprintf('  Axis: [%.3f, %.3f, %.3f]\n', params(4:6));
fprintf('  Angle: %.3f degrees\n', rad2deg(params(7)));

residuals = compute_cone_residuals(params, points);
rms_error = sqrt(mean(residuals.^2));
fprintf('  RMS error: %.6f\n', rms_error);

% Generate mesh and save to OFF file
generate_cone_mesh_off(params, points, output_file);
fprintf('\nCone mesh saved to: %s\n', output_file);
end


function residuals = compute_cone_residuals(params, points)
n = size(points, 1);
residuals = zeros(n, 1);

apex = params(1:3);
axis = params(4:6);
angle = params(7);

cos_alpha = cos(angle);
sin_alpha = sin(angle);

for i = 1:n
    v = points(i, :) - apex;
    h = dot(v, axis);

    if h < 1e-10
        residuals(i) = norm(v);
    else
        perp_dist = norm(v - h * axis);
        expected_perp = h * tan(angle);
        residuals(i) = (perp_dist - expected_perp) * cos_alpha;
    end
end
end


function generate_cone_mesh_off(params, points, filename)
apex = params(1:3);
axis = params(4:6);
angle = params(7);

h_max = 0;
for i = 1:size(points, 1)
    v = points(i, :) - apex;
    h = dot(v, axis);
    if h > h_max
        h_max = h;
    end
end

h_max = h_max * 1.1;
[u, v_vec] = create_orthonormal_basis(axis);
n_height = 30;
n_circumference = 40;
heights = linspace(0.01, h_max, n_height); 
theta = linspace(0, 2*pi, n_circumference + 1);
theta = theta(1:end-1); 

vertices = zeros(n_height * n_circumference + 1, 3);
vertices(1, :) = apex;

idx = 2;
for i = 1:n_height
    h = heights(i);
    r = h * tan(angle);

    for j = 1:n_circumference
        pos = apex + h * axis + r * (cos(theta(j)) * u + sin(theta(j)) * v_vec);
        vertices(idx, :) = pos;
        idx = idx + 1;
    end
end

faces = [];

for j = 1:n_circumference
    v1 = 1; 
    v2 = 1 + j;
    v3 = 1 + mod(j, n_circumference) + 1;
    faces(end+1, :) = [v1, v2, v3];
end

for i = 1:n_height-1
    for j = 1:n_circumference
        base = 1 + (i-1) * n_circumference;

        v1 = base + j;
        v2 = base + mod(j, n_circumference) + 1;
        v3 = base + n_circumference + mod(j, n_circumference) + 1;
        v4 = base + n_circumference + j;

        faces(end+1, :) = [v1, v2, v3];
        faces(end+1, :) = [v1, v3, v4];
    end
end

write_off_file(filename, vertices, faces);
end


function [u, v] = create_orthonormal_basis(n)
[~, min_idx] = min(abs(n));
u = zeros(1, 3);
u(min_idx) = 1;
% Gram-Schmidt 
u = u - dot(u, n) * n;
u = u / norm(u);
v = cross(n, u);
end


function write_off_file(filename, vertices, faces)
fid = fopen(filename, 'w');

fprintf(fid, 'OFF\n');
fprintf(fid, '%d %d 0\n', size(vertices, 1), size(faces, 1));

for i = 1:size(vertices, 1)
    fprintf(fid, '%.6f %.6f %.6f\n', vertices(i, 1), vertices(i, 2), vertices(i, 3));
end

for i = 1:size(faces, 1)
    fprintf(fid, '3 %d %d %d\n', faces(i, 1)-1, faces(i, 2)-1, faces(i, 3)-1);
end

fclose(fid);
end
