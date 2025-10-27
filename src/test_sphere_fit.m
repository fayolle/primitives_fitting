function test_sphere_fit(input_file, output_file)
points = load(input_file);

if (size(points, 2)==6)
    % Skip normals 
    points = points(:, 1:3); 
end

[params, converged, chi_history] = sphere_fit(points);

if converged
    fprintf('\nConverged after %d iterations\n', length(chi_history));
else
    fprintf('\nMax iterations reached\n');
end

fprintf('Final parameters:\n');
fprintf('  Center: [%.3f, %.3f, %.3f]\n', params(1:3));
fprintf('  Radius: %.3f\n', params(4));

residuals = compute_sphere_residuals(params, points);
rms_error = sqrt(mean(residuals.^2));
fprintf('  RMS error: %.6f\n', rms_error);

generate_sphere_mesh_off(params, output_file);
fprintf('\nSphere mesh saved to: %s\n', output_file);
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


function generate_sphere_mesh_off(params, filename)
center = params(1:3);
radius = params(4);

[X, Y, Z] = sphere(50); 

X = X * radius + center(1);
Y = Y * radius + center(2);
Z = Z * radius + center(3);

[faces, vertices] = surf2patch(X, Y, Z, 'triangles');

write_off_file(filename, vertices, faces);
end


function residuals = compute_sphere_residuals(params, points)
n = size(points, 1);
residuals = zeros(n, 1);

center = params(1:3);
radius = params(4);

for i = 1:n
    dist = norm(points(i, :) - center);
    residuals(i) = dist - radius;
end
end
