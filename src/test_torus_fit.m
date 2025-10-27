function test_torus_fit(input_file, output_file)
points = load(input_file);

if (size(points,2)==6)
    % discard normals
    points = points(:,1:3);
end

[params, converged, chi_history] = torus_fit(points);

if converged
    fprintf('\nConverged after %d iterations\n', length(chi_history));
else
    fprintf('\nMax iterations reached\n');
end

fprintf('Final parameters:\n');
fprintf('  Center: [%.3f, %.3f, %.3f]\n', params(1:3));
fprintf('  Axis: [%.3f, %.3f, %.3f]\n', params(4:6));
fprintf('  Major radius: %.3f\n', params(7));
fprintf('  Minor radius: %.3f\n', params(8));

generate_torus_mesh_off(params, output_file);
fprintf('\nTorus mesh saved to: %s\n', output_file);
end


function generate_torus_mesh_off(params, filename)
center = params(1:3);
axis = params(4:6);
R = params(7); 
r = params(8); 

nu = 64; 
nv = 32; 

u = linspace(0, 2*pi, nu);
v = linspace(0, 2*pi, nv);
[U, V] = meshgrid(u, v);

X_local = (R + r * cos(V(:))) .* cos(U(:));
Y_local = (R + r * cos(V(:))) .* sin(U(:));
Z_local = r * sin(V(:));

z_axis = [0; 0; 1];
axis_col = axis(:);

if abs(dot(z_axis, axis_col) - 1) < 1e-6
    rot_matrix = eye(3);
elseif abs(dot(z_axis, axis_col) + 1) < 1e-6
    rot_matrix = -eye(3);
    rot_matrix(1,1) = 1;
else
    k = cross(z_axis, axis_col);
    k = k / norm(k);
    K = [0, -k(3), k(2); k(3), 0, -k(1); -k(2), k(1), 0];
    theta = acos(dot(z_axis, axis_col));
    rot_matrix = eye(3) + sin(theta) * K + (1 - cos(theta)) * (K * K);
end

vertices = [X_local, Y_local, Z_local];
vertices = (rot_matrix * vertices')' + center;

faces = [];
for i = 1:nv-1
    for j = 1:nu-1
        v1 = (i-1)*nu + j;
        v2 = (i-1)*nu + j + 1;
        v3 = i*nu + j + 1;
        v4 = i*nu + j;

        faces(end+1, :) = [v1, v2, v3];
        faces(end+1, :) = [v1, v3, v4];
    end
end

for i = 1:nv-1
    v1 = (i-1)*nu + nu;
    v2 = (i-1)*nu + 1;
    v3 = i*nu + 1;
    v4 = i*nu + nu;

    faces(end+1, :) = [v1, v2, v3];
    faces(end+1, :) = [v1, v3, v4];
end

for j = 1:nu-1
    v1 = (nv-1)*nu + j;
    v2 = (nv-1)*nu + j + 1;
    v3 = j + 1;
    v4 = j;

    faces(end+1, :) = [v1, v2, v3];
    faces(end+1, :) = [v1, v3, v4];
end

v1 = nv*nu;
v2 = (nv-1)*nu + 1;
v3 = 1;
v4 = nu;
faces(end+1, :) = [v1, v2, v3];
faces(end+1, :) = [v1, v3, v4];

write_off_file(filename, vertices, faces);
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
