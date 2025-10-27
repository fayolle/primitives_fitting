function generate_cone_test_data(filename, noise_level)
    if nargin < 2, noise_level = 0.01; end
    
    % cone parameters
    true_apex = [0, 0, 0];
    true_axis = [0.3, 0.4, 0.9];
    true_axis = true_axis / norm(true_axis);
    true_angle = deg2rad(25);      
    n_points = 1000;   
    h = 0.5 + 4 * rand(n_points, 1);     
    theta = 2 * pi * rand(n_points, 1);
    
    [u, v] = create_orthonormal_basis(true_axis);
    
    points = zeros(n_points, 3);
    for i = 1:n_points
        r = h(i) * tan(true_angle);
        pos = true_apex + h(i) * true_axis' + r * (cos(theta(i)) * u' + sin(theta(i)) * v');
        points(i, :) = pos;
    end
    
    points = points + noise_level * randn(size(points));
    
    save(filename, 'points', '-ascii');    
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
