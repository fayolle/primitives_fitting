% Generate test data on a sphere 
function generate_sphere_test_data(filename, noise_level)
if nargin < 2, noise_level = 0.01; end

true_center = [1.5, -2.0, 3.5];
true_radius = 2.5;
n_points = 1000;
points = fibonacci_sphere(n_points);

points = points * true_radius + true_center;
points = points + noise_level * randn(size(points));

save(filename, 'points', '-ascii');

fprintf('Generated sphere test data with %d points\n', n_points);
end


function points = fibonacci_sphere(n)
points = zeros(n, 3);
phi = (1 + sqrt(5)) / 2;  

for i = 1:n
    theta = 2 * pi * i / phi;
    z = 1 - (2 * i - 1) / n;
    radius = sqrt(1 - z^2);

    points(i, 1) = radius * cos(theta);
    points(i, 2) = radius * sin(theta);
    points(i, 3) = z;
end
end
