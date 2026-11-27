function mask = ellipseMask(H, W, center, radius)
% Create an H-by-W logical ellipse mask.
% center = [x y]; radius = [horizontalRadius verticalRadius].
[X, Y] = meshgrid(1:W, 1:H);
mask = ((X - center(1)) / radius(1)).^2 + ((Y - center(2)) / radius(2)).^2 <= 1;
end
