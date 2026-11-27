function out = localWarp(img, center, displacement, r)
% Move image content around center by displacement = [dx dy] (FR4).
% Falloff f(d) = max(0, 1-d^2/r^2)^2; unchanged outside radius r.
% Clamp displacement magnitude to half the radius to limit artifacts.
% Use backward mapping with interp2 linear interpolation; retain original
% pixels when mapped coordinates fall outside the image.
out = img;
[H, W, C] = size(img);

magnitude = norm(displacement);
if magnitude > 0.5 * r
    displacement = displacement * (0.5 * r / magnitude);
end

x1 = max(1, floor(center(1) - r));  x2 = min(W, ceil(center(1) + r));
y1 = max(1, floor(center(2) - r));  y2 = min(H, ceil(center(2) + r));
if x1 >= x2 || y1 >= y2, return; end
[X, Y] = meshgrid(x1:x2, y1:y2);

d2 = (X - center(1)).^2 + (Y - center(2)).^2;
f = max(0, 1 - d2 / r^2).^2;

sourceX = X - displacement(1) * f;
sourceY = Y - displacement(2) * f;

for c = 1:C
    updated = interp2(img(:,:,c), sourceX, sourceY, 'linear');
    previous = img(y1:y2, x1:x2, c);
    updated(isnan(updated)) = previous(isnan(updated));
    out(y1:y2, x1:x2, c) = updated;
end
end
