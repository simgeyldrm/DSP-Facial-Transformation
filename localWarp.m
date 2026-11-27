function out = localWarp(img, center, displacement, r)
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
