function out = localBulge(img, center, r, s)
s = min(max(s, -0.5), 0.5);
[H, W, C] = size(img);
x1 = max(1, floor(center(1) - r));  x2 = min(W, ceil(center(1) + r));
y1 = max(1, floor(center(2) - r));  y2 = min(H, ceil(center(2) + r));
if x1 >= x2 || y1 >= y2, return; end
[X, Y] = meshgrid(x1:x2, y1:y2);
d2 = (X - center(1)).^2 + (Y - center(2)).^2;
f = max(0, 1 - d2 / r^2).^2;
sourceX = center(1) + (X - center(1)) .* (1 - s * f);
sourceY = center(2) + (Y - center(2)) .* (1 - s * f);
for c = 1:C
    updated = interp2(img(:,:,c), sourceX, sourceY, 'linear');
    previous = img(y1:y2, x1:x2, c);
    updated(isnan(updated)) = previous(isnan(updated));
    out(y1:y2, x1:x2, c) = updated;
end
end
