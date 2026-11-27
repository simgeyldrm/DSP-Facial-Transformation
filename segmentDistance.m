function d = segmentDistance(X, Y, p1, p2)
% Compute each pixel's distance to the finite line segment p1-p2.
% Clamp the projection to [0,1] so it remains on the segment.
v = p2 - p1;
t = ((X - p1(1)) * v(1) + (Y - p1(2)) * v(2)) / (v * v');
t = min(max(t, 0), 1);
d = hypot(X - (p1(1) + t * v(1)), Y - (p1(2) + t * v(2)));
end
