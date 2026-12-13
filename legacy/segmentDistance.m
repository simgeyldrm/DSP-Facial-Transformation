function d = segmentDistance(X, Y, p1, p2)
v = p2 - p1;
t = ((X - p1(1)) * v(1) + (Y - p1(2)) * v(2)) / (v * v');
t = min(max(t, 0), 1);
d = hypot(X - (p1(1) + t * v(1)), Y - (p1(2) + t * v(2)));
end
