function mask = skinMask(img)
% Estimate skin pixels using fixed YCbCr chroma thresholds.
% Cb: 77..127, Cr: 133..173 on the uint8 representation.
% Clean small components and fill holes; thresholds are lighting-dependent.
ycc = rgb2ycbcr(im2uint8(img));
Cb = double(ycc(:,:,2));
Cr = double(ycc(:,:,3));
mask = (Cb >= 77) & (Cb <= 127) & (Cr >= 133) & (Cr <= 173);
mask = imopen(mask, strel('disk', 3, 0));
mask = imfill(mask, 'holes');
end
