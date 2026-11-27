function mask = skinMask(img)
ycc = rgb2ycbcr(im2uint8(img));
Cb = double(ycc(:,:,2));
Cr = double(ycc(:,:,3));
mask = (Cb >= 77) & (Cb <= 127) & (Cr >= 133) & (Cr <= 173);
mask = imopen(mask, strel('disk', 3, 0));
mask = imfill(mask, 'holes');
end
