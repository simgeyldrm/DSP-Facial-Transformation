function out = gaussianBlur(img, sigma)
% Apply a Gaussian filter to each image channel using replicated borders.
filterSize = 2*ceil(3*sigma) + 1;
filterKernel = fspecial('gaussian', filterSize, sigma);
out = imfilter(img, filterKernel, 'replicate');
end
