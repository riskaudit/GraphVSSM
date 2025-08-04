function out = nanfilter2(img, h, varargin)
    % Create mask of non-NaN values
    mask = img>0;
    
    % Replace NaNs with zero (or any placeholder)
    img_filled = img;
    img_filled(~mask) = 0;
    
    % Convolve image and mask
    filtered = imfilter(img_filled, h, varargin{:});
    weight = imfilter(double(mask), h, varargin{:});
    
    % Avoid division by zero
    weight(weight == 0) = NaN;
    
    % Normalize
    out = filtered ./ weight;
end