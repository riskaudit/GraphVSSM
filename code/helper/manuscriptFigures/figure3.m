%% Initialize
clear all
close all
clc

%% OE/TE - BP
parentDir = "./output/";
data_OEBP = readgeoraster(parentDir+"QC_GSED_GraphVSSM_OETE/OE_BP.tif");
data_TEBP = readgeoraster(parentDir+"QC_GSED_GraphVSSM_OETE/TE_BP.tif");

mask = data_TEBP(:,:,1)>0;
data_TEBP = data_TEBP.*mask;
tmp2 = [];
for iyr = 1:15
    tmp = data_TEBP(:,:,iyr);
    tmp2 = [tmp2; sum(tmp(find(mask))>=0.5)./sum(tmp(find(mask))>0)];
end

mask = data_OEBP(:,:,1)>0;
data_OEBP = data_OEBP.*mask;
tmp3 = [];
for iyr = 1:6
    tmp = data_OEBP(:,:,iyr);
    tmp3 = [tmp3; sum(tmp(find(mask))>=0.5)./sum(tmp(find(mask))>0)];
end

fig = figure(1); clf
ax = axes('Parent', fig);
plot(2016:2021, tmp3, 'Marker', "*", 'LineWidth',1.5)
hold on
plot(2016:2030, tmp2, 'Marker', "o", 'LineWidth',1.5)
grid on
xlim([2015 2031]); 
xticks(2016:2030)
xtickangle(45)
ylabel({'Percentage of pixels','with values over 50%'})
ylim([0.58 0.64]); 
ytickVals = 0.58:0.01:0.64;
yticks(ytickVals);
yticklabels(compose('%.2f', ytickVals));  % Force two decimal places
legend('OE', 'TE', 'Location', 'southeast');
set(ax, 'FontSize', 14);
savefig(fig,'AAAI_fig52a.fig');


%% OE/TE - BH
data_OEBH = readgeoraster(parentDir+"QC_GSED_GraphVSSM_OETE/OE_BH.tif");
data_TEBH = readgeoraster(parentDir+"QC_GSED_GraphVSSM_OETE/TE_BH.tif");

mask = data_TEBH(:,:,1)>0;
data_TEBH = data_TEBH.*mask;
tmp2 = [];
for iyr = 1:15
    tmp = data_TEBH(:,:,iyr).*(data_TEBP(:,:,iyr)>=0.5);
    tmp = tmp(find(tmp));
    tmp2 = [tmp2; mean(tmp)];
end

mask = data_OEBH(:,:,1)>0;
data_OEBH = data_OEBH.*mask;
tmp3 = [];
for iyr = 1:6
    tmp = data_OEBH(:,:,iyr).*(data_OEBP(:,:,iyr)>=0.5);
    tmp = tmp(find(tmp));
    tmp3 = [tmp3; mean(tmp)];
end

fig = figure(2); clf
ax = axes('Parent', fig);
plot(2016:2021, tmp3, 'Marker', "*", 'LineWidth',1.5)
hold on
plot(2016:2030, tmp2, 'Marker', "o", 'LineWidth',1.5)
grid on
xlim([2015 2031]); 
xticks(2016:2030)
xtickangle(45)
ylabel("Mean Building Height (m)")
ylim([5.4 5.9]); 
legend('OE', 'TE', 'Location', 'southeast');
set(ax, 'FontSize', 14);
savefig(fig,'AAAI_fig52b.fig');

%% OV/TV
v = [ "C1"; "C2"; "C4"; "CHB"; "CWS"; "MWS"; ...
      "N"; "PC2"; "RM1"; "RM2"; "S1"; "S2"; ...
      "S3"; "S4"; "URA"; "URM"; "W1"; "W2"; "W3"];

tmp = readgeoraster(parentDir+"QC_GSED_GraphVSSM_OVTV/OV_C1.tif");
dataOV = zeros(size(tmp,1),size(tmp,2),15,numel(v));
dataTV = zeros(size(tmp,1),size(tmp,2),15,numel(v));

for iv = 1:numel(v)
    dataOV(:,:,:,iv) = readgeoraster(parentDir+"QC_GSED_GraphVSSM_OVTV/OV_"+string(v(iv))+".tif");
    dataTV(:,:,:,iv) = readgeoraster(parentDir+"QC_GSED_GraphVSSM_OVTV/TV_"+string(v(iv))+".tif");
end

data_prior = zeros(size(tmp,1),size(tmp,2),numel(v));
for iv = 1:numel(v)
    data_prior(:,:,iv) = readgeoraster(parentDir+"QC_GSED_GraphVSSM_PRIOR/prior_"+string(v(iv))+".tif");
end

mask = data_TEBH(:,:,1);
[X, Y, Z] = size(data_prior);
data_A = reshape(data_prior, [], Z);

tmpOV = [];
for iyr = 1:15

    iyr

    data_B = reshape(dataOV(:,:,iyr,:), [], Z);
    mask_vec = reshape(mask>0, [], 1);
    
    data_A(data_A <= 1e-6) = 1e-6;
    data_B(data_B <= 1e-6) = 1e-6;
    
    data_A = data_A ./ sum(data_A, 2);
    data_B = data_B ./ sum(data_B, 2);
    
    log_A = log(data_A);
    log_B = log(data_B);
    
    clr_A = log_A - mean(log_A, 2);
    clr_B = log_B - mean(log_B, 2);
    
    diff = clr_A - clr_B;
    dist = sqrt(sum(diff.^2, 2));
    
    dist_masked = dist(mask_vec);
    
    dist_img = NaN(X*Y, 1);
    dist_img(mask_vec) = dist_masked;
    dist_img = reshape(dist_img, X, Y);
    
    % Plot
    % imagesc(dist_img); axis image; colorbar;
    % title('Aitchison distance (masked)');

    tmpOV = [tmpOV; mean(dist_masked(dist_masked>0.005))];

end

tmpTV = [];
for iyr = 1:15

    iyr

    data_B = reshape(dataTV(:,:,iyr,:), [], Z);
    mask_vec = reshape(mask>0, [], 1);
    
    data_A(data_A <= 1e-6) = 1e-6;
    data_B(data_B <= 1e-6) = 1e-6;
    
    data_A = data_A ./ sum(data_A, 2);
    data_B = data_B ./ sum(data_B, 2);
    
    log_A = log(data_A);
    log_B = log(data_B);
    
    clr_A = log_A - mean(log_A, 2);
    clr_B = log_B - mean(log_B, 2);
    
    diff = clr_A - clr_B;
    dist = sqrt(sum(diff.^2, 2));
    
    dist_masked = dist(mask_vec);
    
    dist_img = NaN(X*Y, 1);
    dist_img(mask_vec) = dist_masked;
    dist_img = reshape(dist_img, X, Y);
    
    % Plot
    % imagesc(dist_img); axis image; colorbar;
    % title('Aitchison distance (masked)');

    tmpTV = [tmpTV; mean(dist_masked(dist_masked>0.005))];

end

fig = figure(3); clf
ax = axes('Parent', fig);
plot(2016:2030, tmpOV, 'Marker', "*", 'LineWidth',1.5)
hold on
plot(2016:2030, tmpTV, 'Marker', "o", 'LineWidth',1.5)
grid on
xlim([2015 2031]); 
xticks(2016:2030)
xtickangle(45)
ylabel("Mean Aitchison distance")
ylim([13.6 14.0]); 
ytickVals = 13.6:0.1:14;
yticks(ytickVals);
yticklabels(compose('%.1f', ytickVals));  % Force two decimal places
legend('OV', 'TV', 'Location', 'southeast');
set(ax, 'FontSize', 14);
savefig(fig,'AAAI_fig52c.fig');