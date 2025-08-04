%% Initialize
clear all
close all
clc

%%
country_list = [
    "AFG", "AGO", "BDI", "BEN", "BFA", "BGD", "BTN", "CAF", "COD", "COM", ...
    "DJI", "ERI", "ETH", "GIN", "GMB", "GNB", "HTI", "KHM", "LAO", ...
    "LBR", "LSO", "MDG", "MLI", "MMR", "MOZ", "MRT", "MWI", "NER", "NPL", ...
    "RWA", "SDN", "SEN", "SLB", "SLE", "SOM", "SSD", "STP", "TCD", "TGO", ...
    "TLS", "TUV", "TZA", "UGA", "VUT", "YEM", "ZMB"
];
AD = zeros(length(1975:5:2030),numel(country_list));
for icountry = 1:length(country_list)
    %%
    tic
    country         = country_list(icountry);
    listing         = struct2table(dir("/Volumes/Elements/METEOR25D/"+country+"/IN/METEOR"));
    fp_label        = string(listing.name(listing.isdir==0));
    fp_label        = erase(fp_label, ".tif");
    fp_label(fp_label==".DS_Store") = [];
    fp_label = fp_label(~startsWith(fp_label, '._'));

    tmpPrior = [];
    for i = 1:length(fp_label)
        tmpPrior = cat(3, tmpPrior,...
              readgeoraster("/Volumes/Elements/METEOR25D/"+country+"/ZV/"+string(fp_label(i))+".tif"));
    end
    tmpPrior = tmpPrior./sum(tmpPrior,3);
    tmpPrior(isnan(tmpPrior)) = 0;
    disp(['Finished Loading Prior:', country, toc])

    %%
    [X, Y, Z] = size(tmpPrior);
    data_A = reshape(tmpPrior, [], Z);
    data_A(data_A <= 1e-6) = 1e-6;
    data_A = data_A ./ sum(data_A, 2);
    log_A = log(data_A);
    clr_A = log_A - mean(log_A, 2);
    clear tmpPrior data_A log_A
    for yr = 1975:5:2030
        tic
        tmp = [];
        for i = 1:length(fp_label)
            tmp = cat(3, tmp,...
                      readgeoraster("/Volumes/Elements/METEOR25D/"+country+"/OUT/GHSV/"+string(yr)+"_"+string(fp_label(i))+".tif", OutputType="single"));
            disp(['Loading Posterior', country, yr, fp_label(i)])
        end

        mask = readgeoraster("/Volumes/Elements/METEOR25D/"+country+"/ZE/"+string(yr)+".tif");

        data_B = reshape(tmp, [], Z);
        clear tmp
        mask_vec = reshape(mask>0, [], 1);
        clear mask

        data_B(data_B <= 1e-6) = 1e-6;
        data_B = data_B ./ sum(data_B, 2);
        log_B = log(data_B);
        clear data_B
        
        clr_B = log_B - mean(log_B, 2);
        clear log_B

        diff = clr_A - clr_B;
        clear clr_B
        dist = sqrt(sum(diff.^2, 2));
        clear diff

        dist_masked = dist(mask_vec);
        clear dist mask_vec

        AD((yr-1975)/5+1,icountry) = mean(dist_masked(dist_masked>0.005));
        disp(['Finished Calculating AD:', yr, country, toc])
    end
end

save("METEOR25D_AD.mat", "AD","country_list")


fig = figure(1); clf
ax = axes('Parent', fig);

normAD = AD./AD(1,:);
imagesc(flipud(normAD)); axis image; 
colormap parula;
c = colorbar;
ticks = c.Ticks;                         
c.TickLabels = arrayfun(@(x) sprintf('%.2f', x), ticks, 'UniformOutput', false);
yticks(1:15); % 1 to 15
yticklabels(2030:-5:1975);
xticks(1:length(country_list));
xticklabels(country_list);
xtickangle(90);
grid off
hold on;
[nRows, nCols] = size(normAD);

for r = 0:nRows
    yline(r + 0.5, 'Color', [0 0 0], 'LineWidth', 0.5);
end
for c = 0:nCols
    xline(c + 0.5, 'Color', [0 0 0], 'LineWidth', 0.5);
end

hold off;
set(gca, 'TickLength', [0 0]);
set(gca, 'XAxisLocation', 'top');

set(ax, 'FontSize', 14);
savefig(fig,'AAAI_fig51.fig');