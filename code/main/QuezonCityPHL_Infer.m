%% ALL: Initialize
clear all
close all
clc

%% ALL: Load AI Model Parameters
load("./gnn/1-QuezonCityPHL/GraphVSSM_OEparameters.mat","pOE_decoder","pOE_encoder")
load("./gnn/1-QuezonCityPHL/GraphVSSM_TEparameters.mat","pTE_decoder","pTE_encoder")
load("./gnn/1-QuezonCityPHL/GraphVSSM_OVparameters.mat", "pOV_decoder","pOV_encoder")
load("./gnn/1-QuezonCityPHL/GraphVSSM_TVparameters.mat","pTV_decoder","pTV_encoder")

%% ALL: Time-stamped Directory
dateTimeStr = datestr(datetime('now'), 'yyyy-mm-dd_HH-MM-SS');
dirName = ['output/' dateTimeStr];
[~,~] = mkdir(dirName);

%% ALL: Load Training coefficients
fp_tile         = "data/TILES/";
tsz             = 48;
fp_brgyID       = fp_tile + "brgyBoundary_10m/";
listing         = struct2table(dir(fp_brgyID));
fn              = string(listing.name(listing.isdir==0)); fn = fn(endsWith(fn, 'tif'));
fp_EO           = ["R", "G", "B", "B8_NIR", "B11_SWIR1"];
fp_aux_line     = "utility_lines_distance_from_" + ["roadsecondary" ; "roadprimary"; "roadothers"];
fp_Z_e          = "v3_10m" + [""; "_stddev"; "_numValid50cmPixels"];
fp_Xlabels      = [fp_EO'; "NDVI"; "NDBI"; "NDWI"; "BAEI"; "UI"; "NUACI"]';
fp_ALLlabels    = [fp_Xlabels'; "ROADS"]';
T = readtable(fp_tile + "2025-05-04_08-33-34_datasplit.csv");
fnTrain = fn(T.train==1);

[~, ~, ~, ~, mu_pTrain, sigma_pTrain, wTrain, ~, muXTrain, sigsqXTrain, minXNormTrain, maxXNormTrain, ...
~, w_pTrain, w_mu_pTrain, w_sigma_pTrain, logminZe3, ~, ~, Q1wTrain, Q1w_mu_pTrain, Q1w_sigma_pTrain, maxZef] = ...
prepareData(tsz, fp_EO, fnTrain, fp_brgyID, fp_tile, fp_aux_line, fp_Z_e, 1, [], [], [], [], [], [], [], [], []); toc
sum_wTrain = sum(wTrain);
sum_w_pTrain = sum(w_pTrain./min(w_pTrain));
sum_w_mu_pTrain = sum(w_mu_pTrain);
sum_w_sigma_pTrain = sum(w_sigma_pTrain);

%% ALL: Prepare Inputs for Inference: 811 s = 13.5 min
fp_tile         = "output/TILES/";
tsz             = 48;
fp_brgyID       = fp_tile + "brgyBoundary_10m/";
listing         = struct2table(dir(fp_brgyID));
fn              = string(listing.name(listing.isdir==0));
fn              = fn(endsWith(fn, 'tif'));

tic
train = 0;
[aX0Infer, XInferNormMinMax, mapRInfer, IndexInfer, mu_pInfer, sigma_pInfer, wInfer, ...
Z_e_flattenInfer, ~, ~, ~, ~, p_binomialInfer, w_pInfer, w_mu_pInfer, w_sigma_pInfer, ~, ...
fID_flattenInfer, year_e_flattenInfer, ~, ~, ~, ~] = ...
prepareData(tsz, fp_EO, fn, fp_brgyID, fp_tile, fp_aux_line, fp_Z_e, ...
train, logminZe3, minXNormTrain, maxXNormTrain, muXTrain, ...
sigsqXTrain, Q1wTrain, Q1w_mu_pTrain, Q1w_sigma_pTrain, maxZef);
toc

%% ALL: Map Reference
latLimitsAll = [];
lonLimitsAll = [];
for i = 1:length(mapRInfer)
    latLimitsAll = [latLimitsAll; mapRInfer{i}.LatitudeLimits];
    lonLimitsAll = [lonLimitsAll; mapRInfer{i}.LongitudeLimits];
end
latLimits = [min(latLimitsAll(:,1)), max(latLimitsAll(:,2))];
lonLimits = [min(lonLimitsAll(:,1)), max(lonLimitsAll(:,2))];
cellLat = mapRInfer{1}.CellExtentInLatitude;
cellLon = mapRInfer{1}.CellExtentInLongitude;
rasterSize = ceil([(latLimits(2) - latLimits(1)) / cellLat, ...
                   (lonLimits(2) - lonLimits(1)) / cellLon]);
Rout = georefcells(latLimits, lonLimits, rasterSize);
Rout.ColumnsStartFrom = 'north';
cropSize = 4;

%% OE: Map (T=2021): 160s
numTiles = 65;
numBatches = 43;
bG = reshape(1:length(fn), numTiles, numBatches);
for yr = 2016:2021
    accumImage = zeros([rasterSize';5]');
    countImage = zeros([rasterSize';5]');
    for ibatch = 1:numBatches
        disp(["OE", yr, ibatch, numBatches])
        xfn = bG(:,ibatch);
        iMB = find(ismember(fID_flattenInfer, xfn) & ismember(year_e_flattenInfer, yr));
                
        [q_binomial, ~, theta, muT_q, sigmaT_q, sampled_height] = ...
                            encoderOE(pOE_encoder, XInferNormMinMax(iMB,:), aX0Infer(iMB,iMB), 0.5, ...
                            min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain));
        for ifn = 1:length(xfn)

            lat = mapRInfer{xfn(ifn)}.LatitudeLimits(2);   % north
            lon = mapRInfer{xfn(ifn)}.LongitudeLimits(1);  % west
            [rowStart, colStart] = geographicToDiscrete(Rout, lat, lon);
            rowStart = round(rowStart);
            colStart = round(colStart);
            rowEnd = rowStart + tsz - 1;
            colEnd = colStart + tsz - 1;

            idx = find((...
                (year_e_flattenInfer(iMB,:)==yr) & ...
                (fID_flattenInfer(iMB,:)==xfn(ifn)))==1);
            if size(idx,1) ~= tsz*tsz
                tmp1 = zeros(tsz, tsz);
                tmp2 = zeros(tsz, tsz);
                tmp3 = zeros(tsz, tsz);
                tmp4 = zeros(tsz, tsz);
                tmp5 = zeros(tsz, tsz);
                tmp1(IndexInfer{xfn(ifn)}) = extractdata(q_binomial(idx));
                tmp2(IndexInfer{xfn(ifn)}) = extractdata(muT_q(idx)).*(max(mu_pTrain)-min(mu_pTrain))+min(mu_pTrain);
                tmp3(IndexInfer{xfn(ifn)}) = extractdata(sigmaT_q(idx)).*(max(sigma_pTrain)-min(sigma_pTrain))+min(sigma_pTrain);
                tmp4(IndexInfer{xfn(ifn)}) = extractdata(sampled_height(idx));
                tmp5(IndexInfer{xfn(ifn)}) = extractdata(theta(idx));
            else
                tmp1 = reshape(extractdata(q_binomial(idx)), tsz, tsz); 
                tmp2 = reshape(extractdata(muT_q(idx)).*(max(mu_pTrain)-min(mu_pTrain))+min(mu_pTrain), tsz, tsz);
                tmp3 = reshape(extractdata(sigmaT_q(idx)).*(max(sigma_pTrain)-min(sigma_pTrain))+min(sigma_pTrain), tsz, tsz); 
                tmp4 = reshape(extractdata(sampled_height(idx)), tsz, tsz);
                tmp5 = reshape(extractdata(theta(idx)), tsz, tsz);
            end
            tile = cat(3,tmp1,tmp2,tmp3,tmp4,tmp5);

            accumImage((rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) = ...
                       accumImage(...
                       (rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) + ...
                       tile(...
                       (1+cropSize):(tsz-cropSize), ...
                       (1+cropSize):(tsz-cropSize),: ...
                       );
            countImage((rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) = ...
                       countImage(...
                       (rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) + 1;


        end
    end
    countImage(countImage == 0) = 1;
    mergedImage = accumImage ./ countImage;
    geotiffwrite(string(dirName)+'/OE_BP_'+string(yr)+'.tif', ...
        mergedImage(:,:,1), Rout);  
    geotiffwrite(string(dirName)+'/OE_mBH_'+string(yr)+'.tif', ...
        mergedImage(:,:,2), Rout); % if mLNBH, log((mergedImage(:,:,2).^2)./(sqrt((mergedImage(:,:,2).^2)+(mergedImage(:,:,3).^2)))), Rout); 
    geotiffwrite(string(dirName)+'/OE_sBH_'+string(yr)+'.tif', ...
        mergedImage(:,:,3), Rout); % if sLNBH, sqrt(log(1+((mergedImage(:,:,3)./mergedImage(:,:,2)).^2)))
    geotiffwrite(string(dirName)+'/OE_BH_'+string(yr)+'.tif', ...
        mergedImage(:,:,4), Rout); 
    geotiffwrite(string(dirName)+'/OE_tBP_'+string(yr)+'.tif', ...
            mergedImage(:,:,5), Rout);  
end

%% TE: Preprocessed OE4TE: 900s or 15min
numTiles = 65;
numBatches = 43;
bG = reshape(1:length(fn), numTiles, numBatches);
OE.BP.Infer = zeros([tsz, tsz, length(fn), 2021-2016+1]);
OE.tBP.Infer = zeros([tsz, tsz, length(fn), 2021-2016+1]);
OE.BHTMM.Infer = zeros([tsz, tsz, length(fn), 2021-2016+1]);
OE.sBHTMM.Infer = zeros([tsz, tsz, length(fn), 2021-2016+1]);
OE.mBHTMM.Infer = zeros([tsz, tsz, length(fn), 2021-2016+1]);
OE.XprimeTMM.Infer = zeros([tsz, tsz, length(fn), 2021-2016+1, 12]);
bG = reshape(1:length(fn), numTiles, numBatches);
for ibatch = 1:numBatches
    ibatch
    xfn = bG(:,ibatch);
    iMB = find(ismember(fID_flattenInfer, xfn));
    [q_binomial, ~, theta, muT_q, sigmaT_q, sampled_height] = ...
        encoderOE(pOE_encoder, XInferNormMinMax(iMB,:), aX0Infer(iMB,iMB), 0.5, ...
                  min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain));
    [sampled_X_prime] = decoderOE(pOE_decoder, aX0Infer(iMB,iMB), [q_binomial sampled_height q_binomial.*sampled_height]);

    uniqueFID = unique(fID_flattenInfer(iMB,:));
    uniqueYR  = unique(year_e_flattenInfer(iMB,:)); 
    for i = 1:length(uniqueFID)
        for j = 1:length(uniqueYR)
            idx         = (fID_flattenInfer(iMB,:)==uniqueFID(i)) & (year_e_flattenInfer(iMB,:)==uniqueYR(j));
            indices     = IndexInfer{uniqueFID(i)};
            [row,col]   = ind2sub([48 48],indices);
            idx4Da      = sub2ind(size(OE.BP.Infer), ...
                             row, ...
                             col, ...
                             repmat(uniqueFID(i),numel(row),1), ...
                             repmat(uniqueYR(j)-2015,numel(row),1));
            OE.BP.Infer(idx4Da) = extractdata(q_binomial(idx));
            OE.tBP.Infer(idx4Da) = extractdata(theta(idx));
            OE.BHTMM.Infer(idx4Da) = (log(extractdata(sampled_height(idx)))-min(mu_pTrain))./(max(mu_pTrain)-min(mu_pTrain));
            OE.sBHTMM.Infer(idx4Da) = extractdata(sigmaT_q(idx));
            OE.mBHTMM.Infer(idx4Da) = extractdata(muT_q(idx));
        end
    end
    for i = 1:length(uniqueFID)
        for j = 1:length(uniqueYR)
            for k = 1:12
                idx         = (fID_flattenInfer(iMB,:)==uniqueFID(i)) & (year_e_flattenInfer(iMB,:)==uniqueYR(j));
                indices     = IndexInfer{uniqueFID(i)};
                [row,col]   = ind2sub([48 48],indices);
                idx5Da      = sub2ind(size(OE.XprimeTMM.Infer), ...
                                 row, ...
                                 col, ...
                                 repmat(uniqueFID(i),numel(row),1), ...
                                 repmat(uniqueYR(j)-2015,numel(row),1), ...
                                 repmat(k,numel(row),1) );
                OE.XprimeTMM.Infer(idx5Da) = extractdata(sampled_X_prime(idx,k));
            end
        end
    end

end

%% TE: Output TE: 28.2min
T = 2030;
weight = 1./(1:(T-2016+1));
numTiles = 65;
numBatches = 43;
bG = reshape(1:length(fn), numTiles, numBatches);

sizeOutput = [size(OE.BP.Infer)'; (T-2016+1)]'; 
sizeOutput(4) = (T-2016+1);
sizeOutput(3) = numTiles;
tmp = cell(1,1); tmp(:) = {zeros(sizeOutput)};
output.BP.Infer = tmp; output.wBP.Infer = tmp;
output.tBP.Infer = tmp; output.wtBP.Infer = tmp;
output.BH.Infer = tmp; output.wBH.Infer = tmp;
output.mBH.Infer = tmp; output.wmBH.Infer = tmp;
output.sBH.Infer = tmp; output.wsBH.Infer = tmp;
tmp = cell(numBatches,1); 
TE.BP.Infer = tmp;
TE.tBP.Infer = tmp;
TE.BH.Infer = tmp;
TE.mBH.Infer = tmp;
TE.sBH.Infer = tmp;

sizeOutput = [size(OE.XprimeTMM.Infer)'; (T-2016+1)]';
sizeOutput(4) = (T-2016+1);
sizeOutput(3) = numTiles;
tmp = cell(1,1); tmp(:) = {zeros(sizeOutput)};
output.Xp.Infer = tmp; output.wXp.Infer = tmp;
output.rXp.Infer = tmp; output.wrXp.Infer = tmp;
tmp = cell(numBatches,1); 
TE.XprimeTMM.Infer = tmp;

for iB = 1:numBatches
    iB

    sizeOutput = [size(OE.BP.Infer)'; (T-2016+1)]'; 
    sizeOutput(4) = (T-2016+1);
    sizeOutput(3) = numTiles;
    tmp = cell(1,1); tmp(:) = {zeros(sizeOutput)};
    output.BP.Infer = tmp; output.wBP.Infer = tmp;
    output.tBP.Infer = tmp; output.wtBP.Infer = tmp;
    output.BH.Infer = tmp; output.wBH.Infer = tmp;
    output.mBH.Infer = tmp; output.wmBH.Infer = tmp;
    output.sBH.Infer = tmp; output.wsBH.Infer = tmp;
    sizeOutput = [size(OE.XprimeTMM.Infer)'; (T-2016+1)]';
    sizeOutput(4) = (T-2016+1);
    sizeOutput(3) = numTiles;
    tmp = cell(1,1); tmp(:) = {zeros(sizeOutput)};
    output.Xp.Infer = tmp; output.wXp.Infer = tmp;
    output.rXp.Infer = tmp; output.wrXp.Infer = tmp;

    xfn = bG(:,iB);
    ibatch = 1;
    
    for ifn = 1:length(xfn)
        
        
        if length(IndexInfer{xfn(ifn)}) > 1

            output.BP.Infer{ibatch,1}(:,:,ifn,1:6,1) = OE.BP.Infer(:,:,xfn(ifn),:);
            output.wBP.Infer{ibatch,1}(:,:,ifn,1:6,1) = weight(1);
            output.tBP.Infer{ibatch,1}(:,:,ifn,1:6,1) = OE.tBP.Infer(:,:,xfn(ifn),:);
            output.wtBP.Infer{ibatch,1}(:,:,ifn,1:6,1) = weight(1);
            output.BH.Infer{ibatch,1}(:,:,ifn,1:6,1) = exp(OE.BHTMM.Infer(:,:,xfn(ifn),:).*(max(mu_pTrain)-min(mu_pTrain))+min(mu_pTrain));
            output.wBH.Infer{ibatch,1}(:,:,ifn,1:6,1) = weight(1);
            output.Xp.Infer{ibatch,1}(:,:,ifn,1:6,:,1) = OE.XprimeTMM.Infer(:,:,xfn(ifn),:,:);
            output.wXp.Infer{ibatch,1}(:,:,ifn,1:6,:,1) = weight(1);

            output.mBH.Infer{ibatch,1}(:,:,ifn,1:6,1) = OE.mBHTMM.Infer(:,:,xfn(ifn),:).*(max(mu_pTrain)-min(mu_pTrain))+min(mu_pTrain);
            output.wmBH.Infer{ibatch,1}(:,:,ifn,1:6,1) = weight(1);
            output.sBH.Infer{ibatch,1}(:,:,ifn,1:6,1) = OE.sBHTMM.Infer(:,:,xfn(ifn),:).*(max(sigma_pTrain)-min(sigma_pTrain))+min(sigma_pTrain);
            output.wsBH.Infer{ibatch,1}(:,:,ifn,1:6,1) = weight(1);

            LINind2     = IndexInfer{xfn(ifn)};
            [row,col]   = ind2sub([tsz tsz],LINind2);
    
            iMB = find(ismember(fID_flattenInfer, xfn(ifn)));
            aX = aX0Infer(iMB,iMB);
            OEBPTrain = OE.BP.Infer(:,:,xfn(ifn),:);
            OEtBPTrain = OE.tBP.Infer(:,:,xfn(ifn),:);
            OEBHTMMTrain = OE.BHTMM.Infer(:,:,xfn(ifn),:);
            OEsBHTMMTrain = OE.sBHTMM.Infer(:,:,xfn(ifn),:);
            OEmBHTMMTrain = OE.mBHTMM.Infer(:,:,xfn(ifn),:);
            OEXprimeTMMTrain = OE.XprimeTMM.Infer(:,:,xfn(ifn),:,:);
            yr = year_e_flattenInfer(iMB);
            temp = 0.5; 
            mask = find(OEBPTrain>0);
            mask2 = find(OEXprimeTMMTrain>0);
            yr2 = repmat(yr,[12,1]);

            for step = 1:14
                if step == 1
                    [post_samp_BP{step}, post_theta{step}, post_samp_mBHTMM{step}, post_samp_sBHTMM{step}, post_samp_BH{step}]  = encoderTE(pTE_encoder, ...
                      OEBPTrain(mask(yr(yr<=(T-step+1))<=(T-step))), ...
                      OEtBPTrain(mask(yr(yr<=(T-step+1))<=(T-step))), ...
                      OEBHTMMTrain(mask(yr(yr<=(T-step+1))<=(T-step))), ...
                      OEmBHTMMTrain(mask(yr(yr<=(T-step+1))<=(T-step))), ...
                      OEsBHTMMTrain(mask(yr(yr<=(T-step+1))<=(T-step))), ...
                      reshape(OEXprimeTMMTrain(mask2(yr2(yr2<=(T-step+1))<=(T-step))),[length(mask(yr(yr<=(T-step+1))<=(T-step))),12]), ...
                      aX(yr(yr<=(T-step+1))<=(T-step), yr(yr<=(T-step+1))<=(T-step)), ...
                      temp, min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain));
                    [recon_q_binomial{step}, recon_sampled_heightTMinMax{step}, recon_sampled_X_primeTMinMax{step}] = ...
                                decoderTE(pTE_decoder, post_samp_BP{step}, post_samp_BH{step}, post_samp_BP{step}.*post_samp_BH{step},...
                                aX(yr(yr<=(T-step+1))<=(T-step), yr(yr<=(T-step+1))<=(T-step)) );
                else
                    post_samp_BP_INPUT = post_samp_BP{step-1}; 
                    post_samp_BH_INPUT = post_samp_BH{step-1};
                    post_tBP_INPUT = post_theta{step-1};
                    post_mean_BHTMM_INPUT = post_samp_mBHTMM{step-1};
                    post_sigma_BHTMM_INPUT = post_samp_sBHTMM{step-1};
                    
                    recon_sampled_X_primeTMinMax_INPUT = recon_sampled_X_primeTMinMax{step-1};
                    [post_samp_BP{step}, post_theta{step}, post_samp_mBHTMM{step}, post_samp_sBHTMM{step}, post_samp_BH{step}]  = encoderTE(pTE_encoder, ...
                      post_samp_BP_INPUT(yr(yr<=(T-step+1))<=(T-step+1)), ...
                      post_tBP_INPUT(yr(yr<=(T-step+1))<=(T-step+1)), ...
                      (log(post_samp_BH_INPUT(yr(yr<=(T-step+1))<=(T-step+1)))-min(mu_pTrain))./(max(mu_pTrain)-min(mu_pTrain)), ...
                      post_mean_BHTMM_INPUT(yr(yr<=(T-step+1))<=(T-step+1)), ...
                      post_sigma_BHTMM_INPUT(yr(yr<=(T-step+1))<=(T-step+1)), ...
                      reshape(recon_sampled_X_primeTMinMax_INPUT(yr2(yr2<=(T-step+1))<=(T-step+1)), [sum(yr(yr<=(T-step+1))<=(T-step+1)),12]), ...
                      aX(yr(yr<=(T-step+1))<=(T-step+1), yr(yr<=(T-step+1))<=(T-step+1)), ...
                      temp, min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain));
                    [recon_q_binomial{step}, recon_sampled_heightTMinMax{step}, recon_sampled_X_primeTMinMax{step}] = ...
                                decoderTE(pTE_decoder, post_samp_BP{step}, post_samp_BH{step}, post_samp_BP{step}.*post_samp_BH{step},...
                                aX(yr(yr<=(T-step+1))<=(T-step+1), yr(yr<=(T-step+1))<=(T-step+1)) );
                end

                idx6Da      = sub2ind(size(output.BP.Infer{ibatch,1}), ...
                                      repmat(row,(step<=9)*6+(step>9).*(15-step),1), ...
                                      repmat(col,(step<=9)*6+(step>9).*(15-step),1), ...
                                      repmat(ifn,numel(repmat(row,(step<=9)*6+(step>9).*(15-step),1)),1), ...
                                      repelem((step+1):(min(step+6,15)),numel(row))', ...
                                      repmat(step+1,numel(repmat(row,(step<=9)*6+(step>9).*(15-step),1)),1) );
                
                output.BP.Infer{ibatch,1}(idx6Da) = post_samp_BP{step}(1:length(idx6Da),1);
                output.tBP.Infer{ibatch,1}(idx6Da) = post_theta{step}(1:length(idx6Da),1);
                
                output.BH.Infer{ibatch,1}(idx6Da) = post_samp_BH{step}(1:length(idx6Da),1);
                output.mBH.Infer{ibatch,1}(idx6Da) = post_samp_mBHTMM{step}(1:length(idx6Da),1).*(max(mu_pTrain)-min(mu_pTrain))+min(mu_pTrain);
                output.sBH.Infer{ibatch,1}(idx6Da) = post_samp_sBHTMM{step}(1:length(idx6Da),1).*(max(sigma_pTrain)-min(sigma_pTrain))+min(sigma_pTrain);
                
                output.wBP.Infer{ibatch,1}(idx6Da) = weight(step+1);
                output.wtBP.Infer{ibatch,1}(idx6Da) = weight(step+1);
                output.wBH.Infer{ibatch,1}(idx6Da) = weight(step+1);
                output.wmBH.Infer{ibatch,1}(idx6Da) = weight(step+1);
                output.wsBH.Infer{ibatch,1}(idx6Da) = weight(step+1);
    
                for k = 1:12
                    idx6Da      = sub2ind(size(output.rXp.Infer{ibatch,1}), ...
                                      repmat(row,(step<=9)*6+(step>9).*(15-step+1),1), ...
                                      repmat(col,(step<=9)*6+(step>9).*(15-step+1),1), ...
                                      repmat(ifn,numel(repmat(row,(step<=9)*6+(step>9).*(15-step+1),1)),1), ...
                                      repelem((step:min(step+5,15)),numel(row))', ...
                                      repmat(k,numel(repmat(row,(step<=9)*6+(step>9).*(15-step+1),1)),1), ...
                                      repmat(step+1,numel(repmat(row,(step<=9)*6+(step>9).*(15-step+1),1)),1) );
                    output.rXp.Infer{ibatch,1}(idx6Da) = recon_sampled_X_primeTMinMax{step}(1:length(idx6Da),k);
                    output.wrXp.Infer{ibatch,1}(idx6Da) = weight(step+1);
                end
            end
        end
    end

    norm_w =     output.wBP.Infer{ibatch,1}./...
             sum(output.wBP.Infer{ibatch,1},5);
    norm_w(isnan(norm_w)) = 0;
    TE.BP.Infer{iB,1} = sum(output.BP.Infer{ibatch,1}.*norm_w,5);

    norm_w =     output.wtBP.Infer{ibatch,1}./...
             sum(output.wtBP.Infer{ibatch,1},5);
    norm_w(isnan(norm_w)) = 0;
    TE.tBP.Infer{iB,1} = sum(output.tBP.Infer{ibatch,1}.*norm_w,5);

    norm_w =     output.wBH.Infer{ibatch,1}./...
             sum(output.wBH.Infer{ibatch,1},5);
    norm_w(isnan(norm_w)) = 0;
    TE.BH.Infer{iB,1} = sum(output.BH.Infer{ibatch,1}.*norm_w,5);

    norm_w =     output.wmBH.Infer{ibatch,1}./...
             sum(output.wmBH.Infer{ibatch,1},5);
    norm_w(isnan(norm_w)) = 0;
    TE.mBH.Infer{iB,1} = sum(output.mBH.Infer{ibatch,1}.*norm_w,5);

    norm_w =     output.wsBH.Infer{ibatch,1}./...
             sum(output.wsBH.Infer{ibatch,1},5);
    norm_w(isnan(norm_w)) = 0;
    TE.sBH.Infer{iB,1} = sum(output.sBH.Infer{ibatch,1}.*norm_w,5);

    norm_w =     cat(6, output.wXp.Infer{ibatch,1}, output.wrXp.Infer{ibatch,1})./...
             sum(cat(6, output.wXp.Infer{ibatch,1}, output.wrXp.Infer{ibatch,1}),6);
    norm_w(isnan(norm_w)) = 0;
    TE.XprimeTMM.Infer{iB,1} = sum(cat(6, output.Xp.Infer{ibatch,1}, output.rXp.Infer{ibatch,1}).*norm_w,6);

end

%% TE: Map (T=2030): 4s
numTiles = 65;
numBatches = 43;
T = 2030;
bG = reshape(1:length(fn), numTiles, numBatches);
for yr = 2016:T
    accumImage = zeros([rasterSize';5]');
    countImage = zeros([rasterSize';5]');
    for ibatch = 1:numBatches
        disp(["TE", yr, ibatch, numBatches])
        xfn = bG(:,ibatch);         
        for ifn = 1:length(xfn)

            lat = mapRInfer{xfn(ifn)}.LatitudeLimits(2);   % north
            lon = mapRInfer{xfn(ifn)}.LongitudeLimits(1);  % west
            [rowStart, colStart] = geographicToDiscrete(Rout, lat, lon);
            rowStart = round(rowStart);
            colStart = round(colStart);
            rowEnd = rowStart + tsz - 1;
            colEnd = colStart + tsz - 1;

            tmp1 = TE.BP.Infer{ibatch,1}(:,:,ifn,yr-2016+1);
            tmp2 = TE.BH.Infer{ibatch,1}(:,:,ifn,yr-2016+1);
            tmp3 = TE.mBH.Infer{ibatch,1}(:,:,ifn,yr-2016+1);
            tmp4 = TE.sBH.Infer{ibatch,1}(:,:,ifn,yr-2016+1);
            tmp5 = TE.tBP.Infer{ibatch,1}(:,:,ifn,yr-2016+1);

            mask = false(tsz, tsz);
            mask(IndexInfer{xfn(ifn)}) = true;
            tmp1(~mask) = 0;    
            tmp2(~mask) = 0;    
            tmp3(~mask) = 0;
            tmp4(~mask) = 0;
            tmp5(~mask) = 0;

            tile = cat(3,...
                tmp1,...
                tmp2,...
                tmp3,...
                tmp4,...
                tmp5);

            accumImage((rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) = ...
                       accumImage(...
                       (rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) + ...
                       tile(...
                       (1+cropSize):(tsz-cropSize), ...
                       (1+cropSize):(tsz-cropSize),: ...
                       );
            countImage((rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) = ...
                       countImage(...
                       (rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) + 1;


        end
    end
    countImage(countImage == 0) = 1;
    mergedImage = accumImage ./ countImage;
    geotiffwrite(string(dirName)+'/TE_BP_'+string(yr)+'.tif', ...
        mergedImage(:,:,1), Rout);  
    geotiffwrite(string(dirName)+'/TE_BH_'+string(yr)+'.tif', ...
        mergedImage(:,:,2), Rout); 
    geotiffwrite(string(dirName)+'/TE_mBH_'+string(yr)+'.tif', ...
        mergedImage(:,:,3), Rout); 
    geotiffwrite(string(dirName)+'/TE_sBH_'+string(yr)+'.tif', ...
        mergedImage(:,:,4), Rout); 
    geotiffwrite(string(dirName)+'/TE_tBP_'+string(yr)+'.tif', ...
        mergedImage(:,:,5), Rout); 
end

%% OV: prepareReducedAdj4OVTV: 31min
numTiles = 65;
numBatches = 43;
T = 2030;
bG = reshape(1:length(fn), numTiles, numBatches);

fp_tile         = "output/TILES/";
fp_prior        = fp_tile + "prior_" + [ "C1"; "C2"; "C4"; "CHB"; "CWS"; "MWS"; "N"; "PC2"; "RM1"; "RM2"; "S1"; "S2"; "S3"; "S4"; "URA"; "URM"; "W1"; "W2"; "W3"] + "_10m/";

priorData          = zeros([tsz, tsz, length(fp_prior), length(fn)]);
TE.OV.Index.Infer  = cell(length(fn),T-2016+1);
TE.OV.Adj.Infer    = cell(length(fn),1); 
TE.OV.prior.Infer  = cell(length(fn),1); 
TE.OV.X.Infer      = cell(length(fn),1); 
TE.OV.yr.Infer     = cell(length(fn),1); 

TE.OV.iFN.Infer    = cell(length(fn),1); 
for ibatch = 1:numBatches
    % disp(["TE", ibatch, numBatches])
    ibatch
    xfn = bG(:,ibatch);   
    for iFN = 1:length(xfn)
        % Prior Data: 0.35s
        for iP = 1:length(fp_prior)
            priorData(:,:,iP,xfn(iFN)) = readgeoraster(fp_prior(iP)+fn(xfn(iFN)));
        end
        % Valid Index: 0.10s
        for yr = 2016:T
            TE.OV.Index.Infer{xfn(iFN),yr-2015} = find( (TE.BP.Infer{ibatch,1}(:,:,iFN,yr-2015)>0.5) & (sum(priorData(:,:,:,xfn(iFN))~=0,3)>0) );
        end
        % Reduced Adjacency Matrices: 0.22s
        TE.OV.Adj.Infer{xfn(iFN),1} = sparse([]); 
        for yr = 2016:T 
            bw = zeros(tsz*tsz, tsz*tsz);
            bw( sub2ind([tsz*tsz tsz*tsz], TE.OV.Index.Infer{xfn(iFN),yr-2015}, TE.OV.Index.Infer{xfn(iFN),yr-2015}) ) = 1;
            D = bwdist(bw); tmp = ((D~=0)&(D<=1.5));
            TE.OV.Adj.Infer{xfn(iFN),1} = blkdiag(TE.OV.Adj.Infer{xfn(iFN),1}, tmp(TE.OV.Index.Infer{xfn(iFN),yr-2015}, TE.OV.Index.Infer{xfn(iFN),yr-2015}) );
        end
        % Prepare Prior Data with Varying Year Size: 0.11s
        TE.OV.prior.Infer{xfn(iFN),1} = []; 
        for yr = 2016:T 
            tmp3 = [];
            for iP = 1:length(fp_prior)
                tmp31 = priorData(:,:,iP,xfn(iFN));
                tmp3 = [tmp3; tmp31(TE.OV.Index.Infer{xfn(iFN),yr-2015})'];
            end
            TE.OV.prior.Infer{xfn(iFN),1} = [TE.OV.prior.Infer{xfn(iFN),1}; tmp3'];
        end
        % Graph Data: 0.15s
        TE.OV.X.Infer{xfn(iFN),1} = []; 
        TE.OV.yr.Infer{xfn(iFN),1} = []; 
        TE.OV.iFN.Infer{xfn(iFN),1} = []; 
        for yr = 2016:T 
            tmp3 = [];
            tmp31 = (log(TE.BH.Infer{ibatch,1}(:,:,iFN,yr-2015)) - min(mu_pTrain))./(max(mu_pTrain)-min(mu_pTrain));
            tmp3 = [tmp3; tmp31(TE.OV.Index.Infer{xfn(iFN),yr-2015})'];
            tmp32 = squeeze(TE.XprimeTMM.Infer{ibatch,1}(:,:,iFN,yr-2015,:));
            for iX = 1:12
                tmp322 = squeeze(tmp32(:,:,iX));
                tmp3 = [tmp3; tmp322(TE.OV.Index.Infer{xfn(iFN),yr-2015})'];
            end
            TE.OV.X.Infer{xfn(iFN),1}  = [TE.OV.X.Infer{xfn(iFN),1}; tmp3'];
            TE.OV.yr.Infer{xfn(iFN),1} = [TE.OV.yr.Infer{xfn(iFN),1}; yr.*ones(size(tmp3',1),1)];
            TE.OV.iFN.Infer{xfn(iFN),1} = [TE.OV.iFN.Infer{xfn(iFN),1}; xfn(iFN).*ones(size(tmp3',1),1)];
        end
    end
end


%% OV: prepareOV4TV: Quick
tsz = 48;
T = 2030;
OV.p.Infer = zeros([tsz, tsz, length(fn), 19, T-2016+1]);
OV.tp.Infer = zeros([tsz, tsz, length(fn), 19, T-2016+1]);
OV.XprimeTMM.Infer = zeros([tsz, tsz, length(fn), 13, T-2016+1]);
numTiles = 65;
numBatches = 43;
bG = reshape(1:length(fn), numTiles, numBatches);
for ibatch = 1:numBatches
    ibatch

    xfn = bG(:,ibatch); 

    XTMM = vertcat(TE.OV.X.Infer{xfn});
    [theta, sampled_theta] = encoderOV(pOV_encoder, XTMM(:,1), ...
                              blkdiag(TE.OV.Adj.Infer{xfn}), vertcat(TE.OV.prior.Infer{xfn}));
    X_prime       = decoderOV(pOV_decoder, blkdiag(TE.OV.Adj.Infer{xfn}), sampled_theta);

    tmp = reshape(TE.OV.Index.Infer(xfn,:)',[],1);
    [row,col]   = ind2sub([48 48],vertcat(tmp{:}));
    idx5Da = sub2ind(size(OV.p.Infer), ...
                     repmat(row,[19,1]), ...
                     repmat(col,[19,1]), ...
                     repmat(vertcat(TE.OV.iFN.Infer{xfn}),[19,1]), ...
                     repelem(1:19,size(sampled_theta,1))', ...
                     repmat(vertcat(TE.OV.yr.Infer{xfn})-2016+1,[19,1]) ...
                     );
    OV.p.Infer(idx5Da) = extractdata(sampled_theta);
    OV.tp.Infer(idx5Da) = extractdata(theta);

    sz = size(OV.XprimeTMM.Infer); sz(4) = 1;
    idx5Db = sub2ind(sz, ...
                     repmat(row,[sz(4),1]), ...
                     repmat(col,[sz(4),1]), ...
                     repmat(vertcat(TE.OV.iFN.Infer{xfn}),[sz(4),1]), ...
                     repelem(1:sz(4),size(sampled_theta,1))', ...
                     repmat(vertcat(TE.OV.yr.Infer{xfn})-2016+1,[sz(4),1]) ...
                     );
    OV.XprimeTMM.Infer(idx5Db) = extractdata(X_prime);

end

OV.TV.Index.Infer   = cell(length(fn),1);  
OV.TV.iFN.Infer     = cell(length(fn),1);  
OV.TV.yr.Infer      = cell(length(fn),1);  
OV.TV.X.Infer       = cell(length(fn),1);   % use the output of TE (make sure all pixels have value)
OV.TV.p.Infer       = cell(length(fn),1);   % use the output of OV
OV.TV.tp.Infer       = cell(length(fn),1);
OV.TV.Adj.Infer     = cell(length(fn),1); 
OV.TV.Adj.Infer(:)  = {sparse([])};


for iFN = 1:length(fn)
    iFN

    indices = TE.OV.Index.Infer(iFN,:)';
    OV.TV.Index.Infer{iFN,1} = repmat(unique(vertcat(indices{:})),[2030-2016+1,1]);

    OV.TV.iFN.Infer{iFN,1} = repmat(iFN,size(OV.TV.Index.Infer{iFN,1}));
    OV.TV.yr.Infer{iFN,1}  = repelem(2016:2030,size(OV.TV.Index.Infer{iFN,1},1)./(2030-2016+1))';

    ibatch = ceil(iFN/numTiles);
    tmp = [];
    [row,col] = ind2sub([48 48],unique(vertcat(indices{:})));
    for yr = 2016:2030
        tmpPerYr = [];
        idx = sub2ind(size(TE.BH.Infer{ibatch,1}), ...
                      row, col, ...
                      repmat(mod(iFN,numTiles)+numTiles*(mod(iFN,numTiles)==0),numel(row),1), ...
                      repmat(yr-2015,numel(row),1));
        tmpPerYr = [tmpPerYr; ((log(TE.BH.Infer{ibatch,1}(idx))-min(mu_pTrain))./(max(mu_pTrain)-min(mu_pTrain)))'];
        for iX = 1:12
            idx = sub2ind(size(TE.XprimeTMM.Infer{ibatch,1}), ...
                          row, col, ...
                          repmat(mod(iFN,numTiles)+numTiles*(mod(iFN,numTiles)==0),numel(row),1), ...
                          repmat(yr-2015,numel(row),1), ...
                          repmat(iX,numel(row),1) );
            tmpPerYr = [tmpPerYr; TE.XprimeTMM.Infer{ibatch,1}(idx)'];
        end
        tmp = [tmp; tmpPerYr'];
    end
    OV.TV.X.Infer{iFN,1} = tmp;

    tmp = [];
    for yr = 2016:2030
        tmpPerYr = [];
        for iP = 1:19
            idx = sub2ind(size(OV.p.Infer), ...
                          row, col, ...
                          repmat(iFN,numel(row),1), ...
                          repmat(iP,numel(row),1), ...
                          repmat(yr-2015,numel(row),1) );
            tmpPerYr = [tmpPerYr; OV.p.Infer(idx)'];
        end
        tmp = [tmp; tmpPerYr'];
    end
    OV.TV.p.Infer{iFN,1} = tmp;

    tmp = [];
    for yr = 2016:2030
        tmpPerYr = [];
        for iP = 1:19
            idx = sub2ind(size(OV.tp.Infer), ...
                          row, col, ...
                          repmat(iFN,numel(row),1), ...
                          repmat(iP,numel(row),1), ...
                          repmat(yr-2015,numel(row),1) );
            tmpPerYr = [tmpPerYr; OV.tp.Infer(idx)'];
        end
        tmp = [tmp; tmpPerYr'];
    end
    OV.TV.tp.Infer{iFN,1} = tmp;

    OV.TV.Adj.Infer{iFN,1} = sparse([]); 
    bw = zeros(tsz*tsz, tsz*tsz);
    bw(sub2ind([tsz*tsz tsz*tsz], unique(vertcat(indices{:})), unique(vertcat(indices{:}))) ) = 1;
    D = bwdist(bw);
    tmp = ((D~=0)&(D<=1.5));
    OV.TV.Adj.Infer{iFN,1} = sparse(tmp( unique(vertcat(indices{:})), unique(vertcat(indices{:}))));

end

%% OV: Map (T=2030): 33s
cropSize        = 4;
fp_tile         = "output/TILES/";
fp_prior        = fp_tile + "prior_" + [ "C1"; "C2"; "C4"; "CHB"; "CWS"; "MWS"; "N"; "PC2"; "RM1"; "RM2"; "S1"; "S2"; "S3"; "S4"; "URA"; "URM"; "W1"; "W2"; "W3"] + "_10m/";
for yr = 2016:T

    accumImage = zeros([rasterSize';19]');
    countImage = zeros([rasterSize';19]');
    for ibatch = 1:numBatches
        disp(["OV", yr, ibatch, numBatches])
        xfn = bG(:,ibatch);         
        for ifn = 1:length(xfn)

            lat = mapRInfer{xfn(ifn)}.LatitudeLimits(2);   % north
            lon = mapRInfer{xfn(ifn)}.LongitudeLimits(1);  % west
            [rowStart, colStart] = geographicToDiscrete(Rout, lat, lon);
            rowStart = round(rowStart);
            colStart = round(colStart);
            rowEnd = rowStart + tsz - 1;
            colEnd = colStart + tsz - 1;

            tmp1 = squeeze(OV.p.Infer(:,:,xfn(ifn),:,yr-2016+1));
            mask = false(tsz, tsz);
            mask(IndexInfer{xfn(ifn)}) = true;
            for i = 1:19
                tmp2 = tmp1(:,:,i);
                tmp2(~mask) = 0; 
                tmp1(:,:,i) = tmp2;
            end
            tile = tmp1;

            accumImage((rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) = ...
                       accumImage(...
                       (rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) + ...
                       tile(...
                       (1+cropSize):(tsz-cropSize), ...
                       (1+cropSize):(tsz-cropSize),: ...
                       );
            countImage((rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) = ...
                       countImage(...
                       (rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) + 1;


        end
    end
    countImage(countImage == 0) = 1;
    mergedImage = accumImage ./ countImage;
    for i = 1:19 
        fpType = char(fp_prior(i));
        geotiffwrite(string(dirName)+'/OV_'+string(yr)+'_'+string(fpType(20:(end-5)))+'.tif', mergedImage(:,:,i), Rout);  
    end
end

%% TV: Output TV: 25min
tic
T = 2030;
weight = 1./(1:(T-2016+1));
numTiles = 65;
numBatches = 43;
bG = reshape(1:length(fn), numTiles, numBatches);

tmp = cell(numBatches,1); 
TV.p.Infer = tmp;

for iB = 1:numBatches
    xfn = bG(:,iB);
    for ifn = 1:length(xfn)
        disp([iB,ifn])
        ibatch = 1;
        if length(IndexInfer{xfn(ifn)}) > 1

            sizeOutput = [size(OV.p.Infer)'; (T-2016+1)]'; 
            sizeOutput(3) = 1;
            output.p.Infer{ibatch,1} = zeros(sizeOutput); 
            output.wp.Infer{ibatch,1} = zeros(sizeOutput);

            output.p.Infer{ibatch,1}(:,:,1,:,:,1) = OV.p.Infer(:,:,xfn(ifn),:,:);
            output.wp.Infer{ibatch,1}(:,:,1,:,:,1) = weight(1).*(OV.p.Infer(:,:,xfn(ifn),:,:)>1e-5);

            LINind2     = unique(OV.TV.Index.Infer{xfn(ifn)});
            [row,col]   = ind2sub([tsz tsz],LINind2);

            aX = sparse([]);
            for yr = 2016:2030
                aX = blkdiag(aX,OV.TV.Adj.Infer{xfn(ifn)});
            end

            OVTVX = vertcat(OV.TV.X.Infer{xfn(ifn)});
            OVTVp = vertcat(OV.TV.p.Infer{xfn(ifn)});
            OVTVtp = vertcat(OV.TV.tp.Infer{xfn(ifn)});
            OVTVyr = vertcat(OV.TV.yr.Infer{xfn(ifn)});

            for step = 1:14
                if step == 1
                    [post_theta{step}, postP{step}]  = encoderTV(pTV_encoder,...
                                    aX( (OVTVyr>=(2016+step-1))&(OVTVyr<T), (OVTVyr>=(2016+step-1))&(OVTVyr<T) ), ...
                                    OVTVX( (OVTVyr>=(2016+step-1))&(OVTVyr<=(T-step)), : ), ... 
                                    OVTVp( (OVTVyr>=(2016+step-1))&(OVTVyr<T), : ), ... 
                                    OVTVtp( (OVTVyr>=(2016+step-1))&(OVTVyr<T), : ), ... 
                                    OVTVp( (OVTVyr>=(2016+step))&(OVTVyr<=T), : )>1e-10 ); 
                    [reconP{step}, ~] = decoderTV(pTV_decoder,...
                                    aX( (OVTVyr>=2016)&(OVTVyr<T), (OVTVyr>=2016)&(OVTVyr<T) ), ...
                                    postP{step}, ...
                                    OVTVp((OVTVyr>=(2016+step-1))&(OVTVyr<T),:)>1e-10 ); 
                    no_stopping = 1;
                else
                    postP_INPUT  = postP{step-1}; 
                    postTheta_INPUT = post_theta{step-1}; 
                    yr_INPUT     = OVTVyr + step - 1; yr_INPUT = yr_INPUT(yr_INPUT<=T);
                    if size(postP_INPUT(yr_INPUT<T,:),1) > 1 % sparse error multiplication if size is 1
                        [post_theta{step}, postP{step}]  = encoderTV(pTV_encoder,...
                                       aX( (OVTVyr>=(2016+step-1))&(OVTVyr<T), (OVTVyr>=(2016+step-1))&(OVTVyr<T) ), ...
                                       OVTVX((OVTVyr>=(2016+step-1))&(OVTVyr<T),:), ... 
                                       postP_INPUT(yr_INPUT<T,:), ... 
                                       postTheta_INPUT(yr_INPUT<T,:), ... 
                                       OVTVp((OVTVyr>=(2016+step))&(OVTVyr<=T),:)>1e-10 ); % t+1
                        [reconP{step}, ~] = decoderTV(pTV_decoder,...
                                       aX( (OVTVyr>=(2016+step-1))&(OVTVyr<T), (OVTVyr>=(2016+step-1))&(OVTVyr<T) ), ...
                                       postP{step}, ...
                                       OVTVp((OVTVyr>=(2016+step-1))&(OVTVyr<T),:)>1e-10 ); % t
                    end
                    no_stopping = (size(postP_INPUT(yr_INPUT<T,:),1) > 1);
                end
                if no_stopping
                    for k = 1:19
                        idx6Da = sub2ind(size(output.p.Infer{ibatch,1}), ...
                                        repmat(row,(15-step),1), ...
                                        repmat(col,(15-step),1), ...
                                        repmat(1,numel(repmat(row,(15-step),1)),1), ...
                                        repmat(k,numel(repmat(row,(15-step),1)),1), ...
                                        repelem((step+1):15,numel(row))', ...
                                        repmat(step+1,numel(repmat(row,(15-step),1)),1) );
                        output.p.Infer{ibatch,1}(idx6Da) = postP{step}(1:length(idx6Da),k).*(sum(OVTVp( (OVTVyr>=(2016+step))&(OVTVyr<=T), : )<1e-5,2)~=19);
                        output.wp.Infer{ibatch,1}(idx6Da) = weight(step+1).*(postP{step}(1:length(idx6Da),k)>1e-5).*(sum(OVTVp( (OVTVyr>=(2016+step))&(OVTVyr<=T), : )<1e-5,2)~=19);
                    end
                end
            end

            norm_w =     output.wp.Infer{ibatch,1}./...
                     sum(output.wp.Infer{ibatch,1},6);
            norm_w(isnan(norm_w)) = 0;
            TV.p.Infer{iB,1}(:,:,ifn,:,:) = sum(output.p.Infer{ibatch,1}.*norm_w,6);

        end
        toc
    end
end

%% TV: Map (T=2030): 50s
tic
fp_tile         = "output/TILES/";
fp_prior        = fp_tile + "prior_" + ...
    [ "C1"; "C2"; "C4"; "CHB"; "CWS"; ...
     "MWS"; "N"; "PC2"; "RM1"; "RM2"; ...
     "S1"; "S2"; "S3"; "S4"; "URA"; ...
     "URM"; "W1"; "W2"; "W3"] + "_10m/";
for yr = 2016:T

    accumImage = zeros([rasterSize';19]');
    countImage = zeros([rasterSize';19]');
    for ibatch = 1:numBatches
        disp(["TV", yr, ibatch, numBatches])
        xfn = bG(:,ibatch);         
        for ifn = 1:length(xfn)

            lat = mapRInfer{xfn(ifn)}.LatitudeLimits(2);   % north
            lon = mapRInfer{xfn(ifn)}.LongitudeLimits(1);  % west
            [rowStart, colStart] = geographicToDiscrete(Rout, lat, lon);
            rowStart = round(rowStart);
            colStart = round(colStart);
            rowEnd = rowStart + tsz - 1;
            colEnd = colStart + tsz - 1;

            tmp1 = squeeze(TV.p.Infer{ibatch,1}(:,:,ifn,:,yr-2016+1));
            tmp1(tmp1<1e-5) = 0;
            tile = tmp1;

            accumImage((rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) = ...
                       accumImage(...
                       (rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) + ...
                       tile(...
                       (1+cropSize):(tsz-cropSize), ...
                       (1+cropSize):(tsz-cropSize),: ...
                       );
            countImage((rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) = ...
                       countImage(...
                       (rowStart+cropSize):(rowEnd-cropSize), ...
                       (colStart+cropSize):(colEnd-cropSize),:) + 1;


        end
    end
    countImage(countImage == 0) = 1;
    mergedImage = accumImage ./ countImage;

    % ensure sum(p) == 1, but p(p==0) does not take values
    threshold = 1e-5;
    mergedImage(mergedImage < threshold) = 0;
    sumMergedImage = sum(mergedImage, 3);
    sumMergedImage_safe = sumMergedImage;
    sumMergedImage_safe(sumMergedImage_safe == 0) = 1;
    mergedImage = mergedImage ./ sumMergedImage_safe;
    mergedImage(mergedImage < threshold) = 0;

    for i = 1:19 
        fpType = char(fp_prior(i));
        geotiffwrite(string(dirName)+'/TV_'+string(yr)+'_'+string(fpType(20:(end-5)))+'.tif', mergedImage(:,:,i), Rout);  
    end
end
toc