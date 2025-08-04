function [...
    aX0Train, ...
    XTrainNormMinMax, ...
    mapRTrain, ...
    IndexTrain, ...
    mu_pTrain, ...
    sigma_pTrain, ...
    wTrain, ...
    Z_e_flattenTrain, ...
    muXTrain, ...
    sigsqXTrain, ...
    minXNormTrain, ...
    maxXNormTrain, ...
    p_binomialTrain, ...
    w_pTrain, ...
    w_mu_pTrain, ...
    w_sigma_pTrain, ...
    logminZe3, ...
    fID_flattenTrain, ...
    year_e_flattenTrain, ...
    Q1wTrain, Q1w_mu_pTrain, Q1w_sigma_pTrain, ...
    maxZef] = ...
    prepareData(tsz, fp_EO, fnTrain, fp_brgyID, fp_tile, fp_aux_line, fp_Z_e,...
    train, logminZe3train, minXNormTrain, maxXNormTrain, muXTrain, sigsqXTrain, Q1wTrain, Q1w_mu_pTrain, Q1w_sigma_pTrain, maxZef)

    %% MapR for exporting
    mapRTrain = cell(length(fnTrain),1);
    IndexTrain = cell(length(fnTrain),1);
    for ifn = 1:length(fnTrain)
        [~,mapRTrain{ifn,1}] = readgeoraster(fp_brgyID+"/"+fnTrain(ifn));
        IndexTrain{ifn,1} = find(readgeoraster(fp_brgyID+"/"+fnTrain(ifn))>0);
    end

    %% Load observations into 5D array: 32s
    X = zeros([tsz, tsz, length(fp_EO), length(fnTrain), length(2016:2021)]);
    mask = zeros([tsz, tsz, length(fp_EO), length(fnTrain), length(2016:2021)]);
    fID = zeros([tsz, tsz, length(fp_EO), length(fnTrain), length(2016:2021)]);
    for yr = 2016:2021
        for ifn = 1:length(fnTrain)
            for ifp_EO = 1:length(fp_EO)
                mask(:,:,ifp_EO,ifn,yr-2015) = readgeoraster(fp_brgyID+"/"+fnTrain(ifn))>0;
                fID(:,:,ifp_EO,ifn,yr-2015) = ifn.*ones(size(mask(:,:,ifp_EO,ifn,yr-2015)));
                X(:,:,ifp_EO,ifn,yr-2015) =  mask(:,:,ifp_EO,ifn,yr-2015) .* ...
                    readgeoraster(fp_tile+string(yr)+"_"+fp_EO(ifp_EO)+"/"+fnTrain(ifn));
            end
        end
    end
    
    % Flatten for LearnOE setup: <1s 
    X_flatten    = zeros([tsz.*tsz.*length(fnTrain).*length(2016:2021), length(fp_EO)]);
    mask_flatten = zeros([tsz.*tsz.*length(fnTrain).*length(2016:2021), length(fp_EO)]);
    fID_flattenTrain  = zeros([tsz.*tsz.*length(fnTrain).*length(2016:2021), length(fp_EO)]);
    for ifp_EO = 1:length(fp_EO) % just two dimensions
        X_flatten(:,ifp_EO) = reshape(X(:,:,ifp_EO,:,:), [], 1);
        mask_flatten(:,ifp_EO) = reshape(mask(:,:,ifp_EO,:,:), [], 1);
        fID_flattenTrain(:,ifp_EO) = reshape(fID(:,:,ifp_EO,:,:), [], 1);
    end
    mask_flatten = mask_flatten(:,1);
    fID_flattenTrain = fID_flattenTrain(:,1);
    
    % Add relevant covariates: <1s 
    % NDVI = (NIR-R)./(NIR+R)                           Normalized Difference Vegetation Index
    tmp = (X_flatten(:,4)-X_flatten(:,1))./...
          (X_flatten(:,4)+X_flatten(:,1));
    X_flatten = [X_flatten tmp];
    % NDBI = (SWIR-NIR)./(SWIR+NIR)                     Normalized Difference Built-up Index
    tmp = (X_flatten(:,5)-X_flatten(:,4))./...
          (X_flatten(:,5)+X_flatten(:,4));
    X_flatten = [X_flatten tmp];
    % NDWI = (G-NIR)./(G+NIR)                           Normalized Difference Water Index
    tmp = (X_flatten(:,2)-X_flatten(:,4))./...
          (X_flatten(:,2)+X_flatten(:,4));
    X_flatten = [X_flatten tmp];
    % BAEI = ((R+SWIR)-(B+NIR))./((R+SWIR)+(B+NIR))     Built-up Area Extraction Index
    tmp = ((X_flatten(:,1)+X_flatten(:,5))-(X_flatten(:,3)+X_flatten(:,4)))./ ...
          ((X_flatten(:,1)+X_flatten(:,5))+(X_flatten(:,3)+X_flatten(:,4)));
    X_flatten = [X_flatten tmp];
    % UI   = (SWIR-R)./(SWIR+R)                         Urban Index
    tmp = (X_flatten(:,5)-X_flatten(:,1))./...
          (X_flatten(:,5)+X_flatten(:,1));
    X_flatten = [X_flatten tmp];
    % NUACI= ((NIR−R)+(SWIR−R))./((NIR+R)+(SWIR+R))     Normalized Urban Areas Composite Index
    tmp = ((X_flatten(:,4)-X_flatten(:,1))+(X_flatten(:,5)-X_flatten(:,1)))./...
          ((X_flatten(:,4)+X_flatten(:,1))+(X_flatten(:,5)+X_flatten(:,1)));
    X_flatten = [X_flatten tmp];
    
    % Add road data for further constraining capability: 10s
    X_AUXLINES = zeros([tsz, tsz, length(fp_aux_line), length(fnTrain), length(2016:2021)]);
    for yr = 2016:2021
        for ifn = 1:length(fnTrain)
            for ifp_aux = 1:length(fp_aux_line)
                X_AUXLINES(:,:,ifp_aux,ifn,yr-2015) = ...
                    readgeoraster(fp_tile+fp_aux_line(ifp_aux)+"/"+fnTrain(ifn));
            end
        end
    end
    X_AUXLINES_flatten = zeros([tsz.*tsz.*length(fnTrain).*length(2016:2021), length(fp_aux_line)]);
    for ifp_aux = 1:length(fp_aux_line) % just two dimensions
        X_AUXLINES_flatten(:,ifp_aux) = reshape(X_AUXLINES(:,:,ifp_aux,:,:), [], 1);
    end
    X_AUXLINES_flatten = min(X_AUXLINES_flatten,[],2);
    X_input = [X_flatten X_AUXLINES_flatten];
    
    % Load prior belief into 5D array: 12s
    Z_e = zeros([tsz, tsz, length(fp_Z_e), length(fnTrain), length(2016:2021)]);
    year_e = zeros([tsz, tsz, 1, length(fnTrain), length(2016:2021)]);
    for yr = 2016:2021
        for ifn = 1:length(fnTrain)
            year_e(:,:,1,ifn,yr-2015) = yr.*ones(tsz,tsz);
            for ifp_Z_e = 1:length(fp_Z_e)
                Z_e(:,:,ifp_Z_e,ifn,yr-2015) = ...
                    readgeoraster(fp_tile+string(yr)+"_"+fp_Z_e(ifp_Z_e)+"/"+fnTrain(ifn));
            end
        end
    end
    
    % Flatten for LearnOE and LearnOV setups: <1s
    Z_e_flattenTrain = zeros([tsz.*tsz.*length(fnTrain).*length(2016:2021), length(fp_Z_e)]);
    year_e_flattenTrain = reshape(year_e(:,:,1,:,:), [], 1);
    % origSizeTrain = size(year_e);
    for ifp_Z_e = 1:length(fp_Z_e)
        Z_e_flattenTrain(:,ifp_Z_e) = reshape(Z_e(:,:,ifp_Z_e,:,:), [], 1);
    end
    
    % Convert the values into lognormal parameters: <1s
    mu_pTrain = log((Z_e_flattenTrain(:,1).^2)...
        ./sqrt((Z_e_flattenTrain(:,1).^2)+(Z_e_flattenTrain(:,2).^2)));
    if train == 1
        logminZe3 = log(min(Z_e_flattenTrain((Z_e_flattenTrain(:,3))>0,1)));
    else
        logminZe3 = logminZe3train;
    end
    mu_pTrain(Z_e_flattenTrain(:,1)==0) = logminZe3;
    sigma_pTrain = sqrt(log(1+((Z_e_flattenTrain(:,2)+1e-6)./Z_e_flattenTrain(:,1)).^2));
    sigma_pTrain(Z_e_flattenTrain(:,1)==0) = 1e-3;
    
    % apply mask
    X_input = X_input(mask_flatten(:,1)==1,:);
    fID_flattenTrain = fID_flattenTrain(mask_flatten(:,1)==1,:);
    Z_e_flattenTrain = Z_e_flattenTrain(mask_flatten(:,1)==1,:);
    year_e_flattenTrain = year_e_flattenTrain(mask_flatten(:,1)==1,:);
    mu_pTrain = mu_pTrain(mask_flatten(:,1)==1,:);
    sigma_pTrain = sigma_pTrain(mask_flatten(:,1)==1,:);
    
    %% Normalization 
    if train == 1
        muXTrain = mean(X_input);
        sigsqXTrain = var(X_input);
        XTrainNorm = (X_input-muXTrain)./sqrt(sigsqXTrain);
    else
        XTrainNorm = (X_input-muXTrain)./sqrt(sigsqXTrain);
    end
    if train == 1
        minXNormTrain = min(XTrainNorm);
        maxXNormTrain = max(XTrainNorm);
        XTrainNormMinMax = (XTrainNorm-minXNormTrain)./(maxXNormTrain-minXNormTrain);
    else
        XTrainNormMinMax = (XTrainNorm-minXNormTrain)./(maxXNormTrain-minXNormTrain);
    end

    
    %% Weights
    wTrain = zeros(size(XTrainNormMinMax));
    for i = 1:size(XTrainNormMinMax,2)
        data = XTrainNormMinMax(:,i);
        if train == 1
            BinEdges = [0 0.15 0.5 0.85 1];
            Q1wTrain = quantile(data,BinEdges);
            [counts, edges] = histcounts(data, 100);
            binCenters = edges(1:end-1) + diff(edges)/2;
            Q1wTrain(3) = binCenters(counts==max(counts));
        else
            Q1wTrain = Q1wTrain;
        end
        tmp2 =  dist(XTrainNormMinMax(:,i),Q1wTrain(2)) .* double(XTrainNormMinMax(:,i)<Q1wTrain(3)) + ...
                dist(XTrainNormMinMax(:,i),Q1wTrain(4)) .* double(XTrainNormMinMax(:,i)>=Q1wTrain(3));
        tmp = min(tmp2(tmp2~=0));
        wTrain(:,i) = (tmp2+(double(tmp2==0).*tmp))./tmp;
    end
    
    %%
    if train  ==  1
        [counts, edges] = histcounts(mu_pTrain, 50);
        binCenters = edges(1:end-1) + diff(edges)/2;
        [vals,locs] = findpeaks(counts,binCenters);
        tmp2 = min(counts(binCenters>locs(1) & binCenters<locs(2)));
        Q1w_mu_pTrain = zeros(5,1);
        Q1w_mu_pTrain(1) = binCenters(1);
        Q1w_mu_pTrain(5) = binCenters(end);
        Q1w_mu_pTrain(3) = 0;
        Q1w_mu_pTrain(2) = logminZe3; %Q1(3) - 0.5.*(Q1(3)-Q1(1));
        Q1w_mu_pTrain(4) = Q1w_mu_pTrain(3) + 0.1.*(Q1w_mu_pTrain(5)-Q1w_mu_pTrain(3)); 
    else
        Q1w_mu_pTrain = Q1w_mu_pTrain;
    end
    tmp3 =  2.*dist(mu_pTrain,Q1w_mu_pTrain(2));
    tmp = min(tmp3(tmp3~=0));
    w_mu_pTrain = 2.*(tmp3+(double(tmp3==0).*tmp))./tmp;
    
    if train  == 1
        [counts, edges] = histcounts(sigma_pTrain, 50);
        binCenters = edges(1:end-1) + diff(edges)/2;
        [vals,locs] = findpeaks(counts,binCenters);
        tmp2 = min(counts(binCenters>locs(1) & binCenters<locs(2)));
        Q1w_sigma_pTrain = zeros(5,1);
        Q1w_sigma_pTrain(1) = binCenters(1);
        Q1w_sigma_pTrain(5) = binCenters(end);
        Q1w_sigma_pTrain(3) = locs(vals==max(vals));
        Q1w_sigma_pTrain(2) = Q1w_sigma_pTrain(3) - 0.3.*(Q1w_sigma_pTrain(3)-Q1w_sigma_pTrain(1));
        Q1w_sigma_pTrain(4) = Q1w_sigma_pTrain(3) + 0.3.*(Q1w_sigma_pTrain(5)-Q1w_sigma_pTrain(3));
    else
        Q1w_sigma_pTrain = Q1w_sigma_pTrain;
    end
    tmp2 =  dist(sigma_pTrain,Q1w_sigma_pTrain(2)) .* double(sigma_pTrain<Q1w_sigma_pTrain(3)) + ...
            dist(sigma_pTrain,Q1w_sigma_pTrain(4)) .* double(sigma_pTrain>=Q1w_sigma_pTrain(3));
    tmp = min(tmp2(tmp2~=0));
    w_sigma_pTrain = (tmp2+(double(tmp2==0).*tmp))./tmp;
    
    if train == 1
        maxZef = max(Z_e_flattenTrain(:,3));
    else
        maxZef = maxZef;
    end
    p_binomialTrain = Z_e_flattenTrain(:,3)./maxZef;
    w_pTrain = dist(p_binomialTrain,0.33)+0.01;
    
    %% AdjacencyMatrix
    % 22s
    aXperYear = sparse([]);
    for ifn = 1:length(fnTrain)
        aXperYear = blkdiag(aXperYear, ...
            masked_grid_adjacency(readgeoraster(fp_brgyID+"/"+fnTrain(ifn))>0)...
            );
    end
    aX0Train = sparse([]);
    for yr = 2016:2021
        aX0Train = blkdiag(aX0Train, aXperYear);
    end
    aX0Train(mask_flatten(:,1)~=1,:) = [];
    aX0Train(:,mask_flatten(:,1)~=1) = [];

end

