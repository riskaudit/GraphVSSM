%% Initialize
clear all
close all
clc

%% Load Data and Preprocess Graph Data
country_list = [ ...
    "AFG", "AGO", "BDI", "BEN", "BFA", "BGD", "BTN", "CAF", "COD", "COM", ...
    "DJI", "ERI", "ETH", "GIN", "GMB", "GNB", "HTI", "KHM", "LAO", "LBR", ...
    "LSO", "MDG", "MLI", "MMR", "MOZ", "MRT", "MWI", "NER", "NPL", "RWA", ...
    "SDN", "SEN", "SLB", "SLE", "SOM", "SSD", "STP", "TCD", "TGO", "TLS", ...
    "TUV", "TZA", "UGA", "VUT", "YEM", "ZMB" ...
];
for icountry = 1:length(country_list)
    country             = country_list(icountry);
    fp_tile             = "output_clipped/"+country+"/TILES4TRAIN/";
    fp_features         = fp_tile + "ZE/2020";
    
    listing         = struct2table(dir(fp_features(1)));
    fn              = string(listing.name(listing.isdir==0));
    fn              = fn(endsWith(fn, 'tif'));
    
    T = readtable(fp_tile + "datasplit.csv");
    fnTrain = fn(T.train==1);
    fnValid = fn(T.valid==1);
    fnTest  = fn(T.test==1);
    
    %%
    listing         = struct2table(dir("output_clipped/"+country+"/ZV/"));
    fp_label        = string(listing.name(listing.isdir==0));
    fp_label        = erase(fp_label, ".tif");
    fp_label(fp_label==".DS_Store") = [];
    fp_prior        = fp_tile + "ZV/" + fp_label + "/";
    tsz             = size(readgeoraster(fp_prior(1)+fnTrain(1)),1);
    
    %% prepareData
    
    % Train
    priorData          = zeros([tsz, tsz, length(fp_prior), length(fnTrain)]);
    TE.OV.Index.Train  = cell(length(fnTrain),1);
    TE.OV.Adj.Train    = cell(length(fnTrain),1); 
    TE.OV.prior.Train  = cell(length(fnTrain),1); 
    TE.OV.X.Train      = cell(length(fnTrain),1); 
    TE.OV.yr.Train     = cell(length(fnTrain),1);  
    TE.OV.iFN.Train    = cell(length(fnTrain),1); 
    for iFN = 1:length(fnTrain)
    
        disp(iFN./length(fnTrain))
        for iP = 1:length(fp_prior)
            priorData(:,:,iP,iFN)   = readgeoraster(fp_prior(iP)+fnTrain(iFN));
        end
        priorData(:,:,:,iFN) = priorData(:,:,:,iFN)./sum(priorData(:,:,:,iFN),3);
        priorData(isnan(priorData)) = 0;
    
        % Graph Data: 0.15s
        tmp                         = readgeoraster(fp_features+"/"+fnTrain(iFN));
        tmp(tmp<=0)                 = 0;
        TE.OV.Index.Train{iFN,1}    = find( (tmp>0) & (sum(priorData(:,:,:,iFN)~=0,3)>0) );
        TE.OV.X.Train{iFN,1}        = tmp(TE.OV.Index.Train{iFN,1});
        TE.OV.iFN.Train{iFN,1}      = iFN.*ones(size(TE.OV.X.Train{iFN,1} ,1),1);
    
        % Faster: Reduced Adjacency Matrices: 0.22s
        TE.OV.Adj.Train{iFN,1} = sparse([]); 
        n = tsz * tsz;
        idx = TE.OV.Index.Train{iFN,1};
        bw = sparse(idx, idx, 1, n, n);
        B = sparse_dilate_ultra(bw);
        C = B - bw;        % Subtract A from B
        [i, j, ~] = find(C);
        Bresult = sparse(i, j, 1, n, n);
        TE.OV.Adj.Train{iFN,1} = Bresult(idx, idx);
    
        % Prepare Prior Data with Varying Year Size: 0.11s
        TE.OV.prior.Train{iFN,1} = []; 
        tmp3 = [];
        for iP = 1:length(fp_prior)
            tmp31 = priorData(:,:,iP,iFN);
            tmp3 = [tmp3; tmp31(TE.OV.Index.Train{iFN,1})'];
        end
        TE.OV.prior.Train{iFN,1} = tmp3';
    end
    
    
    % Valid
    priorData          = zeros([tsz, tsz, length(fp_prior), length(fnValid)]);
    TE.OV.Index.Valid  = cell(length(fnValid),1);
    TE.OV.Adj.Valid    = cell(length(fnValid),1); 
    TE.OV.prior.Valid  = cell(length(fnValid),1); 
    TE.OV.X.Valid      = cell(length(fnValid),1); 
    TE.OV.yr.Valid     = cell(length(fnValid),1);  
    TE.OV.iFN.Valid    = cell(length(fnValid),1); 
    for iFN = 1:length(fnValid)
    
        disp(iFN./length(fnValid))
        for iP = 1:length(fp_prior)
            priorData(:,:,iP,iFN)   = readgeoraster(fp_prior(iP)+fnValid(iFN));
        end
        priorData(:,:,:,iFN) = priorData(:,:,:,iFN)./sum(priorData(:,:,:,iFN),3);
        priorData(isnan(priorData)) = 0;
    
        % Graph Data: 0.15s
        tmp                         = readgeoraster(fp_features+"/"+fnValid(iFN));
        tmp(tmp<=0)                 = 0;
        TE.OV.Index.Valid{iFN,1}    = find( (tmp>0) & (sum(priorData(:,:,:,iFN)~=0,3)>0) );
        TE.OV.X.Valid{iFN,1}        = tmp(TE.OV.Index.Valid{iFN,1});
        TE.OV.iFN.Valid{iFN,1}      = iFN.*ones(size(TE.OV.X.Valid{iFN,1} ,1),1);
    
        % Reduced Adjacency Matrices: 0.22s
        TE.OV.Adj.Valid{iFN,1} = sparse([]); 
        n = tsz * tsz;
        idx = TE.OV.Index.Valid{iFN,1};
        bw = sparse(idx, idx, 1, n, n);
        B = sparse_dilate_ultra(bw);
        C = B - bw;        % Subtract A from B
        [i, j, ~] = find(C);
        Bresult = sparse(i, j, 1, n, n);
        TE.OV.Adj.Valid{iFN,1} = Bresult(idx, idx);
    
        % Prepare Prior Data with Varying Year Size: 0.11s
        TE.OV.prior.Valid{iFN,1} = []; 
        tmp3 = [];
        for iP = 1:length(fp_prior)
            tmp31 = priorData(:,:,iP,iFN);
            tmp3 = [tmp3; tmp31(TE.OV.Index.Valid{iFN,1})'];
        end
        TE.OV.prior.Valid{iFN,1} = tmp3';
    end
    
    % Test
    priorData          = zeros([tsz, tsz, length(fp_prior), length(fnTest)]);
    TE.OV.Index.Test  = cell(length(fnTest),1);
    TE.OV.Adj.Test    = cell(length(fnTest),1); 
    TE.OV.prior.Test  = cell(length(fnTest),1); 
    TE.OV.X.Test      = cell(length(fnTest),1); 
    TE.OV.yr.Test     = cell(length(fnTest),1);  
    TE.OV.iFN.Test    = cell(length(fnTest),1); 
    for iFN = 1:length(fnTest)
    
        disp(iFN./length(fnTest))
        for iP = 1:length(fp_prior)
            priorData(:,:,iP,iFN)   = readgeoraster(fp_prior(iP)+fnTest(iFN));
        end
        priorData(:,:,:,iFN) = priorData(:,:,:,iFN)./sum(priorData(:,:,:,iFN),3);
        priorData(isnan(priorData)) = 0;
    
        % Graph Data: 0.15s
        tmp                         = readgeoraster(fp_features+"/"+fnTest(iFN));
        tmp(tmp<=0)                 = 0;
        TE.OV.Index.Test{iFN,1}    = find( (tmp>0) & (sum(priorData(:,:,:,iFN)~=0,3)>0) );
        TE.OV.X.Test{iFN,1}        = tmp(TE.OV.Index.Test{iFN,1});
        TE.OV.iFN.Test{iFN,1}      = iFN.*ones(size(TE.OV.X.Test{iFN,1} ,1),1);
    
        % Reduced Adjacency Matrices: 0.22s
        TE.OV.Adj.Test{iFN,1} = sparse([]); 
        n = tsz * tsz;
        idx = TE.OV.Index.Test{iFN,1};
        bw = sparse(idx, idx, 1, n, n);
        B = sparse_dilate_ultra(bw);
        C = B - bw;        % Subtract A from B
        [i, j, ~] = find(C);
        Bresult = sparse(i, j, 1, n, n);
        TE.OV.Adj.Test{iFN,1} = Bresult(idx, idx);
    
        % Prepare Prior Data with Varying Year Size: 0.11s
        TE.OV.prior.Test{iFN,1} = []; 
        tmp3 = [];
        for iP = 1:length(fp_prior)
            tmp31 = priorData(:,:,iP,iFN);
            tmp3 = [tmp3; tmp31(TE.OV.Index.Test{iFN,1})'];
        end
        TE.OV.prior.Test{iFN,1} = tmp3';
    end
    
    %% Normalize
    TE.OV.XTMM.Train      = cell(length(fnTrain),1);
    TE.OV.XTMM.Valid      = cell(length(fnValid),1); 
    TE.OV.XTMM.Test       = cell(length(fnTest),1); 
    
    XTrain = double(vertcat(TE.OV.X.Train{:}));
    muX = mean(log(XTrain));
    sigsqX = var(log(XTrain),1);
    XTrainNorm = (log(XTrain) - muX)./sqrt(sigsqX);
    minXNorm = min(XTrainNorm);
    maxXNorm = max(XTrainNorm);
    XTrainNormMinMax = (XTrainNorm-minXNorm)./(maxXNorm-minXNorm);
    
    for iFN = 1:length(fnTrain)
        TE.OV.XTMM.Train{iFN,1} = ((log(double(TE.OV.X.Train{iFN,1})) - muX)./sqrt(sigsqX)-minXNorm)./(maxXNorm-minXNorm);
    end
    for iFN = 1:length(fnValid)
        TE.OV.XTMM.Valid{iFN,1} = ((log(double(TE.OV.X.Valid{iFN,1})) - muX)./sqrt(sigsqX)-minXNorm)./(maxXNorm-minXNorm);
    end
    for iFN = 1:length(fnTest)
        TE.OV.XTMM.Test{iFN,1} = ((log(double(TE.OV.X.Test{iFN,1})) - muX)./sqrt(sigsqX)-minXNorm)./(maxXNorm-minXNorm);
    end
    
    %% Training
    [~,~] = mkdir(fp_tile + 'MODEL/GHSV');
    doOVTraining = 1;
    if doOVTraining == 1
        %
        [fig31,fig32,lineReconLoss,lineKL] = initializeOVfig();
        epoch = 0; iteration = 0;
        trailingAvgSqE = []; trailingAvgE = [];
        trailingAvgD = []; trailingAvgSqD = [];
        [pOV_encoder,pOV_decoder] = initializePOV(length(fp_prior),1);
        numEpochs = 100; numBatches = 1;
        numTiles = size(fnTrain,1)./numBatches;
        p_dropout = 0.2;
        learnRate = 1e-3;
        start = tic;
        %
        while epoch < numEpochs 
            epoch = epoch + 1; ibatch = 0;
            bG = reshape(randperm(length(fnTrain)), numTiles, numBatches);
            learnRate = ((epoch<numEpochs./2)*1e-2)+((epoch>=numEpochs./2)*1e-3);
            while ibatch < numBatches
    
                startIT = tic;
    
                iteration = iteration + 1; ibatch = ibatch + 1; disp([epoch, ibatch, iteration])
                xfn = bG(:,ibatch); 
 
                % Apply edge dropout
                upper_triangle = triu(blkdiag(TE.OV.Adj.Train{xfn}));
                idx_edges0 = find(upper_triangle==1);
                iDrop = randperm(size(idx_edges0,1),ceil(size(idx_edges0,1).*p_dropout));
                new_upper_triangle = upper_triangle;
                new_upper_triangle(idx_edges0(iDrop)) = 0;
                aX = new_upper_triangle + triu(new_upper_triangle, 1)';
    
                % Train: Evaluate the model loss and gradients. 
                [grad_pOV_encoder, grad_pOV_decoder, ...
                 reconLossTrain(iteration), KLTrain(iteration), ~, ~] = ...
                dlfeval(@modelOVlossOSB, pOV_encoder, pOV_decoder, vertcat(TE.OV.XTMM.Train{xfn}), ...
                        aX, vertcat(TE.OV.prior.Train{xfn}));
    
                % Valid and Test: Evaluate the model loss.
                if (iteration==1) || (mod(iteration, numBatches) == 0)
                    [~, ~, reconLossValid(iteration), KLValid(iteration), ~, ~] = ...
                    dlfeval(@modelOVlossOSB, pOV_encoder, pOV_decoder, vertcat(TE.OV.XTMM.Valid{:}), ...
                        blkdiag(TE.OV.Adj.Valid{:}), vertcat(TE.OV.prior.Valid{:}));
                    [~, ~, reconLossTest(iteration), KLTest(iteration), ~, ~] = ...
                    dlfeval(@modelOVlossOSB, pOV_encoder, pOV_decoder, vertcat(TE.OV.XTMM.Test{:}), ...
                        blkdiag(TE.OV.Adj.Test{:}), vertcat(TE.OV.prior.Test{:}));
                end
    
                % Update learnable parameters.  
                [pOV_encoder,trailingAvgE,trailingAvgSqE] = adamupdate(pOV_encoder, ...
                    grad_pOV_encoder,trailingAvgE,trailingAvgSqE,iteration,learnRate);
                [pOV_decoder,trailingAvgD,trailingAvgSqD] = adamupdate(pOV_decoder, ...
                    grad_pOV_decoder,trailingAvgD,trailingAvgSqD,iteration,learnRate);
                disp('---------------------------------------')
    
            end
        end
    
        D = duration(0,0,toc(start),Format="hh:mm:ss");
        for it = 1:iteration
            figure(fig31); title("Recon, Epoch: " + it + ", Iteration: " + it + ", Elapsed: " + string(D))
            addpoints(lineReconLoss.Train,it,double(reconLossTrain(it))); drawnow
            if (it==1) || (mod(it, numBatches) == 0)
                addpoints(lineReconLoss.Valid,it,double(reconLossValid(it))); drawnow
                addpoints(lineReconLoss.Test,it,double(reconLossTest(it))); drawnow
            end
            figure(fig32); title("KL, Epoch: " + it + ", Iteration: " + it + ", Elapsed: " + string(D))
            addpoints(lineKL.Train,it,double(KLTrain(it))); drawnow 
            if (it==1) || (mod(it, numBatches) == 0)
                addpoints(lineKL.Valid,it,double(KLValid(it))); drawnow 
                addpoints(lineKL.Test,it,double(KLTest(it))); drawnow 
            end
        end
        save(fp_tile+'MODEL/GHSV/GraphVSSM_OVparameters.mat', "pOV_decoder","pOV_encoder")
        savefig(fig31,fp_tile+'MODEL/GHSV/OV_ReconLoss.fig'); 
        savefig(fig32,fp_tile+'MODEL/GHSV/OV_KL.fig'); 
    else
        load(fp_tile+'MODEL/GHSV/GraphVSSM_OVparameters.mat', "pOV_decoder","pOV_encoder")
    end
    
    %% Inference
    fnInfer = 1;

    tmp                = readgeoraster("output_clipped/"+country+"/ZE/2020.tif");

    %%
    priorData          = zeros([size(tmp,1), size(tmp,2), length(fp_prior), length(fnInfer)]);
    TE.OV.Index.Infer  = cell(length(fnInfer),12);
    TE.OV.Adj.Infer    = cell(length(fnInfer),12); 
    TE.OV.prior.Infer  = cell(length(fnInfer),12); 
    TE.OV.X.Infer      = cell(length(fnInfer),12);  
    TE.OV.iFN.Infer    = cell(length(fnInfer),12); 
    mapRInfer          = cell(length(fnInfer),1); 

    fp_label        = string(listing.name(listing.isdir==0));
    fp_label        = erase(fp_label, ".tif");
    fp_label(fp_label==".DS_Store") = [];

    for iFN = 1:length(fnInfer)
        toc
        disp([iFN,length(fnInfer)])
        tic
        % Prior
        for iP = 1:length(fp_prior)
            priorData(:,:,iP,iFN)   = readgeoraster("output_clipped/"+country+"/ZV/"+fp_label(iP)+".tif");
            if iP == 1
                [~,mapRInfer{iFN,1}] = readgeoraster("output_clipped/"+country+"/ZV/"+fp_label(iP)+".tif");
            end
        end
        priorData(:,:,:,iFN) = priorData(:,:,:,iFN)./sum(priorData(:,:,:,iFN),3);
        priorData(isnan(priorData)) = 0;
    
        % Graph Data: 0.15s
        for yr = 1975:5:2030
            tmp                                     = readgeoraster("output_clipped/"+country+"/ZE/"+string(yr)+".tif");
            tmp(tmp<=0)                             = 0;
            TE.OV.Index.Infer{iFN,(yr-1975)/5+1}    = find( (tmp>0) );
            TE.OV.X.Infer{iFN,(yr-1975)/5+1}        = tmp(TE.OV.Index.Infer{iFN,(yr-1975)/5+1});
            TE.OV.iFN.Infer{iFN,(yr-1975)/5+1}      = iFN.*ones(size(TE.OV.X.Infer{iFN,(yr-1975)/5+1},1),1);
        end
    
        % Reduced Adjacency Matrices: 0.22s
        for yr = 1975:5:2030
    
            TE.OV.Adj.Infer{iFN,(yr-1975)/5+1} = sparse([]); 
            n = size(tmp,1) * size(tmp,2);
            idx = TE.OV.Index.Infer{iFN,(yr-1975)/5+1};
            bw = sparse(idx, idx, 1, n, n);
            B = sparse_dilate_ultra(bw);
            C = B - bw;        % Subtract A from B
            [i, j, ~] = find(C);
            Bresult = sparse(i, j, 1, n, n);
            TE.OV.Adj.Infer{iFN,(yr-1975)/5+1} = Bresult(idx, idx);
    
        end
    
    
        % Prepare Prior Data with Varying Year Size: 0.11s
        for yr = 1975:5:2030
            TE.OV.prior.Infer{iFN,(yr-1975)/5+1} = []; 
            tmp3 = [];
            for iP = 1:length(fp_prior)
                tmp31 = priorData(:,:,iP,iFN);
                tmp3 = [tmp3; tmp31(TE.OV.Index.Infer{iFN,(yr-1975)/5+1})'];
            end
            TE.OV.prior.Infer{iFN,(yr-1975)/5+1} = tmp3';
        end
    
    end
    
    %%
    for iFN = 1:length(fnInfer)
        for yr = 1975:5:2030
            TE.OV.XTMM.Infer{iFN,(yr-1975)/5+1} = ...
                ((log(double(TE.OV.X.Infer{iFN,(yr-1975)/5+1})) - muX)./sqrt(sigsqX)-minXNorm)./(maxXNorm-minXNorm);
        end
    end
    
    %%
    for yr = 1975:5:2030
    
        OV.p.Infer = zeros([size(tmp,1), size(tmp,2), length(fnInfer), length(fp_prior)]);
        p = vertcat(TE.OV.prior.Infer{:,(yr-1975)/5+1});
        p(sum(p,2)==0,:) = 1./length(fp_prior);
        sampled_theta = encoderOV(pOV_encoder, ...
                                  vertcat(TE.OV.XTMM.Infer{:,(yr-1975)/5+1}), ...
                                  blkdiag(TE.OV.Adj.Infer{:,(yr-1975)/5+1}), ...
                                  p);
        [row,col]   = ind2sub([size(tmp,1), size(tmp,2)],vertcat(TE.OV.Index.Infer{:,(yr-1975)/5+1}));
        idx4Da = sub2ind(size(OV.p.Infer), ...
                         repmat(row,[length(fp_prior),1]), ...
                         repmat(col,[length(fp_prior),1]), ...
                         repmat(vertcat(TE.OV.iFN.Infer{:,(yr-1975)/5+1}),[length(fp_prior),1]), ...
                         repelem(1:length(fp_prior),size(sampled_theta,1))' ...
                         );
        OV.p.Infer(idx4Da) = reshape(extractdata(sampled_theta),[],1);
    

        [~,~] = mkdir("output_clipped/"+country+ "/OUT/GHSV");
        for i = 1:length(fp_label)
            disp([yr,fp_label(i)])
            geotiffwrite("output_clipped/"+country+ "/OUT/GHSV"+'/'+string(yr)+"_"+string(fp_label(i))+'.tif', OV.p.Infer(:,:,1,i), mapRInfer{1,1});  
        end
    end
end