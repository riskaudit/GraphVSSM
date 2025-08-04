function TE = prepareReducedAdj4OVTV(...
                                    TE, T, tsz, fp_prior, ...
                                    fnTrain, fnValid, fnTest, ...
                                    mu_pTrain)

    %% Train: 
    priorData          = zeros([tsz, tsz, length(fp_prior), length(fnTrain)]);
    TE.OV.Index.Train  = cell(length(fnTrain),T-2016+1);
    TE.OV.Adj.Train    = cell(length(fnTrain),1); 
    TE.OV.prior.Train  = cell(length(fnTrain),1); 
    TE.OV.X.Train      = cell(length(fnTrain),1); 
    TE.OV.yr.Train     = cell(length(fnTrain),1);  
    TE.OV.iFN.Train    = cell(length(fnTrain),1);  
    for iFN = 1:length(fnTrain)
        % disp(iFN), tic
        % Prior Data: 0.35s
        for iP = 1:length(fp_prior)
            priorData(:,:,iP,iFN) = readgeoraster(fp_prior(iP)+fnTrain(iFN));
        end
        % Valid Index: 0.10s
        for yr = 2016:T
            TE.OV.Index.Train{iFN,yr-2015} = find( (TE.BP.Train(:,:,iFN,yr-2015)>0.5) & (sum(priorData(:,:,:,iFN)~=0,3)>0) );
        end
        % Reduced Adjacency Matrices: 0.22s
        TE.OV.Adj.Train{iFN,1} = sparse([]); 
        for yr = 2016:T 
            bw = zeros(tsz*tsz, tsz*tsz);
            bw( sub2ind([tsz*tsz tsz*tsz], TE.OV.Index.Train{iFN,yr-2015}, TE.OV.Index.Train{iFN,yr-2015}) ) = 1;
            D = bwdist(bw); tmp = ((D~=0)&(D<=1.5));
            TE.OV.Adj.Train{iFN,1} = blkdiag(TE.OV.Adj.Train{iFN,1}, tmp(TE.OV.Index.Train{iFN,yr-2015}, TE.OV.Index.Train{iFN,yr-2015}) );
        end
        % Prepare Prior Data with Varying Year Size: 0.11s
        TE.OV.prior.Train{iFN,1} = []; 
        for yr = 2016:T 
            tmp3 = [];
            for iP = 1:length(fp_prior)
                tmp31 = priorData(:,:,iP,iFN);
                tmp3 = [tmp3; tmp31(TE.OV.Index.Train{iFN,yr-2015})'];
            end
            TE.OV.prior.Train{iFN,1} = [TE.OV.prior.Train{iFN,1}; tmp3'];
        end
        % Graph Data: 0.15s
        TE.OV.X.Train{iFN,1} = []; 
        TE.OV.yr.Train{iFN,1} = []; 
        TE.OV.iFN.Train{iFN,1} = []; 
        for yr = 2016:T 
            tmp3 = [];
            tmp31 = (log(TE.BH.Train(:,:,iFN,yr-2015)) - min(mu_pTrain))./(max(mu_pTrain)-min(mu_pTrain));
            tmp3 = [tmp3; tmp31(TE.OV.Index.Train{iFN,yr-2015})'];
            tmp32 = squeeze(TE.XprimeTMM.Train(:,:,iFN,yr-2015,:));
            for iX = 1:12
                tmp322 = squeeze(tmp32(:,:,iX));
                tmp3 = [tmp3; tmp322(TE.OV.Index.Train{iFN,yr-2015})'];
            end
            TE.OV.X.Train{iFN,1}  = [TE.OV.X.Train{iFN,1}; tmp3'];
            TE.OV.yr.Train{iFN,1} = [TE.OV.yr.Train{iFN,1}; yr.*ones(size(tmp3',1),1)];
            TE.OV.iFN.Train{iFN,1} = [TE.OV.iFN.Train{iFN,1}; iFN.*ones(size(tmp3',1),1)];
        end
        % toc
    end

    %% Valid: 
    priorData          = zeros([tsz, tsz, length(fp_prior), length(fnValid)]);
    TE.OV.Index.Valid  = cell(length(fnValid),T-2016+1);
    TE.OV.Adj.Valid    = cell(length(fnValid),1); sparse([]);
    TE.OV.prior.Valid  = cell(length(fnValid),1); 
    TE.OV.X.Valid      = cell(length(fnValid),1); 
    TE.OV.yr.Valid     = cell(length(fnValid),1);  
    TE.OV.iFN.Valid    = cell(length(fnValid),1);  
    for iFN = 1:length(fnValid)
        % disp(iFN), tic
        % Prior Data: 0.35s
        for iP = 1:length(fp_prior)
            priorData(:,:,iP,iFN) = readgeoraster(fp_prior(iP)+fnValid(iFN));
        end
        % Valid Index: 0.10s
        for yr = 2016:T
            TE.OV.Index.Valid{iFN,yr-2015} = find( (TE.BP.Valid(:,:,iFN,yr-2015)>0.5) & (sum(priorData(:,:,:,iFN)~=0,3)>0) );
        end
        % Reduced Adjacency Matrices: 0.22s
        TE.OV.Adj.Valid{iFN,1} = sparse([]);
        for yr = 2016:T 
            bw = zeros(tsz*tsz, tsz*tsz);
            bw( sub2ind([tsz*tsz tsz*tsz], TE.OV.Index.Valid{iFN,yr-2015}, TE.OV.Index.Valid{iFN,yr-2015}) ) = 1;
            D = bwdist(bw); tmp = ((D~=0)&(D<=1.5));
            TE.OV.Adj.Valid{iFN,1} = blkdiag(TE.OV.Adj.Valid{iFN,1}, tmp(TE.OV.Index.Valid{iFN,yr-2015}, TE.OV.Index.Valid{iFN,yr-2015}) );
        end
        % Prepare Prior Data with Varying Year Size: 0.11s
        TE.OV.prior.Valid{iFN,1} = []; 
        for yr = 2016:T 
            tmp3 = [];
            for iP = 1:length(fp_prior)
                tmp31 = priorData(:,:,iP,iFN);
                tmp3 = [tmp3; tmp31(TE.OV.Index.Valid{iFN,yr-2015})'];
            end
            TE.OV.prior.Valid{iFN,1} = [TE.OV.prior.Valid{iFN,1}; tmp3'];
        end
        % Graph Data: 0.15s
        TE.OV.X.Valid{iFN,1} = []; 
        TE.OV.yr.Valid{iFN,1} = []; 
        TE.OV.iFN.Valid{iFN,1} = []; 
        for yr = 2016:T 
            tmp3 = [];
            tmp31 = (log(TE.BH.Valid(:,:,iFN,yr-2015)) - min(mu_pTrain))./(max(mu_pTrain)-min(mu_pTrain));
            tmp3 = [tmp3; tmp31(TE.OV.Index.Valid{iFN,yr-2015})'];
            tmp32 = squeeze(TE.XprimeTMM.Valid(:,:,iFN,yr-2015,:));
            for iX = 1:12
                tmp322 = squeeze(tmp32(:,:,iX));
                tmp3 = [tmp3; tmp322(TE.OV.Index.Valid{iFN,yr-2015})'];
            end
            TE.OV.X.Valid{iFN,1}  = [TE.OV.X.Valid{iFN,1}; tmp3'];
            TE.OV.yr.Valid{iFN,1} = [TE.OV.yr.Valid{iFN,1}; yr.*ones(size(tmp3',1),1)];
            TE.OV.iFN.Valid{iFN,1} = [TE.OV.iFN.Valid{iFN,1}; iFN.*ones(size(tmp3',1),1)];
        end
        % toc
    end

    %% Test: 
    priorData          = zeros([tsz, tsz, length(fp_prior), length(fnTest)]);
    TE.OV.Index.Test  = cell(length(fnTest),T-2016+1);
    TE.OV.Adj.Test    = cell(length(fnTest),1); sparse([]);
    TE.OV.prior.Test  = cell(length(fnTest),1); 
    TE.OV.X.Test      = cell(length(fnTest),1); 
    TE.OV.yr.Test     = cell(length(fnTest),1);  
    TE.OV.iFN.Test    = cell(length(fnTest),1);  
    for iFN = 1:length(fnTest)
        % disp(iFN), tic
        % Prior Data: 0.35s
        for iP = 1:length(fp_prior)
            priorData(:,:,iP,iFN) = readgeoraster(fp_prior(iP)+fnTest(iFN));
        end
        % Test Index: 0.10s
        for yr = 2016:T
            TE.OV.Index.Test{iFN,yr-2015} = find( (TE.BP.Test(:,:,iFN,yr-2015)>0.5) & (sum(priorData(:,:,:,iFN)~=0,3)>0) );
        end
        % Reduced Adjacency Matrices: 0.22s
        TE.OV.Adj.Test{iFN,1} = sparse([]);
        for yr = 2016:T 
            bw = zeros(tsz*tsz, tsz*tsz);
            bw( sub2ind([tsz*tsz tsz*tsz], TE.OV.Index.Test{iFN,yr-2015}, TE.OV.Index.Test{iFN,yr-2015}) ) = 1;
            D = bwdist(bw); tmp = ((D~=0)&(D<=1.5));
            TE.OV.Adj.Test{iFN,1} = blkdiag(TE.OV.Adj.Test{iFN,1}, tmp(TE.OV.Index.Test{iFN,yr-2015}, TE.OV.Index.Test{iFN,yr-2015}) );
        end
        % Prepare Prior Data with Varying Year Size: 0.11s
        TE.OV.prior.Test{iFN,1} = []; 
        for yr = 2016:T 
            tmp3 = [];
            for iP = 1:length(fp_prior)
                tmp31 = priorData(:,:,iP,iFN);
                tmp3 = [tmp3; tmp31(TE.OV.Index.Test{iFN,yr-2015})'];
            end
            TE.OV.prior.Test{iFN,1} = [TE.OV.prior.Test{iFN,1}; tmp3'];
        end
        % Graph Data: 0.15s
        TE.OV.X.Test{iFN,1} = []; 
        TE.OV.yr.Test{iFN,1} = []; 
        TE.OV.iFN.Test{iFN,1} = []; 
        for yr = 2016:T 
            tmp3 = [];
            tmp31 = (log(TE.BH.Test(:,:,iFN,yr-2015)) - min(mu_pTrain))./(max(mu_pTrain)-min(mu_pTrain));
            tmp3 = [tmp3; tmp31(TE.OV.Index.Test{iFN,yr-2015})'];
            tmp32 = squeeze(TE.XprimeTMM.Test(:,:,iFN,yr-2015,:));
            for iX = 1:12
                tmp322 = squeeze(tmp32(:,:,iX));
                tmp3 = [tmp3; tmp322(TE.OV.Index.Test{iFN,yr-2015})'];
            end
            TE.OV.X.Test{iFN,1}  = [TE.OV.X.Test{iFN,1}; tmp3'];
            TE.OV.yr.Test{iFN,1} = [TE.OV.yr.Test{iFN,1}; yr.*ones(size(tmp3',1),1)];
            TE.OV.iFN.Test{iFN,1} = [TE.OV.iFN.Test{iFN,1}; iFN.*ones(size(tmp3',1),1)];
        end
        % toc
    end

end

