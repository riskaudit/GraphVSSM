function [OV] = prepareOV4TV(pOV_encoder,pOV_decoder, OV, TE, fnTrain, fnValid, fnTest, minMu_pTrain, maxMu_pTrain)

    %% Construct 5D arrays of OV outputs
    tsz = 48;
    OV.p.Train = zeros([tsz, tsz, length(fnTrain), 19, 2021-2016+1]);
    OV.tp.Train = zeros([tsz, tsz, length(fnTrain), 19, 2021-2016+1]);
    OV.XprimeTMM.Train = zeros([tsz, tsz, length(fnTrain), 13, 2021-2016+1]);
    OV.p.Valid = zeros([tsz, tsz, length(fnValid), 19, 2021-2016+1]);
    OV.tp.Valid = zeros([tsz, tsz, length(fnValid), 19, 2021-2016+1]);
    OV.XprimeTMM.Valid = zeros([tsz, tsz, length(fnValid), 13, 2021-2016+1]);
    OV.p.Test = zeros([tsz, tsz, length(fnTest), 19, 2021-2016+1]);
    OV.tp.Test = zeros([tsz, tsz, length(fnTest), 19, 2021-2016+1]);
    OV.XprimeTMM.Test = zeros([tsz, tsz, length(fnTest), 13, 2021-2016+1]);

    % Train
    bG = reshape(1:(length(fnTrain)), 55, 9);
    for ibatch = 1:9

        xfn = bG(:,ibatch); 
        X_TMM = vertcat(TE.OV.X.Train{xfn});
        [theta, sampled_theta] = encoderOV(pOV_encoder, X_TMM(:,1), ...
                                  blkdiag(TE.OV.Adj.Train{xfn}), vertcat(TE.OV.prior.Train{xfn}));
        X_prime       = decoderOV(pOV_decoder, blkdiag(TE.OV.Adj.Train{xfn}), sampled_theta);

        tmp = reshape(TE.OV.Index.Train(xfn,:)',[],1);
        [row,col]   = ind2sub([48 48],vertcat(tmp{:}));
        idx5Da = sub2ind(size(OV.p.Train), ...
                         repmat(row,[19,1]), ...
                         repmat(col,[19,1]), ...
                         repmat(vertcat(TE.OV.iFN.Train{xfn}),[19,1]), ...
                         repelem(1:19,size(sampled_theta,1))', ...
                         repmat(vertcat(TE.OV.yr.Train{xfn})-2016+1,[19,1]) ...
                         );
        OV.p.Train(idx5Da) = extractdata(sampled_theta);
        OV.tp.Train(idx5Da) = extractdata(theta);

        sz = size(OV.XprimeTMM.Train); sz(4) = 1;
        idx5Db = sub2ind(sz, ...
                         repmat(row,[sz(4),1]), ...
                         repmat(col,[sz(4),1]), ...
                         repmat(vertcat(TE.OV.iFN.Train{xfn}),[sz(4),1]), ...
                         repelem(1:sz(4),size(sampled_theta,1))', ...
                         repmat(vertcat(TE.OV.yr.Train{xfn})-2016+1,[sz(4),1]) ...
                         );
        OV.XprimeTMM.Train(idx5Db) = extractdata(X_prime);

    end

    % Valid
    bG = reshape(1:(length(fnValid)), length(fnValid), 1);
    for ibatch = 1:1

        xfn = bG(:,ibatch); 

        X_TMM = vertcat(TE.OV.X.Valid{xfn});
        [theta, sampled_theta] = encoderOV(pOV_encoder, X_TMM(:,1), ...
                                  blkdiag(TE.OV.Adj.Valid{xfn}), vertcat(TE.OV.prior.Valid{xfn}));
        X_prime       = decoderOV(pOV_decoder, blkdiag(TE.OV.Adj.Valid{xfn}), sampled_theta);

        tmp = reshape(TE.OV.Index.Valid(xfn,:)',[],1);
        [row,col]   = ind2sub([48 48],vertcat(tmp{:}));
        idx5Da = sub2ind(size(OV.p.Valid), ...
                         repmat(row,[19,1]), ...
                         repmat(col,[19,1]), ...
                         repmat(vertcat(TE.OV.iFN.Valid{xfn}),[19,1]), ...
                         repelem(1:19,size(sampled_theta,1))', ...
                         repmat(vertcat(TE.OV.yr.Valid{xfn})-2016+1,[19,1]) ...
                         );
        OV.p.Valid(idx5Da) = extractdata(sampled_theta);
        OV.tp.Valid(idx5Da) = extractdata(theta);

        sz = size(OV.XprimeTMM.Valid); sz(4) = 1;
        idx5Db = sub2ind(sz, ...
                         repmat(row,[sz(4),1]), ...
                         repmat(col,[sz(4),1]), ...
                         repmat(vertcat(TE.OV.iFN.Valid{xfn}),[sz(4),1]), ...
                         repelem(1:sz(4),size(sampled_theta,1))', ...
                         repmat(vertcat(TE.OV.yr.Valid{xfn})-2016+1,[sz(4),1]) ...
                         );
        OV.XprimeTMM.Valid(idx5Db) = extractdata(X_prime);

    end


    % Test
    bG = reshape(1:(length(fnTest)), length(fnTest), 1);
    for ibatch = 1:1

        xfn = bG(:,ibatch); 

        X_TMM = vertcat(TE.OV.X.Test{xfn});
        [theta, sampled_theta] = encoderOV(pOV_encoder, X_TMM(:,1), ...
                                  blkdiag(TE.OV.Adj.Test{xfn}), vertcat(TE.OV.prior.Test{xfn}));
        X_prime       = decoderOV(pOV_decoder, blkdiag(TE.OV.Adj.Test{xfn}), sampled_theta);

        tmp = reshape(TE.OV.Index.Test(xfn,:)',[],1);
        [row,col]   = ind2sub([48 48],vertcat(tmp{:}));
        idx5Da = sub2ind(size(OV.p.Test), ...
                         repmat(row,[19,1]), ...
                         repmat(col,[19,1]), ...
                         repmat(vertcat(TE.OV.iFN.Test{xfn}),[19,1]), ...
                         repelem(1:19,size(sampled_theta,1))', ...
                         repmat(vertcat(TE.OV.yr.Test{xfn})-2016+1,[19,1]) ...
                         );
        OV.p.Test(idx5Da) = extractdata(sampled_theta);
        OV.tp.Test(idx5Da) = extractdata(theta);

        sz = size(OV.XprimeTMM.Test); sz(4) = 1;
        idx5Db = sub2ind(sz, ...
                         repmat(row,[sz(4),1]), ...
                         repmat(col,[sz(4),1]), ...
                         repmat(vertcat(TE.OV.iFN.Test{xfn}),[sz(4),1]), ...
                         repelem(1:sz(4),size(sampled_theta,1))', ...
                         repmat(vertcat(TE.OV.yr.Test{xfn})-2016+1,[sz(4),1]) ...
                         );
        OV.XprimeTMM.Test(idx5Db) = extractdata(X_prime);

    end

    %% Rearrange these 5D arrays of OV into TV-friendly format

    % Train
    OV.TV.Index.Train   = cell(length(fnTrain),1);  
    OV.TV.iFN.Train     = cell(length(fnTrain),1);  
    OV.TV.yr.Train      = cell(length(fnTrain),1);  
    OV.TV.X.Train       = cell(length(fnTrain),1);   % use the output of TE (make sure all pixels have value)
    OV.TV.p.Train       = cell(length(fnTrain),1);   % use the output of OV
    OV.TV.tp.Train       = cell(length(fnTrain),1);   % use the output of OV
    OV.TV.Adj.Train     = cell(length(fnTrain),1);  
    for iFN = 1:length(fnTrain)

        indices = TE.OV.Index.Train(iFN,:)';
        OV.TV.Index.Train{iFN,1} = repmat(unique(vertcat(indices{:})),[2021-2016+1,1]);

        OV.TV.iFN.Train{iFN,1} = repmat(iFN,size(OV.TV.Index.Train{iFN,1}));
        OV.TV.yr.Train{iFN,1}  = repelem(2016:2021,size(OV.TV.Index.Train{iFN,1},1)./(2021-2016+1))';

        tmp = [];
        [row,col] = ind2sub([48 48],unique(vertcat(indices{:})));
        for yr = 2016:2021
            tmpPerYr = [];
            idx = sub2ind(size(TE.BH.Train), ...
                          row, col, ...
                          repmat(iFN,numel(row),1), ...
                          repmat(yr-2015,numel(row),1));
            tmpPerYr = [tmpPerYr; ((log(TE.BH.Train(idx))-minMu_pTrain)./(maxMu_pTrain-minMu_pTrain))'];
            for iX = 1:12
                idx = sub2ind(size(TE.XprimeTMM.Train), ...
                              row, col, ...
                              repmat(iFN,numel(row),1), ...
                              repmat(yr-2015,numel(row),1), ...
                              repmat(iX,numel(row),1) );
                tmpPerYr = [tmpPerYr; TE.XprimeTMM.Train(idx)'];
            end
            tmp = [tmp; tmpPerYr'];
        end
        OV.TV.X.Train{iFN,1} = tmp;

        tmp = [];
        for yr = 2016:2021
            tmpPerYr = [];
            for iP = 1:19
                idx = sub2ind(size(OV.p.Train), ...
                              row, col, ...
                              repmat(iFN,numel(row),1), ...
                              repmat(iP,numel(row),1), ...
                              repmat(yr-2015,numel(row),1) );
                tmpPerYr = [tmpPerYr; OV.p.Train(idx)'];
            end
            tmp = [tmp; tmpPerYr'];
        end
        OV.TV.p.Train{iFN,1} = tmp;

        tmp = [];
        for yr = 2016:2021
            tmpPerYr = [];
            for iP = 1:19
                idx = sub2ind(size(OV.tp.Train), ...
                              row, col, ...
                              repmat(iFN,numel(row),1), ...
                              repmat(iP,numel(row),1), ...
                              repmat(yr-2015,numel(row),1) );
                tmpPerYr = [tmpPerYr; OV.tp.Train(idx)'];
            end
            tmp = [tmp; tmpPerYr'];
        end
        OV.TV.tp.Train{iFN,1} = tmp;

        OV.TV.Adj.Train{iFN,1} = sparse([]); 
        bw = zeros(tsz*tsz, tsz*tsz);
        bw(sub2ind([tsz*tsz tsz*tsz], unique(vertcat(indices{:})), unique(vertcat(indices{:}))) ) = 1;
        D = bwdist(bw);
        tmp = ((D~=0)&(D<=1.5));
        for yr = 2016:2021
            OV.TV.Adj.Train{iFN,1} = blkdiag(OV.TV.Adj.Train{iFN,1}, ...
                                     tmp( unique(vertcat(indices{:})), unique(vertcat(indices{:}))) );
        end

    end

    % Valid
    OV.TV.Index.Valid   = cell(length(fnValid),1);  
    OV.TV.iFN.Valid     = cell(length(fnValid),1);  
    OV.TV.yr.Valid      = cell(length(fnValid),1);  
    OV.TV.X.Valid       = cell(length(fnValid),1);   % use the output of TE (make sure all pixels have value)
    OV.TV.p.Valid       = cell(length(fnValid),1);   % use the output of OV
    OV.TV.tp.Valid       = cell(length(fnValid),1);
    OV.TV.Adj.Valid     = cell(length(fnValid),1);  
    for iFN = 1:length(fnValid)

        indices = TE.OV.Index.Valid(iFN,:)';
        OV.TV.Index.Valid{iFN,1} = repmat(unique(vertcat(indices{:})),[2021-2016+1,1]);

        OV.TV.iFN.Valid{iFN,1} = repmat(iFN,size(OV.TV.Index.Valid{iFN,1}));
        OV.TV.yr.Valid{iFN,1}  = repelem(2016:2021,size(OV.TV.Index.Valid{iFN,1},1)./(2021-2016+1))';

        tmp = [];
        [row,col] = ind2sub([48 48],unique(vertcat(indices{:})));
        for yr = 2016:2021
            tmpPerYr = [];
            idx = sub2ind(size(TE.BH.Valid), ...
                          row, col, ...
                          repmat(iFN,numel(row),1), ...
                          repmat(yr-2015,numel(row),1));
            tmpPerYr = [tmpPerYr; ((log(TE.BH.Valid(idx))-minMu_pTrain)./(maxMu_pTrain-minMu_pTrain))'];
            for iX = 1:12
                idx = sub2ind(size(TE.XprimeTMM.Valid), ...
                              row, col, ...
                              repmat(iFN,numel(row),1), ...
                              repmat(yr-2015,numel(row),1), ...
                              repmat(iX,numel(row),1) );
                tmpPerYr = [tmpPerYr; TE.XprimeTMM.Valid(idx)'];
            end
            tmp = [tmp; tmpPerYr'];
        end
        OV.TV.X.Valid{iFN,1} = tmp;

        tmp = [];
        for yr = 2016:2021
            tmpPerYr = [];
            for iP = 1:19
                idx = sub2ind(size(OV.p.Valid), ...
                              row, col, ...
                              repmat(iFN,numel(row),1), ...
                              repmat(iP,numel(row),1), ...
                              repmat(yr-2015,numel(row),1) );
                tmpPerYr = [tmpPerYr; OV.p.Valid(idx)'];
            end
            tmp = [tmp; tmpPerYr'];
        end
        OV.TV.p.Valid{iFN,1} = tmp;

        tmp = [];
        for yr = 2016:2021
            tmpPerYr = [];
            for iP = 1:19
                idx = sub2ind(size(OV.tp.Valid), ...
                              row, col, ...
                              repmat(iFN,numel(row),1), ...
                              repmat(iP,numel(row),1), ...
                              repmat(yr-2015,numel(row),1) );
                tmpPerYr = [tmpPerYr; OV.tp.Valid(idx)'];
            end
            tmp = [tmp; tmpPerYr'];
        end
        OV.TV.tp.Valid{iFN,1} = tmp;

        OV.TV.Adj.Valid{iFN,1} = sparse([]); 
        bw = zeros(tsz*tsz, tsz*tsz);
        bw(sub2ind([tsz*tsz tsz*tsz], unique(vertcat(indices{:})), unique(vertcat(indices{:}))) ) = 1;
        D = bwdist(bw);
        tmp = ((D~=0)&(D<=1.5));
        for yr = 2016:2021
            OV.TV.Adj.Valid{iFN,1} = blkdiag(OV.TV.Adj.Valid{iFN,1}, ...
                                     tmp( unique(vertcat(indices{:})), unique(vertcat(indices{:}))) );
        end

    end

    % Test
    OV.TV.Index.Test   = cell(length(fnTest),1);  
    OV.TV.iFN.Test     = cell(length(fnTest),1);  
    OV.TV.yr.Test      = cell(length(fnTest),1);  
    OV.TV.X.Test       = cell(length(fnTest),1);   % use the output of TE (make sure all pixels have value)
    OV.TV.p.Test       = cell(length(fnTest),1);   % use the output of OV
    OV.TV.tp.Test       = cell(length(fnTest),1);
    OV.TV.Adj.Test     = cell(length(fnTest),1);  
    for iFN = 1:length(fnTest)

        indices = TE.OV.Index.Test(iFN,:)';
        OV.TV.Index.Test{iFN,1} = repmat(unique(vertcat(indices{:})),[2021-2016+1,1]);

        OV.TV.iFN.Test{iFN,1} = repmat(iFN,size(OV.TV.Index.Test{iFN,1}));
        OV.TV.yr.Test{iFN,1}  = repelem(2016:2021,size(OV.TV.Index.Test{iFN,1},1)./(2021-2016+1))';

        tmp = [];
        [row,col] = ind2sub([48 48],unique(vertcat(indices{:})));
        for yr = 2016:2021
            tmpPerYr = [];
            idx = sub2ind(size(TE.BH.Test), ...
                          row, col, ...
                          repmat(iFN,numel(row),1), ...
                          repmat(yr-2015,numel(row),1));
            tmpPerYr = [tmpPerYr; ((log(TE.BH.Test(idx))-minMu_pTrain)./(maxMu_pTrain-minMu_pTrain))'];
            for iX = 1:12
                idx = sub2ind(size(TE.XprimeTMM.Test), ...
                              row, col, ...
                              repmat(iFN,numel(row),1), ...
                              repmat(yr-2015,numel(row),1), ...
                              repmat(iX,numel(row),1) );
                tmpPerYr = [tmpPerYr; TE.XprimeTMM.Test(idx)'];
            end
            tmp = [tmp; tmpPerYr'];
        end
        OV.TV.X.Test{iFN,1} = tmp;

        tmp = [];
        for yr = 2016:2021
            tmpPerYr = [];
            for iP = 1:19
                idx = sub2ind(size(OV.p.Test), ...
                              row, col, ...
                              repmat(iFN,numel(row),1), ...
                              repmat(iP,numel(row),1), ...
                              repmat(yr-2015,numel(row),1) );
                tmpPerYr = [tmpPerYr; OV.p.Test(idx)'];
            end
            tmp = [tmp; tmpPerYr'];
        end
        OV.TV.p.Test{iFN,1} = tmp;

        tmp = [];
        for yr = 2016:2021
            tmpPerYr = [];
            for iP = 1:19
                idx = sub2ind(size(OV.tp.Test), ...
                              row, col, ...
                              repmat(iFN,numel(row),1), ...
                              repmat(iP,numel(row),1), ...
                              repmat(yr-2015,numel(row),1) );
                tmpPerYr = [tmpPerYr; OV.tp.Test(idx)'];
            end
            tmp = [tmp; tmpPerYr'];
        end
        OV.TV.tp.Test{iFN,1} = tmp;

        OV.TV.Adj.Test{iFN,1} = sparse([]); 
        bw = zeros(tsz*tsz, tsz*tsz);
        bw(sub2ind([tsz*tsz tsz*tsz], unique(vertcat(indices{:})), unique(vertcat(indices{:}))) ) = 1;
        D = bwdist(bw);
        tmp = ((D~=0)&(D<=1.5));
        for yr = 2016:2021
            OV.TV.Adj.Test{iFN,1} = blkdiag(OV.TV.Adj.Test{iFN,1}, ...
                                     tmp( unique(vertcat(indices{:})), unique(vertcat(indices{:}))) );
        end

    end
   
end

