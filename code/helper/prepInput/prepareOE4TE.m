function OE = prepareOE4TE(tsz, fnTrain, fnValid, fnTest, numTiles, numBatches, ...
                           fID_flattenTrain, fID_flattenValid, fID_flattenTest, ...
                           year_e_flattenTrain, year_e_flattenValid, year_e_flattenTest, ...
                           IndexTrain, IndexValid, IndexTest, ...
                           aX0Train, aX0Valid, aX0Test, ...
                           pOE_encoder, pOE_decoder, ...
                           XTrainNormMinMax, XValidNormMinMax, XTestNormMinMax, ...
                           mu_pTrain, sigma_pTrain)


    % Train Set
    OE.BP.Train = zeros([tsz, tsz, length(fnTrain), 2021-2016+1]);
    OE.tBP.Train = zeros([tsz, tsz, length(fnTrain), 2021-2016+1]);
    OE.BHTMM.Train = zeros([tsz, tsz, length(fnTrain), 2021-2016+1]);
    OE.sBHTMM.Train = zeros([tsz, tsz, length(fnTrain), 2021-2016+1]);
    OE.mBHTMM.Train = zeros([tsz, tsz, length(fnTrain), 2021-2016+1]);
    OE.XprimeTMM.Train = zeros([tsz, tsz, length(fnTrain), 2021-2016+1, 12]);
    bG = reshape(1:length(fnTrain), numTiles, numBatches);
    for ibatch = 1:numBatches

        viz = 0; gradient = 0;
        xfn = bG(:,ibatch);
        iMB = find(ismember(fID_flattenTrain, xfn));
        aX = aX0Train(iMB,iMB);
        [q_binomial, ~, theta, muT_q, sigmaT_q, sampled_height] = ...
            encoderOE(pOE_encoder, XTrainNormMinMax(iMB,:), aX, 0.5, ...
                      min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain));
        [sampled_X_prime] = decoderOE(pOE_decoder, aX, [q_binomial sampled_height q_binomial.*sampled_height]);

        uniqueFID = unique(fID_flattenTrain(iMB,:));
        uniqueYR  = unique(year_e_flattenTrain(iMB,:));
        
        % 3.3s
        for i = 1:length(uniqueFID)
            for j = 1:length(uniqueYR)
                idx         = (fID_flattenTrain(iMB,:)==uniqueFID(i)) & (year_e_flattenTrain(iMB,:)==uniqueYR(j));
                indices     = IndexTrain{uniqueFID(i)};
                [row,col]   = ind2sub([48 48],indices);
                idx4Da      = sub2ind(size(OE.BP.Train), ...
                                 row, ...
                                 col, ...
                                 repmat(uniqueFID(i),numel(row),1), ...
                                 repmat(uniqueYR(j)-2015,numel(row),1));
                OE.BP.Train(idx4Da) = extractdata(q_binomial(idx));
                OE.tBP.Train(idx4Da) = extractdata(theta(idx));
                OE.BHTMM.Train(idx4Da) = (log(extractdata(sampled_height(idx)))-min(mu_pTrain))./(max(mu_pTrain)-min(mu_pTrain));
                OE.sBHTMM.Train(idx4Da) = extractdata(sigmaT_q(idx));
                OE.mBHTMM.Train(idx4Da) = extractdata(muT_q(idx));
            end
        end

        % 16s
        for i = 1:length(uniqueFID)
            for j = 1:length(uniqueYR)
                for k = 1:12
                    idx         = (fID_flattenTrain(iMB,:)==uniqueFID(i)) & (year_e_flattenTrain(iMB,:)==uniqueYR(j));
                    indices     = IndexTrain{uniqueFID(i)};
                    [row,col]   = ind2sub([48 48],indices);
                    idx5Da      = sub2ind(size(OE.XprimeTMM.Train), ...
                                     row, ...
                                     col, ...
                                     repmat(uniqueFID(i),numel(row),1), ...
                                     repmat(uniqueYR(j)-2015,numel(row),1), ...
                                     repmat(k,numel(row),1) );
                    OE.XprimeTMM.Train(idx5Da) = extractdata(sampled_X_prime(idx,k));
                end
            end
        end

    end

    % Valid Set
    OE.BP.Valid = zeros([tsz, tsz, length(fnValid), 2021-2016+1]);
    OE.tBP.Valid = zeros([tsz, tsz, length(fnValid), 2021-2016+1]);
    OE.BHTMM.Valid = zeros([tsz, tsz, length(fnValid), 2021-2016+1]);
    OE.sBHTMM.Valid = zeros([tsz, tsz, length(fnValid), 2021-2016+1]);
    OE.mBHTMM.Valid = zeros([tsz, tsz, length(fnValid), 2021-2016+1]);
    OE.XprimeTMM.Valid = zeros([tsz, tsz, length(fnValid), 2021-2016+1, 12]);
    viz = 0; gradient = 0;
    [q_binomial, ~, theta, muT_q, sigmaT_q, sampled_height] = ...
        encoderOE(pOE_encoder, XValidNormMinMax, aX0Valid, 0.5, ...
                  min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain));
    [sampled_X_prime] = decoderOE(pOE_decoder, aX0Valid, [q_binomial sampled_height q_binomial.*sampled_height]);
    uniqueFID = unique(fID_flattenValid);
    uniqueYR  = unique(year_e_flattenValid);
    % 4s
    for i = 1:length(uniqueFID)
        for j = 1:length(uniqueYR)
            idx         = (fID_flattenValid==uniqueFID(i)) & (year_e_flattenValid==uniqueYR(j));
            indices     = IndexValid{uniqueFID(i)};
            [row,col]   = ind2sub([48 48],indices);
            idx4Da      = sub2ind(size(OE.BP.Valid), ...
                             row, ...
                             col, ...
                             repmat(uniqueFID(i),numel(row),1), ...
                             repmat(uniqueYR(j)-2015,numel(row),1));
            OE.BP.Valid(idx4Da) = extractdata(q_binomial(idx));
            OE.tBP.Valid(idx4Da) = extractdata(theta(idx));
            OE.BHTMM.Valid(idx4Da) = (log(extractdata(sampled_height(idx)))-min(mu_pTrain))./(max(mu_pTrain)-min(mu_pTrain));
            OE.sBHTMM.Valid(idx4Da) = extractdata(sigmaT_q(idx));
            OE.mBHTMM.Valid(idx4Da) = extractdata(muT_q(idx));
        end
    end
    % 5s
    for i = 1:length(uniqueFID)
        for j = 1:length(uniqueYR)
            for k = 1:12
                idx         = (fID_flattenValid==uniqueFID(i)) & (year_e_flattenValid==uniqueYR(j));
                indices     = IndexValid{uniqueFID(i)};
                [row,col]   = ind2sub([48 48],indices);
                idx5Da      = sub2ind(size(OE.XprimeTMM.Valid), ...
                                 row, ...
                                 col, ...
                                 repmat(uniqueFID(i),numel(row),1), ...
                                 repmat(uniqueYR(j)-2015,numel(row),1), ...
                                 repmat(k,numel(row),1) );
                OE.XprimeTMM.Valid(idx5Da) = extractdata(sampled_X_prime(idx,k));
            end
        end
    end

    % Test Set
    OE.BP.Test = zeros([tsz, tsz, length(fnTest), 2021-2016+1]);
    OE.tBP.Test = zeros([tsz, tsz, length(fnTest), 2021-2016+1]);
    OE.BHTMM.Test = zeros([tsz, tsz, length(fnTest), 2021-2016+1]);
    OE.sBHTMM.Test = zeros([tsz, tsz, length(fnTest), 2021-2016+1]);
    OE.mBHTMM.Test = zeros([tsz, tsz, length(fnTest), 2021-2016+1]);
    OE.XprimeTMM.Test = zeros([tsz, tsz, length(fnTest), 2021-2016+1, 12]);
    viz = 0; gradient = 0;
    [q_binomial, ~, theta, muT_q, sigmaT_q, sampled_height] = ...
        encoderOE(pOE_encoder, XTestNormMinMax, aX0Test, 0.5, ...
                  min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain));
    [sampled_X_prime] = decoderOE(pOE_decoder, aX0Test, [q_binomial sampled_height q_binomial.*sampled_height]);
    uniqueFID = unique(fID_flattenTest);
    uniqueYR  = unique(year_e_flattenTest);
    % 4s
    for i = 1:length(uniqueFID)
        for j = 1:length(uniqueYR)
            idx         = (fID_flattenTest==uniqueFID(i)) & (year_e_flattenTest==uniqueYR(j));
            indices     = IndexTest{uniqueFID(i)};
            [row,col]   = ind2sub([48 48],indices);
            idx4Da      = sub2ind(size(OE.BP.Test), ...
                             row, ...
                             col, ...
                             repmat(uniqueFID(i),numel(row),1), ...
                             repmat(uniqueYR(j)-2015,numel(row),1));
            OE.BP.Test(idx4Da) = extractdata(q_binomial(idx));
            OE.tBP.Test(idx4Da) = extractdata(theta(idx));
            OE.BHTMM.Test(idx4Da) = (log(extractdata(sampled_height(idx)))-min(mu_pTrain))./(max(mu_pTrain)-min(mu_pTrain));
            OE.sBHTMM.Test(idx4Da) = extractdata(sigmaT_q(idx));
            OE.mBHTMM.Test(idx4Da) = extractdata(muT_q(idx));
        end
    end
    % 5s
    for i = 1:length(uniqueFID)
        for j = 1:length(uniqueYR)
            for k = 1:12
                idx         = (fID_flattenTest==uniqueFID(i)) & (year_e_flattenTest==uniqueYR(j));
                indices     = IndexTest{uniqueFID(i)};
                [row,col]   = ind2sub([48 48],indices);
                idx5Da      = sub2ind(size(OE.XprimeTMM.Test), ...
                                 row, ...
                                 col, ...
                                 repmat(uniqueFID(i),numel(row),1), ...
                                 repmat(uniqueYR(j)-2015,numel(row),1), ...
                                 repmat(k,numel(row),1) );
                OE.XprimeTMM.Test(idx5Da) = extractdata(sampled_X_prime(idx,k));
            end
        end
    end


end

