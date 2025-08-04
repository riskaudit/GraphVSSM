%% Initialize
clear all
close all
clc

%% Filepath

fp_tile         = "data/TILES/";
tsz             = 48;
fp_brgyID       = fp_tile + "brgyBoundary_10m/";
listing         = struct2table(dir(fp_brgyID));
fn              = string(listing.name(listing.isdir==0)); fn = fn(endsWith(fn, 'tif'));
fp_EO           = ["R", "G", "B", "B8_NIR", "B11_SWIR1"];
fp_prior        = fp_tile + "prior_" + ...
                  [ "C1"; "C2"; "C4"; "CHB"; "CWS"; "MWS"; ...
                    "N"; "PC2"; "RM1"; "RM2"; "S1"; "S2"; ...
                    "S3"; "S4"; "URA"; "URM"; "W1"; "W2"; "W3"] + "_10m/";
fp_aux_line     = "utility_lines_distance_from_" + ["roadsecondary" ; "roadprimary"; "roadothers"];
fp_Z_e          = "v3_10m" + [""; "_stddev"; "_numValid50cmPixels"];
fp_Xlabels      = [fp_EO'; "NDVI"; "NDBI"; "NDWI"; "BAEI"; "UI"; "NUACI"]';
fp_ALLlabels    = [fp_Xlabels'; "ROADS"]';

%% Load Data

% Split
T = readtable(fp_tile + "2025-05-04_08-33-34_datasplit.csv");
fnTrain = fn(T.train==1);
fnValid = fn(T.valid==1);
fnTest  = fn(T.test==1);

% Train: 90s
tic; trainOpt = 1;
[aX0Train, XTrainNormMinMax, mapRTrain, IndexTrain, mu_pTrain, sigma_pTrain, wTrain, ...
Z_e_flattenTrain, muXTrain, sigsqXTrain, minXNormTrain, maxXNormTrain, ...
p_binomialTrain, w_pTrain, w_mu_pTrain, w_sigma_pTrain, logminZe3, ...
fID_flattenTrain, year_e_flattenTrain, ...
Q1wTrain, Q1w_mu_pTrain, Q1w_sigma_pTrain, maxZef] = ...
prepareData(tsz, fp_EO, fnTrain, fp_brgyID, fp_tile, fp_aux_line, fp_Z_e, ...
trainOpt, [], [], [], [], [], [], [], [], []); toc
sum_wTrain = sum(wTrain);
sum_w_pTrain = sum(w_pTrain./min(w_pTrain));
sum_w_mu_pTrain = sum(w_mu_pTrain);
sum_w_sigma_pTrain = sum(w_sigma_pTrain);

% Valid: 16s
tic; trainOpt = 0;
[aX0Valid, XValidNormMinMax, mapRValid, IndexValid, mu_pValid, sigma_pValid, wValid, ...
Z_e_flattenValid, ~, ~, ~, ~, p_binomialValid, w_pValid, w_mu_pValid, w_sigma_pValid, ~, ...
fID_flattenValid, year_e_flattenValid, ~, ~, ~, ~] = ...
prepareData(tsz, fp_EO, fnValid, fp_brgyID, fp_tile, fp_aux_line, fp_Z_e, ...
trainOpt, logminZe3, minXNormTrain, maxXNormTrain, muXTrain, ...
sigsqXTrain, Q1wTrain, Q1w_mu_pTrain, Q1w_sigma_pTrain, maxZef); toc

% Test: 16s
tic; trainOpt = 0;
[aX0Test, XTestNormMinMax, mapRTest, IndexTest, mu_pTest, sigma_pTest, wTest, ...
Z_e_flattenTest, ~, ~, ~, ~, p_binomialTest, w_pTest, w_mu_pTest, w_sigma_pTest, ~, ...
fID_flattenTest, year_e_flattenTest, ~, ~, ~, ~] = ...
prepareData(tsz, fp_EO, fnTest, fp_brgyID, fp_tile, fp_aux_line, fp_Z_e, ...
trainOpt, logminZe3, minXNormTrain, maxXNormTrain, muXTrain, ...
sigsqXTrain, Q1wTrain, Q1w_mu_pTrain, Q1w_sigma_pTrain, maxZef); toc

%% OE Train
doOETraining = 0;
if doOETraining == 1

    numEpochs = 75; numBatches = 9;
    numTiles = size(fnTrain,1)./numBatches;
    
    [fig11,fig12,fig13,lineReconLoss,lineKL] = initializeOEfig();

    trailingAvgSqE = []; trailingAvgE = [];
    trailingAvgD = []; trailingAvgSqD = [];
    epoch = 0; iteration = 0;
    p_dropout = 0.20;
    [pOE_encoder,pOE_decoder] = initializePOE();

    start = tic;

    while epoch < numEpochs
        epoch = epoch + 1;
        learnRate = ((epoch<100)*1e-2)+((epoch>=100)*1e-3);
        bG = reshape(randperm(length(fnTrain)), numTiles, numBatches);
        ibatch = 0;
        while ibatch < numBatches
            iteration = iteration + 1; ibatch = ibatch + 1; disp([epoch, ibatch, iteration])
            xfn = bG(:,ibatch);
            iMB = find(ismember(fID_flattenTrain, xfn));

            % apply edge dropout
            upper_triangle = triu(aX0Train(iMB,iMB));
            idx_edges0 = find(upper_triangle==1);
            iDrop = randperm(size(idx_edges0,1),ceil(size(idx_edges0,1).*p_dropout));
            new_upper_triangle = upper_triangle;
            new_upper_triangle(idx_edges0(iDrop)) = 0;
            aX = new_upper_triangle + triu(new_upper_triangle, 1)';

            % Evaluate the model loss and gradients.
            viz = 0;
            gradient = 1;
    
            [grad_pOE_encoder, grad_pOE_decoder, ...
            reconLossTrain, KLBTrain, KLLTrain, loss, ...
            q_binomial, muT_q, sigmaT_q, sampled_height, sampled_X_prime] = ...
                dlfeval(@modelOEloss,...
                pOE_encoder, pOE_decoder, ...
                aX, XTrainNormMinMax(iMB,:), mu_pTrain(iMB,:), sigma_pTrain(iMB,:), ...
                wTrain(iMB,:), ...
                Z_e_flattenTrain(iMB,:), ...
                p_binomialTrain(iMB,:), ...
                w_pTrain(iMB,:), ...
                iteration, fp_ALLlabels, ...
                w_mu_pTrain(iMB,:), ...
                w_sigma_pTrain(iMB,:), ...
                viz, gradient, ...
                min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain), min(w_pTrain), logminZe3, ...
                sum_wTrain, sum_w_pTrain, sum_w_mu_pTrain, sum_w_sigma_pTrain);
            
    
            % Viz
            if (iteration==1) || (mod(iteration, numBatches) == 0)
                viz = 1;
                gradient = 0;
                iMB = find(ismember(fID_flattenTrain, 80));
                aX = aX0Train(iMB,iMB);
                [~, ~, ...
                ~, ~, ~, ~, ...
                ~, ~, ~, ~, ~] = ...
                    modelOEloss(...
                    pOE_encoder, pOE_decoder, ...
                    aX, XTrainNormMinMax(iMB,:), mu_pTrain(iMB,:), sigma_pTrain(iMB,:), wTrain(iMB,:), ...
                    Z_e_flattenTrain(iMB,:), ...
                    p_binomialTrain(iMB,:), w_pTrain(iMB,:), ...
                    iteration, fp_ALLlabels, w_mu_pTrain(iMB,:), w_sigma_pTrain(iMB,:), viz, gradient, ...
                    min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain), min(w_pTrain), logminZe3, ...
                    sum_wTrain, sum_w_pTrain, sum_w_mu_pTrain, sum_w_sigma_pTrain);
    
                % Valid
                viz = 0;
                gradient = 0;
                iMB = find(ismember(fID_flattenValid, randperm(length(fnValid),length(fnValid))));
                aX = aX0Valid(iMB,iMB);
                [~, ~, ...
                reconLossValid, KLBValid, KLLValid, ~, ...
                ~, ~, ~, ~, ~] = ...
                    modelOEloss(...
                    pOE_encoder, pOE_decoder, ...
                    aX, XValidNormMinMax(iMB,:), mu_pValid(iMB,:), sigma_pValid(iMB,:), wValid(iMB,:), ...
                    Z_e_flattenValid(iMB,:), ...
                    p_binomialValid(iMB,:), w_pValid(iMB,:), ...
                    iteration, fp_ALLlabels, w_mu_pValid(iMB,:), w_sigma_pValid(iMB,:), viz, gradient, ...
                    min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain), min(w_pTrain), logminZe3, ...
                    sum_wTrain, sum_w_pTrain, sum_w_mu_pTrain, sum_w_sigma_pTrain);
                
                % Test
                iMB = find(ismember(fID_flattenTest, randperm(length(fnTest),length(fnTest))));
                aX = aX0Test(iMB,iMB);
                [~, ~, ...
                reconLossTest, KLBTest, KLLTest, ~, ...
                ~, ~, ~, ~, ~] = ...
                    modelOEloss(...
                    pOE_encoder, pOE_decoder, ...
                    aX, XTestNormMinMax(iMB,:), mu_pTest(iMB,:), sigma_pTest(iMB,:), wTest(iMB,:), ...
                    Z_e_flattenTest(iMB,:), ...
                    p_binomialTest(iMB,:), w_pTest(iMB,:), ...
                    iteration, fp_ALLlabels, w_mu_pTest(iMB,:), sigma_pTest(iMB,:), viz, gradient, ...
                    min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain), min(w_pTrain), logminZe3, ...
                    sum_wTrain, sum_w_pTrain, sum_w_mu_pTrain, sum_w_sigma_pTrain);
    
                % 
                D = duration(0,0,toc(start),Format="hh:mm:ss");
                figure(fig11);
                title("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                addpoints(lineReconLoss.Valid,iteration,double(reconLossValid)); drawnow
                addpoints(lineReconLoss.Test,iteration,double(reconLossTest)); drawnow
    
                figure(fig12);
                title("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                addpoints(lineKL.BValid,iteration,double(KLBValid)); drawnow 
                addpoints(lineKL.BTest,iteration,double(KLBTest)); drawnow 
    
                figure(fig13);
                title("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                addpoints(lineKL.LValid,iteration,double(KLLValid)); drawnow 
                addpoints(lineKL.LTest,iteration,double(KLLTest)); drawnow 
    
            end
    
            
            % Update learnable parameters.  
            [pOE_encoder,trailingAvgE,trailingAvgSqE] = adamupdate(pOE_encoder, ...
                grad_pOE_encoder,trailingAvgE,trailingAvgSqE,iteration,learnRate);
            [pOE_decoder, trailingAvgD, trailingAvgSqD] = adamupdate(pOE_decoder, ...
                grad_pOE_decoder,trailingAvgD,trailingAvgSqD,iteration,learnRate);
    
            D = duration(0,0,toc(start),Format="hh:mm:ss");
            figure(fig11);
            title("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
            addpoints(lineReconLoss.Train,iteration,double(reconLossTrain)); drawnow 
    
            figure(fig12);
            title("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
            addpoints(lineKL.BTrain,iteration,double(KLBTrain)); drawnow 
    
            figure(fig13);
            title("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
            addpoints(lineKL.LTrain,iteration,double(KLLTrain)); drawnow 
    
            disp('---------------------------------------')
        end
    
    end
    save("GraphVSSM_OEparameters.mat","pOE_decoder","pOE_encoder")
else
    load("GraphVSSM_OEparameters.mat","pOE_decoder","pOE_encoder")
end

%% TE Train
% Prepare OE Outputs as TE Inputs: 191s
numBatches = 9;
numTiles = size(fnTrain,1)./numBatches;
OE = prepareOE4TE( tsz, fnTrain, fnValid, fnTest, numTiles, numBatches, ...
                   fID_flattenTrain, fID_flattenValid, fID_flattenTest, ...
                   year_e_flattenTrain, year_e_flattenValid, year_e_flattenTest, ...
                   IndexTrain, IndexValid, IndexTest, ...
                   aX0Train, aX0Valid, aX0Test, ...
                   pOE_encoder, pOE_decoder, ...
                   XTrainNormMinMax, XValidNormMinMax, XTestNormMinMax, ...
                   mu_pTrain, sigma_pTrain);

% Weight: 9s
TE = getTEInputWeights(OE, tsz, fnTrain, fnValid, fnTest);

 %%
doTETraining = 0;
if doTETraining == 1
    [fig21,fig22,fig23,fig24,lineReconLoss,lineKL] = initializeTEfig();
    epoch = 0; iteration = 0;
    trailingAvgSqE = []; trailingAvgE = [];
    trailingAvgD = []; trailingAvgSqD = [];
    [pTE_encoder,pTE_decoder] = initializePTE();
    numEpochs = 100; numBatches = 3;
    numTiles = size(fnTrain,1)./numBatches;
    p_dropout = 0.20;
    figure(1); clf; figure(2); clf
    start = tic;
    bG = reshape(randperm(length(fnTrain)), numTiles, numBatches);
    numBatches = 1;

    while epoch < numEpochs 
        epoch = epoch + 1;
        
        ibatch = 0;

        learnRate = ((epoch<50)*1e-2)+((epoch>=50)*1e-3); 

        while ibatch < numBatches
            startIT = tic;
            iteration = iteration + 1; ibatch = ibatch + 1; disp([epoch, ibatch, iteration])
            
            xfn = bG(:,ibatch);
            iMB = find(ismember(fID_flattenTrain, xfn));

            % apply edge dropout
            upper_triangle = triu(aX0Train(iMB,iMB));
            idx_edges0 = find(upper_triangle==1);
            iDrop = randperm(size(idx_edges0,1),ceil(size(idx_edges0,1).*p_dropout));
            new_upper_triangle = upper_triangle;
            new_upper_triangle(idx_edges0(iDrop)) = 0;
            aX = new_upper_triangle + triu(new_upper_triangle, 1)';
    
            % Train: Evaluate the model loss and gradients.   
            [grad_pTE_encoder, grad_pTE_decoder, ...
             reconLossTrain, KLTrain, ~, ~, ~, ~, ~, ~, ~] = ...
            dlfeval(@modelTEloss, pTE_encoder, pTE_decoder, aX, ...
            OE.BP.Train(:,:,xfn,:), OE.tBP.Train(:,:,xfn,:), OE.BHTMM.Train(:,:,xfn,:), ...
            OE.sBHTMM.Train(:,:,xfn,:), OE.mBHTMM.Train(:,:,xfn,:), OE.XprimeTMM.Train(:,:,xfn,:,:), ...
            TE.wBP.Train(:,:,xfn,:), TE.wBHTMM.Train(:,:,xfn,:), ...
            TE.wsBHTMM.Train(:,:,xfn,:), TE.wmBHTMM.Train(:,:,xfn,:), TE.wXprimeTMM.Train(:,:,xfn,:,:), ...
            year_e_flattenTrain(iMB),...
            min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain), 1, 0);

            % Valid and Test: Evaluate the model loss and gradients. 
            if (iteration==1) || (mod(iteration, numBatches) == 0)

                % Visualization (Sanity Check)
                xfn = 80;
                iMB = find(ismember(fID_flattenTrain, xfn));
                aX  = aX0Train(iMB,iMB);
                [~, ~, ~, ~, ...
                 post_samp_BP, ~, ~, post_samp_BH, ...
                 ~, ~, recon_sampled_X_primeTMinMax] = ...
                dlfeval(@modelTEloss, pTE_encoder, pTE_decoder, aX, ...
                OE.BP.Train(:,:,xfn,:), OE.tBP.Train(:,:,xfn,:), OE.BHTMM.Train(:,:,xfn,:), ...
                OE.sBHTMM.Train(:,:,xfn,:), OE.mBHTMM.Train(:,:,xfn,:), OE.XprimeTMM.Train(:,:,xfn,:,:), ...
                TE.wBP.Train(:,:,xfn,:), TE.wBHTMM.Train(:,:,xfn,:), ...
                TE.wsBHTMM.Train(:,:,xfn,:), TE.wmBHTMM.Train(:,:,xfn,:), TE.wXprimeTMM.Train(:,:,xfn,:,:), ...
                year_e_flattenTrain(iMB),...
                min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain), 0, 1);
                [figTEBH, figTEBP, figTEXPrime] = plotTrainingVizTE(OE.BP.Train(:,:,xfn,:), post_samp_BP, OE.BHTMM.Train(:,:,xfn,:), post_samp_BH, OE.XprimeTMM.Train(:,:,xfn,:,:), recon_sampled_X_primeTMinMax, iteration, min(mu_pTrain), max(mu_pTrain));

                % Update figureValid
                iMB = find(ismember( fID_flattenValid, 1:length(fnValid) ));
                aX  = aX0Valid(iMB,iMB);
                [~, ~, ...
                 reconLossValid, KLValid, ~, ~, ~, ~, ~, ~, ~] = ...
                dlfeval(@modelTEloss, pTE_encoder, pTE_decoder, aX, ...
                OE.BP.Valid, OE.tBP.Valid, OE.BHTMM.Valid, ...
                OE.sBHTMM.Valid, OE.mBHTMM.Valid, OE.XprimeTMM.Valid, ...
                TE.wBP.Valid, TE.wBHTMM.Valid, ...
                TE.wsBHTMM.Valid, TE.wmBHTMM.Valid, TE.wXprimeTMM.Valid, ...
                year_e_flattenValid(iMB),...
                min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain), 0, 0);

                D = duration(0,0,toc(start),Format="hh:mm:ss");
                figure(fig21); sgtitle("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                for i = 1:6
                    subplot(1,6,i); 
                    if      i ~=6
                            addpoints(lineReconLoss.Valid.BP(i),iteration,double(reconLossValid.BP(i))); drawnow 
                    else 
                            addpoints(lineReconLoss.Valid.BP(i),iteration,mean(double(reconLossValid.BP))); drawnow 
                    end
                end
                figure(fig22); sgtitle("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                for i = 1:6
                    subplot(1,6,i); 
                    if      i ~=6
                            addpoints(lineReconLoss.Valid.BH(i),iteration,double(reconLossValid.BH(i))); drawnow 
                    else 
                            addpoints(lineReconLoss.Valid.BH(i),iteration,mean(double(reconLossValid.BH))); drawnow 
                    end
                end
                figure(fig23); sgtitle("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                for i = 1:6
                    subplot(1,6,i); 
                    if      i ~=6
                            addpoints(lineKL.Valid.BP(i),iteration,double(KLValid.BP(i))); drawnow 
                    else 
                            addpoints(lineKL.Valid.BP(i),iteration,mean(double(KLValid.BP))); drawnow 
                    end
                end
                            figure(fig24); sgtitle("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                for i = 1:6
                    subplot(1,6,i); 
                    if      i ~=6
                            addpoints(lineKL.Valid.BH(i),iteration,double(KLValid.BH(i))); drawnow 
                    else 
                            addpoints(lineKL.Valid.BH(i),iteration,mean(double(KLValid.BH))); drawnow 
                    end
                end

                % Update figureTest
                iMB = find(ismember( fID_flattenTest, 1:length(fnTest) ));
                aX  = aX0Test(iMB,iMB);
                [~, ~, ...
                 reconLossTest, KLTest, ~, ~, ~, ~, ~, ~, ~] = ...
                dlfeval(@modelTEloss, pTE_encoder, pTE_decoder, aX, ...
                OE.BP.Test,OE.tBP.Test, OE.BHTMM.Test, ...
                OE.sBHTMM.Test, OE.mBHTMM.Test, OE.XprimeTMM.Test, ...
                TE.wBP.Test, TE.wBHTMM.Test, ...
                TE.wsBHTMM.Test, TE.wmBHTMM.Test, TE.wXprimeTMM.Test, ...
                year_e_flattenTest(iMB),...
                min(mu_pTrain), max(mu_pTrain), min(sigma_pTrain), max(sigma_pTrain), 0, 0);

                D = duration(0,0,toc(start),Format="hh:mm:ss");
                figure(fig21); sgtitle("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                for i = 1:6
                    subplot(1,6,i); 
                    if      i ~=6
                            addpoints(lineReconLoss.Test.BP(i),iteration,double(reconLossTest.BP(i))); drawnow 
                    else 
                            addpoints(lineReconLoss.Test.BP(i),iteration,mean(double(reconLossTest.BP))); drawnow 
                    end
                end
                figure(fig22); sgtitle("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                for i = 1:6
                    subplot(1,6,i); 
                    if      i ~=6
                            addpoints(lineReconLoss.Test.BH(i),iteration,double(reconLossTest.BH(i))); drawnow 
                    else 
                            addpoints(lineReconLoss.Test.BH(i),iteration,mean(double(reconLossTest.BH))); drawnow 
                    end
                end
                figure(fig23); sgtitle("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                for i = 1:6
                    subplot(1,6,i); 
                    if      i ~=6
                            addpoints(lineKL.Test.BP(i),iteration,double(KLTest.BP(i))); drawnow 
                    else 
                            addpoints(lineKL.Test.BP(i),iteration,mean(double(KLTest.BP))); drawnow 
                    end
                end
                figure(fig24); sgtitle("Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                for i = 1:6
                    subplot(1,6,i); 
                    if      i ~=6
                            addpoints(lineKL.Test.BH(i),iteration,double(KLTest.BH(i))); drawnow 
                    else 
                            addpoints(lineKL.Test.BH(i),iteration,mean(double(KLTest.BH))); drawnow 
                    end
                end


            end

            % Update learnable parameters.  
            [pTE_encoder,trailingAvgE,trailingAvgSqE] = adamupdate(pTE_encoder, ...
                grad_pTE_encoder,trailingAvgE,trailingAvgSqE,iteration,learnRate);
            [pTE_decoder,trailingAvgD,trailingAvgSqD] = adamupdate(pTE_decoder, ...
                grad_pTE_decoder,trailingAvgD,trailingAvgSqD,iteration,learnRate);

            % Update figureTraining
            D = duration(0,0,toc(start),Format="hh:mm:ss");
            figure(fig21); sgtitle("ReconLossBP, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
            for i = 1:6
                subplot(1,6,i); 
                if      i ~=6
                        addpoints(lineReconLoss.Train.BP(i),iteration,double(reconLossTrain.BP(i))); 
                else 
                        addpoints(lineReconLoss.Train.BP(i),iteration,mean(double(reconLossTrain.BP))); 
                end
            end
            figure(fig22); sgtitle("ReconLossBH, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
            for i = 1:6
                subplot(1,6,i); 
                if      i ~=6
                        addpoints(lineReconLoss.Train.BH(i),iteration,double(reconLossTrain.BH(i))); 
                else 
                        addpoints(lineReconLoss.Train.BH(i),iteration,mean(double(reconLossTrain.BH))); 
                end
            end
            figure(fig23); sgtitle("KLBP, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
            for i = 1:6
                subplot(1,6,i); 
                if      i ~=6
                        addpoints(lineKL.Train.BP(i),iteration,double(KLTrain.BP(i))); 
                else 
                        addpoints(lineKL.Train.BP(i),iteration,mean(double(KLTrain.BP))); 
                end
            end
            figure(fig24); sgtitle("KLBH, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
            for i = 1:6
                subplot(1,6,i); 
                if      i ~=6
                        addpoints(lineKL.Train.BH(i),iteration,double(KLTrain.BH(i))); 
                else 
                        addpoints(lineKL.Train.BH(i),iteration,mean(double(KLTrain.BH))); 
                end
            end
    
            toc(startIT)
            disp('---------------------------------------')

        end
    end
    %
    save("GraphVSSM_TEparameters.mat","pTE_decoder","pTE_encoder")
else
    load("GraphVSSM_TEparameters.mat","pTE_decoder","pTE_encoder")
end

%% OV Train
% Prepare TE Outputs as OV Inputs. Downstream up to T = 2021. 100s
T = 2021;
TE = prepareTE4OV(T,TE,pTE_encoder, pTE_decoder,...
                    OE, ...% Train, Valid, Test
                    aX0Train, aX0Valid, aX0Test, ... % Train
                    fnTrain, fnValid, fnTest, ...
                    fID_flattenTrain, fID_flattenValid, fID_flattenTest, ...
                    year_e_flattenTrain, year_e_flattenValid, year_e_flattenTest, ...
                    IndexTrain, IndexValid, IndexTest, ...
                    mu_pTrain, sigma_pTrain, ...
                    tsz);
% Prepare (reduced) covariance matrix and adjacency matrix: 167s
TE = prepareReducedAdj4OVTV(TE, T, tsz, fp_prior, fnTrain, fnValid, fnTest, mu_pTrain);
% Prepare OV Weights
w_prior = 1./(var(vertcat(TE.OV.prior.Train{:}),1));
OV = getOVInputWeights(TE); 
%%
doOVTraining = 0;
if doOVTraining == 1
    
    [fig31,fig32,lineReconLoss,lineKL] = initializeOVfig();
    epoch = 0; iteration = 0;
    trailingAvgSqE = []; trailingAvgE = [];
    trailingAvgD = []; trailingAvgSqD = [];
    [pOV_encoder,pOV_decoder] = initializePOV(size(TE.OV.prior.Train{1,1},2),1);
    numEpochs = 150; numBatches = 1;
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

            % apply edge dropout
            upper_triangle = triu(blkdiag(TE.OV.Adj.Train{xfn}));
            idx_edges0 = find(upper_triangle==1);
            iDrop = randperm(size(idx_edges0,1),ceil(size(idx_edges0,1).*p_dropout));
            new_upper_triangle = upper_triangle;
            new_upper_triangle(idx_edges0(iDrop)) = 0;
            aX = new_upper_triangle + triu(new_upper_triangle, 1)';

            % Train: Evaluate the model loss and gradients. 
            [grad_pOV_encoder, grad_pOV_decoder, ...
             reconLossTrain, KLTrain, ~, ~] = ...
            dlfeval(@modelOVloss, pOV_encoder, pOV_decoder, vertcat(TE.OV.X.Train{xfn}), ...
                    aX, vertcat(TE.OV.prior.Train{xfn}), vertcat(OV.wX.Train{xfn}), vertcat(OV.wP.Train{xfn}), w_prior, 0);

            
            % Valid and Test: Evaluate the model loss.
            if (iteration==1) || (mod(iteration, numBatches*5) == 0)
                
                xfn = 80;
                [~, ~, ~, ~, sampled_theta, XpTMM] = ...
                dlfeval(@modelOVloss, pOV_encoder, pOV_decoder, vertcat(TE.OV.X.Train{xfn}), ...
                        blkdiag(TE.OV.Adj.Train{xfn}), vertcat(TE.OV.prior.Train{xfn}), vertcat(OV.wX.Train{xfn}), vertcat(OV.wP.Train{xfn}), w_prior, 1);
                [figOVTheta, figOVXPrime] = plotTrainingVizOV(TE.OV.X.Train{xfn}, XpTMM, TE.OV.prior.Train{xfn}, sampled_theta, TE.OV.Index.Train(xfn,:), iteration);

                [~, ~, reconLossValid, KLValid, ~, ~] = ...
                dlfeval(@modelOVloss, pOV_encoder, pOV_decoder, vertcat(TE.OV.X.Valid{:}), ...
                        blkdiag(TE.OV.Adj.Valid{:}), vertcat(TE.OV.prior.Valid{:}), vertcat(OV.wX.Valid{:}), vertcat(OV.wP.Valid{:}), w_prior, 0);
                [~, ~, reconLossTest, KLTest, ~, ~] = ...
                dlfeval(@modelOVloss, pOV_encoder, pOV_decoder, vertcat(TE.OV.X.Test{:}), ...
                        blkdiag(TE.OV.Adj.Test{:}), vertcat(TE.OV.prior.Test{:}), vertcat(OV.wX.Test{:}), vertcat(OV.wP.Test{:}), w_prior, 0);

                D = duration(0,0,toc(start),Format="hh:mm:ss");
                figure(fig31); title("Recon, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                addpoints(lineReconLoss.Valid,iteration,double(reconLossValid)); drawnow
                addpoints(lineReconLoss.Test,iteration,double(reconLossTest)); drawnow
                figure(fig32); title("KL, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                addpoints(lineKL.Valid,iteration,double(KLValid)); drawnow 
                addpoints(lineKL.Test,iteration,double(KLTest)); drawnow 

            end

            D = duration(0,0,toc(start),Format="hh:mm:ss");
            figure(fig31); title("Recon, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
            addpoints(lineReconLoss.Train,iteration,double(reconLossTrain)); drawnow
            figure(fig32); title("KL, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
            addpoints(lineKL.Train,iteration,double(KLTrain)); drawnow 

            % Update learnable parameters.  
            [pOV_encoder,trailingAvgE,trailingAvgSqE] = adamupdate(pOV_encoder, ...
                grad_pOV_encoder,trailingAvgE,trailingAvgSqE,iteration,learnRate);
            [pOV_decoder,trailingAvgD,trailingAvgSqD] = adamupdate(pOV_decoder, ...
                grad_pOV_decoder,trailingAvgD,trailingAvgSqD,iteration,learnRate);
            disp('---------------------------------------')

        end
    end
    %
    save("GraphVSSM_OVparameters.mat", "pOV_decoder","pOV_encoder")
else
    load("GraphVSSM_OVparameters.mat", "pOV_decoder","pOV_encoder")
end

%% TV Train
% Forward and obtain OV outputs in 5D array: 127s
OV = prepareOV4TV(pOV_encoder,pOV_decoder,OV,TE,...
    fnTrain,fnValid,fnTest,min(mu_pTrain),max(mu_pTrain));

% Prepare TV Weights
TV = getTVInputWeights(OV);

%% Train
doTVTraining = 1;
if doTVTraining == 1
    
    [fig41,fig42,fig43,fig44,lineReconLoss,lineKL] = initializeTVfig();
    epoch = 0; iteration = 0;
    trailingAvgSqE = []; trailingAvgE = [];
    trailingAvgD = []; trailingAvgSqD = [];
    [pTV_encoder,pTV_decoder] = initializePTV();
    numEpochs = 100; numBatches = 5;
    numTiles = size(fnTrain,1)./numBatches;
    p_dropout = 0.2;
    learnRate = 1e-3;
    start = tic;


    bG = reshape(randperm(length(fnTrain)), numTiles, numBatches);
    numBatches = 1;

    %
    while epoch < numEpochs 
        epoch = epoch + 1; ibatch = 0;
        % bG = reshape(randperm(length(fnTrain)), numTiles, numBatches);
        learnRate = ((epoch<(numEpochs./2))*1e-2)+((epoch>=(numEpochs./2))*1e-3);
        while ibatch < numBatches

            startIT = tic;
            iteration = iteration + 1; ibatch = ibatch + 1; disp([epoch, ibatch, iteration])
            xfn = bG(:,ibatch); 

            % Apply edge dropout
            upper_triangle = triu(blkdiag(OV.TV.Adj.Train{xfn}));
            idx_edges0 = find(upper_triangle==1);
            iDrop = randperm(size(idx_edges0,1),ceil(size(idx_edges0,1).*p_dropout));
            new_upper_triangle = upper_triangle;
            new_upper_triangle(idx_edges0(iDrop)) = 0;
            aX = new_upper_triangle + triu(new_upper_triangle, 1)';

            % Train: Evaluate the model loss and gradients. 
            [grad_pTV_encoder, grad_pTV_decoder, ...
             reconLossTrain, KLTrain, ~, ~, ~] = ...
            dlfeval(@modelTVloss, pTV_encoder, pTV_decoder, ...
                    vertcat(OV.TV.X.Train{xfn}), ...
                    aX, vertcat(OV.TV.p.Train{xfn}), vertcat(OV.TV.tp.Train{xfn}), vertcat(OV.TV.yr.Train{xfn}), ...
                    vertcat(TV.wX.Train{xfn}), vertcat(TV.wP.Train{xfn}), 1, 0);

            % Valid and Test: Evaluate the model loss and gradients. 
            if (iteration==1) || (mod(iteration, numBatches) == 0)
                [~, ~, reconLossValid, KLValid, ~, ~, ~] = ...
                dlfeval(@modelTVloss, pTV_encoder, pTV_decoder, ...
                        vertcat(OV.TV.X.Valid{:}), blkdiag(OV.TV.Adj.Valid{:}), ...
                        vertcat(OV.TV.p.Valid{:}), vertcat(OV.TV.tp.Valid{:}), vertcat(OV.TV.yr.Valid{:}), ...
                        vertcat(TV.wX.Valid{:}), vertcat(TV.wP.Valid{:}), 0, 0); 
                [~, ~, reconLossTest, KLTest, ~, ~, ~] = ...
                dlfeval(@modelTVloss, pTV_encoder, pTV_decoder, ...
                        vertcat(OV.TV.X.Test{:}), blkdiag(OV.TV.Adj.Test{:}), ...
                        vertcat(OV.TV.p.Test{:}), vertcat(OV.TV.tp.Test{:}), vertcat(OV.TV.yr.Test{:}), ...
                        vertcat(TV.wX.Test{:}), vertcat(TV.wP.Test{:}), 0, 0);
                D = duration(0,0,toc(start),Format="hh:mm:ss");
                figure(fig41); sgtitle("ReconLossP, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                for i = 1:6
                    subplot(1,6,i); 
                    if      i ~=6
                            addpoints(lineReconLoss.Valid.P(i),iteration,double(reconLossValid.P(i))); drawnow 
                            addpoints(lineReconLoss.Test.P(i),iteration,double(reconLossTest.P(i))); drawnow 
                    else 
                            addpoints(lineReconLoss.Valid.P(i),iteration,mean(double(reconLossValid.P))); drawnow 
                            addpoints(lineReconLoss.Test.P(i),iteration,mean(double(reconLossTest.P))); drawnow 
                    end
                end
                figure(fig42); sgtitle("ReconLossX, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                for i = 1:6
                    subplot(1,6,i); 
                    if      i ~=6
                            addpoints(lineReconLoss.Valid.X(i),iteration,double(reconLossValid.X(i))); drawnow 
                            addpoints(lineReconLoss.Test.X(i),iteration,double(reconLossTest.X(i))); drawnow 
                    else 
                            addpoints(lineReconLoss.Valid.X(i),iteration,mean(double(reconLossValid.X))); drawnow 
                            addpoints(lineReconLoss.Test.X(i),iteration,mean(double(reconLossTest.X))); drawnow 
                    end
                end
                figure(fig43); sgtitle("KLP, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                for i = 1:6
                    subplot(1,6,i); 
                    if      i ~=6
                            addpoints(lineKL.Valid.P(i),iteration,double(KLValid.P(i))); drawnow 
                            addpoints(lineKL.Test.P(i),iteration,double(KLTest.P(i))); drawnow 
                    else 
                            addpoints(lineKL.Valid.P(i),iteration,mean(double(KLValid.P))); drawnow 
                            addpoints(lineKL.Test.P(i),iteration,mean(double(KLTest.P))); drawnow 
                    end
                end
                figure(fig44); sgtitle("KLCEL, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
                for i = 1:6
                    subplot(1,6,i); 
                    if      i ~=6
                            addpoints(lineKL.Valid.CEL(i),iteration,double(KLValid.CEL(i))); drawnow 
                            addpoints(lineKL.Test.CEL(i),iteration,double(KLTest.CEL(i))); drawnow 
                    else 
                            addpoints(lineKL.Valid.CEL(i),iteration,mean(double(KLValid.CEL))); drawnow 
                            addpoints(lineKL.Test.CEL(i),iteration,mean(double(KLTest.CEL))); drawnow 
                    end
                end
                
                [~, ~, ~, ~, postP, reconX, reconP] = ...
                dlfeval(@modelTVloss, pTV_encoder, pTV_decoder, ...
                        vertcat(OV.TV.X.Train{80}), blkdiag(OV.TV.Adj.Train{80}), ...
                        vertcat(OV.TV.p.Train{80}), vertcat(OV.TV.tp.Train{80}), vertcat(OV.TV.yr.Train{80}), ...
                        vertcat(TV.wX.Train{80}), vertcat(TV.wP.Train{80}), 0, 1);
                [figTVP, figTVPr, figTVXr] = plotTrainingVizTV(postP, reconX, reconP, ...
                                             unique(OV.TV.Index.Train{80}), iteration);
            end

            D = duration(0,0,toc(start),Format="hh:mm:ss");
            figure(fig41); sgtitle("ReconLossP, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
            for i = 1:6
                subplot(1,6,i); 
                if      i ~=6
                        addpoints(lineReconLoss.Train.P(i),iteration,double(reconLossTrain.P(i))); drawnow 
                else 
                        addpoints(lineReconLoss.Train.P(i),iteration,mean(double(reconLossTrain.P))); drawnow 
                end
            end
            figure(fig42); sgtitle("ReconLossX, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
            for i = 1:6
                subplot(1,6,i); 
                if      i ~=6
                        addpoints(lineReconLoss.Train.X(i),iteration,double(reconLossTrain.X(i))); drawnow 
                else 
                        addpoints(lineReconLoss.Train.X(i),iteration,mean(double(reconLossTrain.X))); drawnow 
                end
            end
            figure(fig43); sgtitle("KLP, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
            for i = 1:6
                subplot(1,6,i); 
                if      i ~=6
                        addpoints(lineKL.Train.P(i),iteration,double(KLTrain.P(i))); drawnow 
                else 
                        addpoints(lineKL.Train.P(i),iteration,mean(double(KLTrain.P))); drawnow 
                end
            end
            figure(fig44); sgtitle("KLCEL, Epoch: " + epoch + ", Iteration: " + iteration + ", Elapsed: " + string(D))
            for i = 1:6
                subplot(1,6,i); 
                if      i ~=6
                        addpoints(lineKL.Train.CEL(i),iteration,double(KLTrain.CEL(i))); drawnow 
                else 
                        addpoints(lineKL.Train.CEL(i),iteration,mean(double(KLTrain.CEL))); drawnow 
                end
            end
                
            % Update learnable parameters.  
            [pTV_encoder,trailingAvgE,trailingAvgSqE] = adamupdate(pTV_encoder, ...
                grad_pTV_encoder,trailingAvgE,trailingAvgSqE,iteration,learnRate);
            [pTV_decoder,trailingAvgD,trailingAvgSqD] = adamupdate(pTV_decoder, ...
                grad_pTV_decoder,trailingAvgD,trailingAvgSqD,iteration,learnRate);
            disp('---------------------------------------')

        end
    end
    %%
    save("GraphVSSM_TVparameters.mat","pTV_decoder","pTV_encoder")
else
    load("GraphVSSM_TVparameters.mat","pTV_decoder","pTV_encoder")
end