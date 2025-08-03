function     [  post_samp_BP1, post_theta, ...
                post_mu_BH1_TMM, ...      % (0, 1)
                post_sigma_BH1_TMM, ...   % (0, 1)
                post_samp_BH1] = ... 
                    encoderTE(...
                        p, ...
                        q_binomial, ...
                        theta, ...
                        sampled_heightTMinMax, ...
                        mean_heightTMinMax, ...
                        sigma_heightTMinMax, ...
                        sampled_X_primeTMinMax, ...
                        A, ...
                        temp, ...
                        minMu_pTrain, maxMu_pTrain, minSigma_pTrain, maxSigma_pTrain)

    ANorm = normalizeAdjacency(A);

    Z1 = [q_binomial sampled_heightTMinMax sampled_X_primeTMinMax];
    Z2 = ANorm * Z1 * p.mult1.Weights;
    Z2 = tanh(Z2);
    Z3 = ANorm * Z2 * p.mult2.Weights; 
    Z3 = tanh(Z3) + Z2; 
    Z4 = ANorm * Z3 * p.mult3.Weights; 

    %% Hybrid Latent Space
    
    % Persistence factor to reflect the slow dynamics of urban changes
    alpha = 0.02;

    % Bernoulli for Building Presence
    logit = Z4(:,1:2); 
    post_theta =  (1-alpha).*theta + alpha.*exp(logit(:,2))./sum(exp(logit),2);
    gk = -log(-log(rand(size(Z4(:,1:2)))));
    post_samp_BP1 = exp((post_theta+gk(:,2))./temp)./sum(exp(([1-post_theta post_theta]+gk)./temp),2);
    post_samp_BP1 = (1-alpha).*q_binomial + alpha.*post_samp_BP1;
    
    % Lognormal Gaussian for Building Height

    post_mu_BH1_TMM = 1./(1+exp(-Z4(:,3)));% (0, 1)
    post_sigma_BH1_TMM = 1./(1+exp(-Z4(:,4)));% (0, 1)

    post_mu_BH1_TMM = (1-alpha).*mean_heightTMinMax+alpha.*post_mu_BH1_TMM;
    post_sigma_BH1_TMM= (1-alpha).*sigma_heightTMinMax+alpha.*post_sigma_BH1_TMM;
    
    mu = post_mu_BH1_TMM.*(maxMu_pTrain-minMu_pTrain)+minMu_pTrain;
    sigma = post_sigma_BH1_TMM.*(maxSigma_pTrain-minSigma_pTrain)+minSigma_pTrain;
    post_samp_BH1_temp = exp(mu+sigma.*(randn(size(Z4,1),1)));
    post_samp_BH1_temp2 = (1-alpha).*sampled_heightTMinMax+alpha.*((log(post_samp_BH1_temp)-minMu_pTrain)./(maxMu_pTrain-minMu_pTrain));
    post_samp_BH1 = exp(post_samp_BH1_temp2.*(maxMu_pTrain-minMu_pTrain)+minMu_pTrain);

end

