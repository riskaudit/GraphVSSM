function [sampled_p, sampled_one_minus_p, theta, muT, sigmaT, sampled_height] = ...
    encoderOE(sampled_p,X,A,temp,minMu_p, maxMu_p, minSigma_p, maxSigma_p)
    
    ANorm = normalizeAdjacency(A);
    
    Z1 = X;
    Z2 = ANorm * Z1 * sampled_p.mult1.Weights;
    Z2 = tanh(Z2);
    Z3 = ANorm * Z2 * sampled_p.mult2.Weights; 
    Z3 = tanh(Z3) + Z2; 
    Z4 = ANorm * Z3 * sampled_p.mult3.Weights; 

    %% Hybrid Latent Space

    % Bernoulli for Building Presence
    logit = Z4(:,1:2);
    gk = -log(-log(rand(size(Z4(:,1:2)))));
    theta = exp(logit(:,2))./sum(exp(logit),2);
    sampled_one_minus_p = exp((logit(:,1)+gk(:,1))./temp)./sum(exp((logit+gk)./temp),2);
    sampled_p = exp((logit(:,2)+gk(:,2))./temp)./sum(exp((logit+gk)./temp),2);
    
    % Lognormal Gaussian for Building Height
    muT = 1./(1+exp(-Z4(:,3)));% (0, 1)
    sigmaT = 1./(1+exp(-Z4(:,4)));% (0, 1)
    mu = muT.*(maxMu_p-minMu_p)+minMu_p;
    sigma = sigmaT.*(maxSigma_p-minSigma_p)+minSigma_p;
    sampled_height = exp(mu+sigma.*(randn(size(Z4,1),1)));
    
end

