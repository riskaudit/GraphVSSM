function [pTE_encoder,pTE_decoder] = initializePTE()

    nH = 24;
    pTE_encoder = struct;
    % 14 is is "q_binomial, sampled_height" and xOETE
    pTE_encoder.mult1.Weights = initializeGlorot([14 nH],nH,14,"double");
    pTE_encoder.mult2.Weights = initializeGlorot([nH nH],nH,nH,"double");
    % the first two are for bernoulli, the second two are for lognormal gaussian
    pTE_encoder.mult3.Weights = initializeGlorot([nH 4],4,nH,"double"); 

    pTE_decoder = struct;
    pTE_decoder.mult1.Weights = initializeGlorot([3 nH],nH,3,"double");
    pTE_decoder.mult2.Weights = initializeGlorot([nH nH],nH,nH,"double");
    pTE_decoder.mult3.Weights = initializeGlorot([nH 14],14,nH,"double");
    
end

