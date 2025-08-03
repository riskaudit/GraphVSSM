function [pOE_encoder,pOE_decoder] = initializePOE()

    nH = 24;
    pOE_encoder = struct;
    pOE_encoder.mult1.Weights = initializeGlorot([12 nH],nH,12,"double");
    pOE_encoder.mult2.Weights = initializeGlorot([nH nH],nH,nH,"double");
    % the first two are for bernoulli, the second two are for lognormal gaussian
    pOE_encoder.mult3.Weights = initializeGlorot([nH 4],4,nH,"double"); 

    pOE_decoder = struct;
    pOE_decoder.mult1.Weights = initializeGlorot([3 nH],nH,3,"double");
    pOE_decoder.mult2.Weights = initializeGlorot([nH nH],nH,nH,"double");
    pOE_decoder.mult3.Weights = initializeGlorot([nH 12],12,nH,"double");
    
end

