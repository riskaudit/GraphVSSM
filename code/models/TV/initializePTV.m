function [pTV_encoder,pTV_decoder] = initializePTV()

    nH = 48;
    pTV_encoder = struct;
    pTV_encoder.mult1.Weights = initializeGlorot([(19+1) nH],nH,(19+1),"double");
    pTV_encoder.mult2.Weights = initializeGlorot([nH nH],nH,nH,"double");
    pTV_encoder.mult3.Weights = initializeGlorot([nH 19],19,nH,"double");
    
    pTV_decoder = struct;
    pTV_decoder.mult1.Weights = initializeGlorot([19 nH],nH,19,"double");
    pTV_decoder.mult2.Weights = initializeGlorot([nH nH],nH,nH,"double");
    pTV_decoder.mult3.Weights = initializeGlorot([nH (19+1)],(19+1),nH,"double");

end

