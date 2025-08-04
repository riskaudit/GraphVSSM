function [  grad_pOV_encoder, grad_pOV_decoder, ...
            reconLoss, KL, sampled_theta, X_prime] = modelOVlossOSB(...
            pOV_encoder, pOV_decoder, X_TMM, A, p)

    sampled_theta = encoderOV(pOV_encoder,X_TMM,A,p);
    X_prime = decoderOV(pOV_decoder,A,sampled_theta);
    reconLoss = mse(X_TMM, X_prime, 'DataFormat','BC');

    idx = sum(p,2)==1;
    KL1 = (sampled_theta(idx,:).*log(sampled_theta(idx,:)./(p(idx,:)+(1e-6)))); 
    KL1(isnan(KL1)) = 0;
    KL1 = mean(sum(KL1,2));
    KL2 = mean(-sum(p(idx,:).*log(sampled_theta(idx,:)), 2));
    disp([KL1, KL2]) 


    reconLoss = reconLoss.*1e2;
    KL = (KL1+KL2).*1e3;
    loss = reconLoss + KL;
    [grad_pOV_encoder,grad_pOV_decoder] = dlgradient(loss,pOV_encoder,pOV_decoder);
    disp([sum(isnan(extractdata(grad_pOV_encoder.mult3.Weights)), 'all'), ...
                  sum(isnan(extractdata(grad_pOV_decoder.mult3.Weights)), 'all')])


end