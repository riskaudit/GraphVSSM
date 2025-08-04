function [  grad_pTV_encoder, grad_pTV_decoder, ...
            reconLoss, KL, postP, reconX, reconP] = ...
            modelTVloss(pTV_encoder, pTV_decoder, ...
            OVTVX, aX, OVTVp, OVTVtp, OVTVyr, TVwX, TVwP, ...
            gradient, downstream)


    %% 1 - Evaluate
    step = 1;
    [post_theta{step}, postP{step}] = encoderTV(pTV_encoder,...
                   aX(OVTVyr<=(2021-step),OVTVyr<=(2021-step)), ... 
                   OVTVX(OVTVyr<=(2021-step),:), ... 
                   OVTVp(OVTVyr<=(2021-step),:), ... 
                   OVTVtp(OVTVyr<=(2021-step),:), ...
                   OVTVp((OVTVyr>=(2016+step))&(OVTVyr<=2021),:)>1e-10 );
    [reconP{step}, reconX{step}] = decoderTV(pTV_decoder,...
                   aX(OVTVyr<=(2021-step),OVTVyr<=(2021-step)), ... 
                   postP{step}, ...
                   OVTVp(OVTVyr<=(2021-step),:)>1e-10 );
    % Loss
    if downstream == 0 
        reconLoss.P(step) = wQReconLoss(reconP{step}, ...
                                        OVTVp(OVTVyr<=(2021-step),:), ...
                                        TVwP(OVTVyr<=(2021-step),:) );
        reconLoss.X(step) = wQReconLoss(reconX{step}, ...
                                        OVTVX(OVTVyr<=(2021-step),:), ...
                                        TVwX(OVTVyr<=(2021-step),:) );
        p                 = OVTVp((OVTVyr>=(2016+step))&(OVTVyr<=2021),:);
        [~, idx]          = max(p, [], 2);
        B                 = zeros(size(p));
        lin_idx           = sub2ind(size(p), (1:size(p,1))', idx);
        B(lin_idx)        = 1;
        tmp               = (post_theta{step}+1e-6).*log((post_theta{step}+1e-6)./(B+(1e-6)));
        tmp(isnan(tmp))   = 0;
        wP                = TVwP((OVTVyr>=(2016+step))&(OVTVyr<=2021),:);
        KL.P(step)        = mean(sum(tmp,2).*sum(B.*p.*p.*wP.*1e6,2));
        KL.CEL(step)      = mean(-sum(B.*log(post_theta{step}+1e-6), 2).* ...
                            sum(B.*p.*p.*wP.*1e6, 2));
    else
        reconLoss.P(step) = 0;
        reconLoss.X(step) = 0;
        KL.P(step) = 0;
        KL.CEL(step) = 0;
    end

    %% 2 - Evaluate
    for step = 2:5
        step;
        postP_INPUT  = postP{step-1}; 
        postTheta_INPUT = post_theta{step-1}; 
        yr_INPUT     = OVTVyr + step - 1; yr_INPUT = yr_INPUT(yr_INPUT<=2021);
        [post_theta{step}, postP{step}] = encoderTV(pTV_encoder,...
                       aX(OVTVyr<=(2021-step),OVTVyr<=(2021-step)), ... 
                       OVTVX((OVTVyr>=(2016+step-1))&(OVTVyr<=2020),:), ... 
                       postP_INPUT(yr_INPUT<=2020,:), ... 
                       postTheta_INPUT(yr_INPUT<=2020,:), ... 
                       OVTVp((OVTVyr>=(2016+step))&(OVTVyr<=2021),:)>1e-10 ); % t+1
        [reconP{step}, reconX{step}] = decoderTV(pTV_decoder,...
                       aX(OVTVyr<=(2021-step),OVTVyr<=(2021-step)), ... 
                       postP{step}, ...
                       OVTVp((OVTVyr>=(2016+step-1))&(OVTVyr<=2020),:)>1e-10 ); % t
        % Loss
        if downstream == 0 
            reconLoss.P(step) = wQReconLoss(reconP{step}, ...
                                            OVTVp((OVTVyr>=(2016+step-1))&(OVTVyr<=2020),:), ...
                                            TVwP((OVTVyr>=(2016+step-1))&(OVTVyr<=2020),:) );
            reconLoss.X(step) = wQReconLoss(reconX{step}, ...
                                            OVTVX((OVTVyr>=(2016+step-1))&(OVTVyr<=2020),:), ...
                                            TVwX((OVTVyr>=(2016+step-1))&(OVTVyr<=2020),:) );
        
            p                 = OVTVp((OVTVyr>=(2016+step))&(OVTVyr<=2021),:);
            [~, idx]          = max(p, [], 2);
            B                 = zeros(size(p));
            lin_idx           = sub2ind(size(p), (1:size(p,1))', idx);
            B(lin_idx)        = 1;
            tmp               = (post_theta{step}+1e-6).*log((post_theta{step}+1e-6)./(B+(1e-6)));
            tmp(isnan(tmp))   = 0;
            wP                = TVwP((OVTVyr>=(2016+step))&(OVTVyr<=2021),:);
            KL.P(step)        = mean(sum(tmp,2).*sum(B.*p.*p.*wP.*1e6,2));
            KL.CEL(step)      = mean(-sum(B.*log(post_theta{step}+1e-6), 2).* ...
                                sum(B.*p.*p.*wP.*1e6, 2));
        else
            reconLoss.P(step) = 0;
            reconLoss.X(step) = 0;
            KL.P(step) = 0;
            KL.CEL(step) = 0;
        end
    end

    %% Calculate loss and gradients
    if downstream == 0 
        reconLoss.P = reconLoss.P.*1e12;
        reconLoss.X = reconLoss.X.*1e10;
        KL.P = KL.P.*1e3;
        KL.CEL = KL.CEL.*1e4;
        loss = mean(reconLoss.P) + mean(reconLoss.X) + mean(KL.P) + mean(KL.CEL);
    else
        reconLoss.P = reconLoss.P.*1e12;
        reconLoss.X = reconLoss.X.*1e10;
        KL.P = KL.P.*1e3;
        KL.CEL = KL.CEL.*1e4;
        loss = 0;
    end
    if gradient == 1
        [grad_pTV_encoder, grad_pTV_decoder] = dlgradient(loss,pTV_encoder,pTV_decoder);
        disp([sum(isnan(extractdata(grad_pTV_encoder.mult3.Weights)), 'all'), ...
                  sum(isnan(extractdata(grad_pTV_decoder.mult3.Weights)), 'all')])
    else
        grad_pTV_encoder = [];
        grad_pTV_decoder = [];
    end

end

