function [recon_theta, recon_xtmm] = decoderTV(p,A,sampled_theta_t_plus_one,mask)

    ANorm = normalizeAdjacency(A);
    
    Z1 = sampled_theta_t_plus_one;
    Z2 = ANorm * Z1 * p.mult1.Weights;
    Z2 = leakyrelu(Z2);
    Z3 = ANorm * Z2 * p.mult2.Weights;
    Z3 = leakyrelu(Z3) + Z2;  
    Z4 = ANorm * Z3 * p.mult3.Weights;
    
    logit = Z4(:,1:19) .* (mask>0) + (-1e3) .* (mask==0);
    recon_theta = exp(logit)./(sum(exp(logit),2)+1e-6);

    row_sums = sum(recon_theta, 2); 
    row_sums(row_sums == 0) = 1;
    recon_theta = (recon_theta ./ row_sums) .* (mask>0);
    recon_xtmm = 1./(1+exp(-10.*Z4(:,20:end)));

end

