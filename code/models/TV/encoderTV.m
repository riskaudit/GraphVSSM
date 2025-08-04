function [theta_t_plus_one_final, sampled_theta_t_plus_one_final] = encoderTV(p,A,X,samtheta,prev_theta,mask)

    ANorm = normalizeAdjacency(A);
    temp = 10;
    
    Z1 = [samtheta X(:,1)];
    Z2 = ANorm * Z1 * p.mult1.Weights;
    Z2 = leakyrelu(Z2);
    Z3 = ANorm * Z2 * p.mult2.Weights; 
    Z3 = leakyrelu(Z3) + Z2;
    Z4 = ANorm * Z3 * p.mult3.Weights; 

    % Persistence factor to reflect the slow dynamics of urban changes
    alpha = 0.02;
    logit = Z4 .* (mask>0) + (-1e3) .* (mask==0);

    theta_t_plus_one = exp(logit)./(sum(exp(logit),2)+1e-6);
    theta_t_plus_one_tilde = (1-alpha).*prev_theta + alpha.*theta_t_plus_one;
    theta_t_plus_one_tilde_masked = theta_t_plus_one_tilde.*(mask>0.01);
    row_sums = sum(theta_t_plus_one_tilde_masked, 2); 
    row_sums(row_sums == 0) = 1;
    theta_t_plus_one_final = (theta_t_plus_one_tilde_masked ./ row_sums) .* (mask>0.01);

    gk = -log(-log(rand(size(mask))));
    sampled_theta_t_plus_one = exp((logit+gk)./temp)./sum(exp((logit+gk)./temp),2);
    sampled_theta_t_plus_one_tilde = (1-alpha).*samtheta + alpha.*sampled_theta_t_plus_one;
    sampled_theta_t_plus_one_tilde_masked = sampled_theta_t_plus_one_tilde.*(mask>0.01);
    row_sums = sum(sampled_theta_t_plus_one_tilde_masked, 2); 
    row_sums(row_sums == 0) = 1;
    sampled_theta_t_plus_one_final = (sampled_theta_t_plus_one_tilde_masked ./ row_sums) .* (mask>0.01);
    
end

