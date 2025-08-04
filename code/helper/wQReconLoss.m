function reconstructionLoss = wQReconLoss(XTrainNormMinMax, sampled_X_prime, w)

    reconstructionLoss = ((XTrainNormMinMax - sampled_X_prime).^2) .* w;
    reconstructionLoss = (1./(2.*(length(XTrainNormMinMax(:,1))))).*sum(reconstructionLoss);
    reconstructionLoss = sum(reconstructionLoss)./size(XTrainNormMinMax,2);

end