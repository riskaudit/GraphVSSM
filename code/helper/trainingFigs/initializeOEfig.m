function [fig11,fig12,fig13,lineReconLoss,lineKL] = initializeOEfig()

    C = colororder;
    
    fig11 = figure(11); clf
    lineReconLoss.Train = animatedline(Color=C(2,:));
    lineReconLoss.Valid = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="r");
    lineReconLoss.Test = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="b");
    ylim([0 inf]); xlabel("Iteration"); ylabel("ReconLoss"); yscale log; grid on
    
    fig12 = figure(12); clf
    lineKL.BTrain = animatedline(Color=C(2,:));
    lineKL.BValid = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="r");
    lineKL.BTest = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="b");
    ylim([0 inf]); xlabel("Iteration"); ylabel("KLB"); yscale log; grid on
    
    fig13 = figure(13); clf
    lineKL.LTrain = animatedline(Color=C(2,:));
    lineKL.LValid = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="r");
    lineKL.LTest = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="b");
    ylim([0 inf]); xlabel("Iteration"); ylabel("KLL"); yscale log; grid on
    
end

