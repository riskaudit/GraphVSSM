function [fig21,fig22,fig23,fig24,lineReconLoss,lineKL] = initializeTEfig()

    C = colororder;

    fig21 = figure(21); clf
    for i = 1:6
        subplot(1,6,i); 
        lineReconLoss.Train.BP(i) = animatedline(Color=C(2,:));
        lineReconLoss.Valid.BP(i) = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="r");
        lineReconLoss.Test.BP(i)  = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="b");
        ylim([0 inf]); xlabel("it"); sgtitle("ReconLossBP"); yscale log; grid on
    end

    fig22 = figure(22); clf
    for i = 1:6
        subplot(1,6,i); 
        lineReconLoss.Train.BH(i) = animatedline(Color=C(2,:));
        lineReconLoss.Valid.BH(i) = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="r");
        lineReconLoss.Test.BH(i)  = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="b");
        ylim([0 inf]); xlabel("it"); sgtitle("ReconLossBH"); yscale log; grid on
    end

    fig23 = figure(23); clf
    for i = 1:6
        subplot(1,6,i); 
        lineKL.Train.BP(i) = animatedline(Color=C(2,:));
        lineKL.Valid.BP(i) = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="r");
        lineKL.Test.BP(i)  = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="b");
        ylim([0 inf]); xlabel("it"); sgtitle("KLBP"); yscale log; grid on
    end

    fig24 = figure(24); clf
    for i = 1:6
        subplot(1,6,i); 
        lineKL.Train.BH(i) = animatedline(Color=C(2,:));
        lineKL.Valid.BH(i) = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="r");
        lineKL.Test.BH(i)  = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="b");
        ylim([0 inf]); xlabel("it"); sgtitle("KLBH"); yscale log; grid on
    end
    
end

