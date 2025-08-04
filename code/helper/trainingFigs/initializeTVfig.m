function [fig41,fig42,fig43,fig44,lineReconLoss,lineKL] = initializeTVfig()

    C = colororder;

    fig41 = figure(41); clf
    for i = 1:6
        subplot(1,6,i); 
        lineReconLoss.Train.P(i) = animatedline(Color=C(2,:));
        lineReconLoss.Valid.P(i) = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="r");
        lineReconLoss.Test.P(i)  = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="b");
        ylim([0 inf]); xlabel("it"); sgtitle("ReconLossP"); yscale log; grid on
    end

    fig42 = figure(42); clf
    for i = 1:6
        subplot(1,6,i); 
        lineReconLoss.Train.X(i) = animatedline(Color=C(2,:));
        lineReconLoss.Valid.X(i) = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="r");
        lineReconLoss.Test.X(i)  = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="b");
        ylim([0 inf]); xlabel("it"); sgtitle("ReconLossX"); yscale log; grid on
    end

    fig43 = figure(43); clf
    for i = 1:6
        subplot(1,6,i); 
        lineKL.Train.P(i) = animatedline(Color=C(2,:));
        lineKL.Valid.P(i) = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="r");
        lineKL.Test.P(i)  = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="b");
        ylim([0 inf]); xlabel("it"); sgtitle("KLP"); yscale log; grid on
    end

    fig44 = figure(44); clf
    for i = 1:6
        subplot(1,6,i); 
        lineKL.Train.CEL(i) = animatedline(Color=C(2,:));
        lineKL.Valid.CEL(i) = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="r");
        lineKL.Test.CEL(i)  = animatedline(LineStyle="--", Marker="o", MarkerFaceColor="b");
        ylim([0 inf]); xlabel("it"); sgtitle("KLCEL"); yscale log; grid on
    end

    
end

