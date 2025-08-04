function TE = getTEInputWeights(OE, tsz, fnTrain, fnValid, fnTest)

    %% Initialize
    % Train
    TE.wBP.Train = zeros([tsz, tsz, length(fnTrain), 6]);
    TE.wBHTMM.Train = zeros([tsz, tsz, length(fnTrain), 6]);
    TE.wsBHTMM.Train = zeros([tsz, tsz, length(fnTrain), 6]);
    TE.wmBHTMM.Train = zeros([tsz, tsz, length(fnTrain), 6]);
    TE.wXprimeTMM.Train = zeros([tsz, tsz, length(fnTrain), 6, 12]);
    % Valid
    TE.wBP.Valid = zeros([tsz, tsz, length(fnValid), 6]);
    TE.wBHTMM.Valid = zeros([tsz, tsz, length(fnValid), 6]);
    TE.wsBHTMM.Valid = zeros([tsz, tsz, length(fnValid), 6]);
    TE.wmBHTMM.Valid = zeros([tsz, tsz, length(fnValid), 6]);
    TE.wXprimeTMM.Valid = zeros([tsz, tsz, length(fnValid), 6, 12]);
    % Test
    TE.wBP.Test = zeros([tsz, tsz, length(fnTest), 6]);
    TE.wBHTMM.Test = zeros([tsz, tsz, length(fnTest), 6]);
    TE.wsBHTMM.Test = zeros([tsz, tsz, length(fnTest), 6]);
    TE.wmBHTMM.Test = zeros([tsz, tsz, length(fnTest), 6]);
    TE.wXprimeTMM.Test = zeros([tsz, tsz, length(fnTest), 6, 12]);

    %% mBHTMM
    % Train 
    tmp01 = OE.BHTMM.Train; 
    idx = find(tmp01>0);
    tmp0 = OE.mBHTMM.Train(idx);
    [counts, edges] = histcounts(tmp0, 50);
    binCenters = edges(1:end-1) + diff(edges)/2;
    [vals,locs] = findpeaks(counts,binCenters);
    Q1 = zeros(5,1); Q1(1) = binCenters(1); Q1(5) = binCenters(end);
    tmp = locs(vals==max(vals)); Q1(3) = tmp(1);
    Q1(2) = Q1(3) - 0.1.*(Q1(3)-Q1(1)); Q1(4) = Q1(3) + 0.1.*(Q1(5)-Q1(3));
    tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
    mintmp = min(tmp2(tmp2~=0)); tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp; sumtmp3 = sum(tmp3, 'all');
    TE.wmBHTMM.Train(idx) = tmp3./sumtmp3;
    % Valid
    tmp01 = OE.BHTMM.Valid; 
    idx = find(tmp01>0);
    tmp0 = OE.mBHTMM.Valid(idx);
    tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
    tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
    TE.wmBHTMM.Valid(idx) = tmp3./sumtmp3;
    % Test
    tmp01 = OE.BHTMM.Test; 
    idx = find(tmp01>0);
    tmp0 = OE.mBHTMM.Test(idx);
    tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
    tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
    TE.wmBHTMM.Test(idx) = tmp3./sumtmp3;
    
    %% sBHTMM
    % Train
    tmp01 = OE.BHTMM.Train; 
    idx = find(tmp01>0);
    tmp0 = OE.sBHTMM.Train(idx);
    [counts, edges] = histcounts(tmp0, 50);
    binCenters = edges(1:end-1) + diff(edges)/2;
    [vals,locs] = findpeaks(counts,binCenters);
    Q1 = zeros(5,1); Q1(1) = binCenters(1); Q1(5) = binCenters(end);
    tmp = locs(vals==max(vals)); Q1(3) = tmp(1);
    Q1(2) = Q1(3) - 0.1.*(Q1(3)-Q1(1)); Q1(4) = Q1(3) + 0.1.*(Q1(5)-Q1(3));
    tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
    mintmp = min(tmp2(tmp2~=0)); tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp; sumtmp3 = sum(tmp3, 'all');
    TE.wsBHTMM.Train(idx) = tmp3./sumtmp3;
    % Valid
    tmp01 = OE.BHTMM.Valid; 
    idx = find(tmp01>0);
    tmp0 = OE.sBHTMM.Valid(idx);
    tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
    tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
    TE.wsBHTMM.Valid(idx) = tmp3./sumtmp3;
    % Test
    tmp01 = OE.BHTMM.Test; 
    idx = find(tmp01>0);
    tmp0 = OE.sBHTMM.Test(idx);
    tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
    tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
    TE.wsBHTMM.Test(idx) = tmp3./sumtmp3;

    %% BP
    % Train
    tmp01 = OE.BHTMM.Train; 
    idx = find(tmp01>0);
    tmp0 = OE.BP.Train(idx);
    [counts, edges] = histcounts(tmp0, 50);
    binCenters = edges(1:end-1) + diff(edges)/2;
    [vals,locs] = findpeaks(counts,binCenters);
    Q1 = zeros(5,1); Q1(1) = binCenters(1); Q1(5) = binCenters(end);
    tmp = locs(vals==max(vals)); Q1(3) = tmp(1);
    Q1(2) = Q1(3) - 0.1.*(Q1(3)-Q1(1)); Q1(4) = Q1(3) + 0.1.*(Q1(5)-Q1(3));
    tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
    mintmp = min(tmp2(tmp2~=0)); tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp; sumtmp3 = sum(tmp3, 'all');
    TE.wBP.Train(idx) = tmp3./sumtmp3;
    % Valid
    tmp01 = OE.BHTMM.Valid; 
    idx = find(tmp01>0);
    tmp0 = OE.BP.Valid(idx);
    tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
    tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
    TE.wBP.Valid(idx) = tmp3./sumtmp3;
    % Test
    tmp01 = OE.BHTMM.Test; 
    idx = find(tmp01>0);
    tmp0 = OE.BP.Test(idx);
    tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
    tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
    TE.wBP.Test(idx) = tmp3./sumtmp3;

    %% BHTMM
    % Train
    tmp01 = OE.BHTMM.Train; 
    idx = find(tmp01>0);
    tmp0 = OE.BHTMM.Train(idx);
    [counts, edges] = histcounts(tmp0, 50);
    binCenters = edges(1:end-1) + diff(edges)/2;
    [vals,locs] = findpeaks(counts,binCenters);
    Q1 = zeros(5,1); Q1(1) = binCenters(1); Q1(5) = binCenters(end);
    tmp = locs(vals==max(vals)); Q1(3) = tmp(1);
    Q1(2) = Q1(3) - 0.1.*(Q1(3)-Q1(1)); Q1(4) = Q1(3) + 0.1.*(Q1(5)-Q1(3));
    tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
    mintmp = min(tmp2(tmp2~=0)); tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp; sumtmp3 = sum(tmp3, 'all');
    TE.wBHTMM.Train(idx) = tmp3./sumtmp3;
    % Valid
    tmp01 = OE.BHTMM.Valid; 
    idx = find(tmp01>0);
    tmp0 = OE.BHTMM.Valid(idx);
    tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
    tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
    TE.wBHTMM.Valid(idx) = tmp3./sumtmp3;
    % Test
    tmp01 = OE.BHTMM.Test; 
    idx = find(tmp01>0);
    tmp0 = OE.BHTMM.Test(idx);
    tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
    tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
    TE.wBHTMM.Test(idx) = tmp3./sumtmp3;

    %% XprimeTMM
    for i = 1:12
        
        % Train
        tmp00 = zeros(size(OE.XprimeTMM.Train)); tmp00(:,:,:,:,i) = 1; 
        tmp01 = OE.XprimeTMM.Train; 
        idx = find((tmp01>0) & (tmp00==1));
        tmp0 = OE.XprimeTMM.Train(idx);
        [counts, edges] = histcounts(tmp0, 50);
        binCenters = edges(1:end-1) + diff(edges)/2;
        [vals,locs] = findpeaks(counts,binCenters);
        Q1 = zeros(5,1); Q1(1) = binCenters(1); Q1(5) = binCenters(end);
        tmp = locs(vals==max(vals)); Q1(3) = tmp(1);
        Q1(2) = Q1(3) - 0.1.*(Q1(3)-Q1(1)); Q1(4) = Q1(3) + 0.1.*(Q1(5)-Q1(3));
        tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
        mintmp = min(tmp2(tmp2~=0)); tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp; sumtmp3 = sum(tmp3, 'all');
        TE.wXprimeTMM.Train(idx) = tmp3./sumtmp3;
        % Valid
        tmp00 = zeros(size(OE.XprimeTMM.Valid)); tmp00(:,:,:,:,i) = 1; 
        tmp01 = OE.XprimeTMM.Valid; 
        idx = find((tmp01>0) & (tmp00==1));
        tmp0 = OE.XprimeTMM.Valid(idx);
        tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
        tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
        TE.wXprimeTMM.Valid(idx) = tmp3./sumtmp3;
        % Test
        tmp00 = zeros(size(OE.XprimeTMM.Test)); tmp00(:,:,:,:,i) = 1; 
        tmp01 = OE.XprimeTMM.Test; 
        idx = find((tmp01>0) & (tmp00==1));
        tmp0 = OE.XprimeTMM.Test(idx);
        tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
        tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
        TE.wXprimeTMM.Test(idx) = tmp3./sumtmp3;
        
    end


end

