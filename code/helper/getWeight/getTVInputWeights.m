function TV = getTVInputWeights(OV)
    %% Initialize
    TV.wP.Train = cell(size(OV.TV.p.Train));
    TV.wP.Valid = cell(size(OV.TV.p.Valid));
    TV.wP.Test  = cell(size(OV.TV.p.Test));
    TV.wX.Train = cell(size(OV.TV.X.Train));
    TV.wX.Valid = cell(size(OV.TV.X.Valid));
    TV.wX.Test  = cell(size(OV.TV.X.Test ));

    %% X
    for i = 1:13
        % Train - All
        tmpX = vertcat(OV.TV.X.Train{:});
        tmp0 = tmpX(:,i);
        [counts, edges] = histcounts(tmp0, 50);
        binCenters = edges(1:end-1) + diff(edges)/2;
        [vals,locs] = findpeaks(counts,binCenters);
        Q1 = zeros(5,1); Q1(1) = binCenters(1); Q1(5) = binCenters(end);
        tmp = locs(vals==max(vals)); Q1(3) = tmp(1);
        Q1(2) = Q1(3) - 0.1.*(Q1(3)-Q1(1)); Q1(4) = Q1(3) + 0.1.*(Q1(5)-Q1(3));
        tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
        mintmp = min(tmp2(tmp2~=0)); tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp; sumtmp3 = sum(tmp3, 'all');
        % Train - Per Cell
        for j = 1:size(OV.TV.X.Train,1)
            tmp0 = OV.TV.X.Train{j,1}(:,i); 
            tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
            tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
            TV.wX.Train{j,1}(:,i) = tmp3./sumtmp3;
        end
        % Valid - Per Cell
        for j = 1:size(OV.TV.X.Valid,1)
            tmp0 = OV.TV.X.Valid{j,1}(:,i); 
            tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
            tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
            TV.wX.Valid{j,1}(:,i) = tmp3./sumtmp3;
        end
        % Test - Per Cell
        for j = 1:size(OV.TV.X.Test,1)
            tmp0 = OV.TV.X.Test{j,1}(:,i); 
            tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
            tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
            TV.wX.Test{j,1}(:,i) = tmp3./sumtmp3;
        end
    end

    %% p
    for i = 1:19
        tmpX = vertcat(OV.TV.p.Train{:});
        tmp0 = tmpX(:,i);
        [counts, edges] = histcounts(tmp0((tmp0>1e-10)&(tmp0<1)), 50);
        binCenters = edges(1:end-1) + diff(edges)/2;
        [vals,locs] = findpeaks(counts,binCenters);
        Q1 = zeros(5,1); Q1(1) = binCenters(1); Q1(5) = binCenters(end);
        tmp = locs(vals==max(vals)); 
        if isempty(tmp)
            Q1(3) = 0.5.*(Q1(1)+Q1(5));
        else
            Q1(3) = tmp(1);
        end
        Q1(2) = Q1(3) - 0.1.*(Q1(3)-Q1(1)); Q1(4) = Q1(3) + 0.1.*(Q1(5)-Q1(3)); maxtmp0 = max(tmp0);
        if maxtmp0 ~= 0
            tmp2 =  (dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3)))./maxtmp0;
            mintmp = min(tmp2(tmp2~=0)); tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp; 
            sumtmp3 = sum(tmp3, 'all');
        else
            sumtmp3 = 1;
        end

        % Train - Per Cell
        for j = 1:size(OV.TV.p.Train,1)
            tmp0 = OV.TV.p.Train{j,1}(:,i); 
            tmp2 = (dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3)))./maxtmp0;
            tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
            tmp3(tmp0==0) = 0;
            if maxtmp0 ~= 0 
                TV.wP.Train{j,1}(:,i) = tmp3./(sumtmp3);
            else
                TV.wP.Train{j,1}(:,i) = ones(size(tmp3));
            end
        end
        % Valid - Per Cell
        for j = 1:size(OV.TV.p.Valid,1)
            tmp0 = OV.TV.p.Valid{j,1}(:,i); 
            tmp2 = (dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3)))./maxtmp0;
            tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
            tmp3(tmp0==0) = 0;
            if maxtmp0 ~= 0 
                TV.wP.Valid{j,1}(:,i) = tmp3./(sumtmp3);
            else
                TV.wP.Valid{j,1}(:,i) = ones(size(tmp3));
            end
        end
        % Test - Per Cell
        for j = 1:size(OV.TV.p.Test,1)
            tmp0 = OV.TV.p.Test{j,1}(:,i); 
            tmp2 = (dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3)))./maxtmp0;
            tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
            tmp3(tmp0==0) = 0;
            if maxtmp0 ~= 0 
                TV.wP.Test{j,1}(:,i) = tmp3./(sumtmp3);
            else
                TV.wP.Test{j,1}(:,i) = ones(size(tmp3));
            end
        
        end
    end

end

