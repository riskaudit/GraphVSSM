function [OV] = getOVInputWeights(TE)

    OV.wP.Train = cell(size(TE.OV.prior.Train));
    OV.wP.Valid = cell(size(TE.OV.prior.Valid));
    OV.wP.Test = cell(size(TE.OV.prior.Test));
    OV.wX.Train = cell(size(TE.OV.X.Train));
    OV.wX.Valid = cell(size(TE.OV.X.Valid));
    OV.wX.Test  = cell(size(TE.OV.X.Test ));

    % wX
    for i = 1:13
        
        % Train - All
        tmpX = vertcat(TE.OV.X.Train{:});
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
        for j = 1:size(TE.OV.X.Train,1)
            tmp0 = TE.OV.X.Train{j,1}(:,i); 
            tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
            tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
            OV.wX.Train{j,1}(:,i) = tmp3./sumtmp3;
        end
        % Valid - Per Cell
        for j = 1:size(TE.OV.X.Valid,1)
            tmp0 = TE.OV.X.Valid{j,1}(:,i); 
            tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
            tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
            OV.wX.Valid{j,1}(:,i) = tmp3./sumtmp3;
        end
        % Test - Per Cell
        for j = 1:size(TE.OV.X.Test,1)
            tmp0 = TE.OV.X.Test{j,1}(:,i); 
            tmp2 =  dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3));
            tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
            OV.wX.Test{j,1}(:,i) = tmp3./sumtmp3;
        end
        
    end
    
    %% wP
    for i = 1:19
        % Train - All
        if (i ~= 9) && (i ~= 10) && (i ~= 14) && (i ~= 19)
            tmpX = vertcat(TE.OV.prior.Train{:});
            tmp0 = tmpX(:,i); histogram(tmp0)
            [counts, edges] = histcounts(tmp0, 50);
            binCenters = edges(1:end-1) + diff(edges)/2;
            [vals,locs] = findpeaks(counts,binCenters);
            Q1 = zeros(5,1); Q1(1) = binCenters(1); Q1(5) = binCenters(end);
            tmp = locs(vals==max(vals)); Q1(3) = tmp(1);
            Q1(2) = Q1(3) - 0.1.*(Q1(3)-Q1(1)); Q1(4) = Q1(3) + 0.1.*(Q1(5)-Q1(3)); maxtmp0 = max(tmp0);
            tmp2 =  (dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3)))./maxtmp0;
            mintmp = min(tmp2(tmp2~=0)); tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp; 
            sumtmp3 = sum(tmp3, 'all');
            % Train - Per Cell
            for j = 1:size(TE.OV.prior.Train,1)
                tmp0 = TE.OV.prior.Train{j,1}(:,i); 
                tmp2 = (dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3)))./maxtmp0;
                tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
                tmp3(tmp0==0) = 0;
                OV.wP.Train{j,1}(:,i) = tmp3./sumtmp3;
            end
            % Valid - Per Cell
            for j = 1:size(TE.OV.prior.Valid,1)
                tmp0 = TE.OV.prior.Valid{j,1}(:,i); 
                tmp2 = (dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3)))./maxtmp0;
                tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
                tmp3(tmp0==0) = 0;
                OV.wP.Valid{j,1}(:,i) = tmp3./sumtmp3;
            end
            % Test - Per Cell
            for j = 1:size(TE.OV.prior.Test,1)
                tmp0 = TE.OV.prior.Test{j,1}(:,i); 
                tmp2 = (dist(tmp0,Q1(2)) .* double(tmp0<Q1(3)) + dist(tmp0,Q1(4)) .* double(tmp0>=Q1(3)))./maxtmp0;
                tmp3 = (tmp2+(double(tmp2==0).*mintmp))./mintmp;
                tmp3(tmp0==0) = 0;
                OV.wP.Test{j,1}(:,i) = tmp3./sumtmp3;
            end
        else
            % Train - Per Cell
            for j = 1:size(TE.OV.prior.Train,1)
                OV.wP.Train{j,1}(:,i) = 0;
            end
            % Valid - Per Cell
            for j = 1:size(TE.OV.prior.Valid,1)
                OV.wP.Valid{j,1}(:,i) = 0;
            end
            % Test - Per Cell
            for j = 1:size(TE.OV.prior.Test,1)
                OV.wP.Test{j,1}(:,i) = 0;
            end
        end
    end
end

