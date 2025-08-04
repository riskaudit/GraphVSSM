%% Initialize
clear all
close all
clc

%% Path
fp_tile         = "data/TILES/";
fp_brgyID       = fp_tile + "brgyBoundary_10m/";
listing         = struct2table(dir(fp_brgyID));
fn              = string(listing.name(listing.isdir==0));
fn              = fn(endsWith(fn, 'tif'));

%% Within-City Filter
completeness = zeros(length(fn),1);
for ifn = 1:length(fn)
    [tmp, ~] = readgeoraster(fp_brgyID+fn(ifn));
    completeness(ifn,1) = 1 - sum((tmp == 0) | (tmp == 144), 'all')./2304; % 1 if okay, 0 if not okay (partially covered)
end

%%
fp_prior        = fp_tile + "prior_" + ...
                  [ "C1"    ; ...
                    "C2"    ; ...
                    "C4"    ; ...
                    "CHB"   ; ...
                    "CWS"   ; ...
                    "MWS"   ; ...
                    "N"     ; ...
                    "PC2"   ; ...
                    "RM1"   ; ...
                    "RM2"   ; ...
                    "S1"    ; ...
                    "S2"    ; ...
                    "S3"    ; ...
                    "S4"    ; ...
                    "URA"   ; ...
                    "URM"   ; ...
                    "W1"    ; ...
                    "W2"    ; ...
                    "W3"]     ...
                    + "_10m/";

diversity = zeros(length(fn),length(fp_prior));
for ifn = 1:length(fn)
    disp(ifn*100/length(fn))
    for ifp_prior = 1:length(fp_prior)
        [tmp, ~] = readgeoraster(fp_prior(ifp_prior)+fn(ifn));
        diversity(ifn, ifp_prior) = sum(tmp > 0, 'all')./2304;
    end
end

%% Hierarchical Assignment
TVT = zeros(length(fn),3);

%% Case 1. Completeness == 1

[~,p] = sort(sum(diversity>0 & completeness==1),'ascend');
r = 1:length(sum(diversity>0 & completeness==1));
r(p) = r;

for iR = 1:length(r)
    if iR == 1
        tmp = diversity(:,(r==iR));
        iGreaterThanZeroT = find(tmp>0 & completeness==1);
        [trainInd,valInd,testInd] = dividerand(length(iGreaterThanZeroT),0.7,0.15,0.15);
        TVT(iGreaterThanZeroT(trainInd),:) = repmat([1 0 0],length(trainInd),1);
        TVT(iGreaterThanZeroT(valInd),:)   = repmat([0 1 0],length(valInd),1);
        TVT(iGreaterThanZeroT(testInd),:)  = repmat([0 0 1],length(testInd),1);
    else % now considers running placement of 1s
        tmp = diversity(:,(r==iR));
        iGreaterThanZeroT = find(tmp>0 & completeness==1 & sum(TVT,2)~=1);
        if ~isempty(iGreaterThanZeroT)
            [trainInd,valInd,testInd] = dividerand(length(iGreaterThanZeroT),0.7,0.15,0.15);
            TVT(iGreaterThanZeroT(trainInd),:) = repmat([1 0 0],length(trainInd),1);
            TVT(iGreaterThanZeroT(valInd),:)   = repmat([0 1 0],length(valInd),1);
            TVT(iGreaterThanZeroT(testInd),:)  = repmat([0 0 1],length(testInd),1);
        end
    end
end

%% Case 2. Completeness < 1

[~,p] = sort(sum(diversity>0 & completeness<1),'ascend');
r = 1:length(sum(diversity>0 & completeness<1));
r(p) = r;

for iR = 1:(length(r)-1)
    if iR == 1
        tmp = diversity(:,(r==iR));
        iGreaterThanZeroT = find(tmp>0 & completeness<1 & sum(TVT,2)~=1);
        if ~isempty(iGreaterThanZeroT)
            [trainInd,valInd,testInd] = dividerand(length(iGreaterThanZeroT),0.7,0.15,0.15);
            TVT(iGreaterThanZeroT(trainInd),:) = repmat([1 0 0],length(trainInd),1);
            TVT(iGreaterThanZeroT(valInd),:)   = repmat([0 1 0],length(valInd),1);
            TVT(iGreaterThanZeroT(testInd),:)  = repmat([0 0 1],length(testInd),1);
        end
    else % now considers running placement of 1s
        tmp = diversity(:,(r==iR));
        iGreaterThanZeroT = find(tmp>0 & completeness<1 & sum(TVT,2)~=1);
        if ~isempty(iGreaterThanZeroT)
            [trainInd,valInd,testInd] = dividerand(length(iGreaterThanZeroT),0.7,0.15,0.15);
            TVT(iGreaterThanZeroT(trainInd),:) = repmat([1 0 0],length(trainInd),1);
            TVT(iGreaterThanZeroT(valInd),:)   = repmat([0 1 0],length(valInd),1);
            TVT(iGreaterThanZeroT(testInd),:)  = repmat([0 0 1],length(testInd),1);
        end
    end
end


%% Export
T = table(fn, completeness, TVT(:,1), TVT(:,2), TVT(:,3));
T.Properties.VariableNames = {'fn', 'completeness', 'train', 'valid', 'test'};
timestamp = datestr(now, 'yyyy-mm-dd_HH-MM-SS');
filename = [fp_tile + timestamp + '_datasplit.csv'];
writetable(T, filename);

for ifn = 1:length(fn)
    [tmp, R] = readgeoraster(fp_brgyID+fn(ifn));
    tmp = ((T(ifn,:).train==1).*1+(T(ifn,:).valid==1).*2+(T(ifn,:).test==1).*3).*ones(size(tmp));
    geotiffwrite(fp_tile+"split/"+fn(ifn),tmp,R);
end