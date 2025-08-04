function A = masked_grid_adjacency(mask)
    [rows, cols] = size(mask);
    n = rows * cols;
    A = sparse(n, n);  % Use sparse for efficiency with large graphs

    % Define 8-connected neighbor offsets
    neighbor_offsets = [-1, 0; 1, 0; 0, -1; 0, 1; -1, -1; -1, 1; 1, -1; 1, 1];

    for r = 1:rows
        for c = 1:cols
            if mask(r, c) == 0
                continue;  % Skip masked-out nodes
            end
            node = sub2ind([rows, cols], r, c);
            for k = 1:size(neighbor_offsets, 1)
                nr = r + neighbor_offsets(k, 1);
                nc = c + neighbor_offsets(k, 2);
                if nr >= 1 && nr <= rows && nc >= 1 && nc <= cols
                    if mask(nr, nc) == 1
                        neighbor_node = sub2ind([rows, cols], nr, nc);
                        A(node, neighbor_node) = 1;
                    end
                end
            end
        end
    end

end