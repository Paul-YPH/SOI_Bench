###############################################
################## Alignment ##################
###############################################

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


# https://linkinghub.elsevier.com/retrieve/pii/S0092867424011590
def _ensure_list(data):
    if isinstance(data, (dict, pd.Series)):
        return [data[str(i)] for i in range(len(data))]
    return list(data)


def _string_array(data):
    return np.asarray(data).astype(str)


def _argmax_with_unique_positive_maximum(mapping_matrix, axis):
    if np.isfinite(mapping_matrix).all():
        work = mapping_matrix
    else:
        work = mapping_matrix.copy()
        work[~np.isfinite(work)] = -np.inf

    mapped_indices = np.argmax(work, axis=axis)
    maximum = np.max(work, axis=axis)
    if axis == 1:
        unique = np.sum(work == maximum[:, None], axis=1) == 1
    else:
        unique = np.sum(work == maximum[None, :], axis=0) == 1
    valid = np.isfinite(maximum) & (maximum > 0) & unique
    return mapped_indices.astype(np.int64), valid


def _infer_mapping_direction(match_pairs,
                             row_ids,
                             column_ids,
                             row_best,
                             column_best):
    """Infer the native correspondence direction from saved formal pairs."""
    pairs = np.asarray(match_pairs).astype(str)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs):
        return None

    row_lookup = {cell_id: i for i, cell_id in enumerate(row_ids)}
    column_lookup = {cell_id: i for i, cell_id in enumerate(column_ids)}
    indexed = []
    for first, second in pairs:
        row_index = row_lookup.get(first)
        column_index = column_lookup.get(second)
        if row_index is not None and column_index is not None:
            indexed.append((row_index, column_index))
    if not indexed:
        return None

    indexed = np.asarray(indexed, dtype=np.int64)
    row_agreement = np.mean(row_best[indexed[:, 0]] == indexed[:, 1])
    column_agreement = np.mean(column_best[indexed[:, 1]] == indexed[:, 0])
    if max(row_agreement, column_agreement) < 0.95:
        raise ValueError(
            "Cannot infer PI direction from formal matching pairs: "
            f"row agreement={row_agreement:.3f}, "
            f"column agreement={column_agreement:.3f}"
        )
    if row_agreement > column_agreement:
        return "row_to_column"
    if column_agreement > row_agreement:
        return "column_to_row"

    row_unique_fraction = len(np.unique(indexed[:, 0])) / len(indexed)
    column_unique_fraction = len(np.unique(indexed[:, 1])) / len(indexed)
    return (
        "row_to_column"
        if row_unique_fraction >= column_unique_fraction
        else "column_to_row"
    )


def _query_neighbors_excluding_self(model, coordinates, indices, k):
    candidates = model.kneighbors(coordinates[indices], return_distance=False)
    neighbors = np.empty((len(indices), k), dtype=np.int64)
    for row, (index, candidate_row) in enumerate(zip(indices, candidates)):
        without_self = candidate_row[candidate_row != index]
        # With more than K coincident points, sklearn may not return the query
        # index among the K+1 tied candidates. They are then all valid neighbors.
        neighbors[row] = without_self[:k]
    return neighbors


def _score_mapping(ref_coordinates,
                   target_coordinates,
                   ref_labels,
                   target_labels,
                   mapped_indices,
                   valid_mapping,
                   k):
    cell_scores = np.zeros(len(ref_coordinates), dtype=float)
    eligible = np.flatnonzero(
        valid_mapping
        & (ref_labels == target_labels[np.maximum(mapped_indices, 0)])
    )
    if not len(eligible):
        return 0.0

    ref_model = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(ref_coordinates)
    target_model = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(target_coordinates)
    batch_size = max(1, min(512, (64 * 1024**2) // max(1, 2 * (k + 1) * 8)))
    target_membership = np.zeros(len(target_coordinates), dtype=bool)

    for start in range(0, len(eligible), batch_size):
        ref_indices = eligible[start:start + batch_size]
        target_indices = mapped_indices[ref_indices]
        ref_neighbors = _query_neighbors_excluding_self(
            ref_model, ref_coordinates, ref_indices, k
        )
        target_neighbors = _query_neighbors_excluding_self(
            target_model, target_coordinates, target_indices, k
        )
        for row, ref_index in enumerate(ref_indices):
            mapped_neighbors = mapped_indices[ref_neighbors[row]]
            mapped_neighbors = mapped_neighbors[mapped_neighbors >= 0]
            if not len(mapped_neighbors):
                continue
            target_membership[target_neighbors[row]] = True
            cell_scores[ref_index] = target_membership[mapped_neighbors].sum() / k
            target_membership[target_neighbors[row]] = False
    return float(cell_scores.mean())


def _slice_values(adata, cell_ids, label_key, spatial_aligned_key):
    positions = adata.obs_names.get_indexer(cell_ids)
    if np.any(positions < 0):
        missing = cell_ids[positions < 0][:5].tolist()
        raise KeyError(f"PI cell IDs missing from AnnData.obs_names: {missing}")
    coordinates = np.asarray(adata.obsm[spatial_aligned_key])[positions]
    labels = adata.obs[label_key].astype(str).to_numpy()[positions]
    if not np.isfinite(coordinates).all():
        raise ValueError(f"{spatial_aligned_key} contains non-finite coordinates")
    return coordinates, labels


def compute_clc(adata,
                batch_key='batch',
                label_key='Ground Truth',
                spatial_aligned_key='spatial_aligned',
                k_percentage=0.025):
    """Compute direction-aware CLC from the PI and its formal matching pairs.

    The saved formal pairs determine whether rows map to columns or columns map
    to rows.  For every source location, its target is the unique positive PI
    maximum along that native direction.  CLC averages label consistency times
    mapped-neighborhood overlap over all source locations.  Spatial KNNs
    contain K other cells and explicitly exclude the focal cell.
    """
    del batch_key  # Cell IDs, rather than batch names, define each PI slice pair.
    batch_list = _string_array(adata.uns['config']['sample_list'])
    pi_list = _ensure_list(adata.uns['pi_list'])
    row_id_list = _ensure_list(adata.uns['pi_index_list'])
    column_id_list = _ensure_list(adata.uns['pi_column_list'])
    if 'matching_cell_ids_list' not in adata.uns:
        raise ValueError("Direction-aware CLC requires matching_cell_ids_list")
    matching_list = _ensure_list(adata.uns['matching_cell_ids_list'])

    if not (
        len(pi_list)
        == len(row_id_list)
        == len(column_id_list)
        == len(matching_list)
    ):
        raise ValueError("PI, ID, and formal-matching lists have different lengths")
    if len(batch_list) != len(pi_list) + 1:
        raise ValueError("sample_list must contain one more slice than pi_list")

    results = []
    for i, mapping_matrix_value in enumerate(pi_list):
        mapping_matrix = np.asarray(mapping_matrix_value)
        row_ids = _string_array(row_id_list[i])
        column_ids = _string_array(column_id_list[i])
        if mapping_matrix.shape != (len(row_ids), len(column_ids)):
            raise ValueError(
                f"PI shape {mapping_matrix.shape} does not match ID sizes "
                f"{(len(row_ids), len(column_ids))}"
            )
        row_coordinates, row_labels = _slice_values(
            adata, row_ids, label_key, spatial_aligned_key
        )
        column_coordinates, column_labels = _slice_values(
            adata, column_ids, label_key, spatial_aligned_key
        )
        n_rows, n_columns = mapping_matrix.shape
        if n_rows < 2 or n_columns < 2:
            clc_score = 0.0
        else:
            theoretical_k = int(np.ceil(k_percentage * (n_rows + n_columns) / 2))
            k = max(1, min(theoretical_k, n_rows - 1, n_columns - 1))
            row_best, row_valid = _argmax_with_unique_positive_maximum(mapping_matrix, axis=1)
            column_best, column_valid = _argmax_with_unique_positive_maximum(
                mapping_matrix, axis=0
            )
            direction = _infer_mapping_direction(
                matching_list[i], row_ids, column_ids, row_best, column_best
            )
            if direction == "row_to_column":
                clc_score = _score_mapping(
                    row_coordinates,
                    column_coordinates,
                    row_labels,
                    column_labels,
                    row_best,
                    row_valid,
                    k,
                )
            elif direction == "column_to_row":
                clc_score = _score_mapping(
                    column_coordinates,
                    row_coordinates,
                    column_labels,
                    row_labels,
                    column_best,
                    column_valid,
                    k,
                )
            else:
                clc_score = np.nan

        results.append(
            {
                'metric': 'clc',
                'value': clc_score,
                'group': f'{batch_list[i]}_{batch_list[i + 1]}',
            }
        )
    return pd.DataFrame(results)
