# File: smiles2graph_regression_opt.py

import numpy as np
from rdkit import Chem

# Assuming these functions are correctly defined in your project's Accbio library.
# These functions are responsible for converting RDKit atom/bond objects to feature vectors.
from Accbio.data_process.features import (atom_to_feature_vector, 
                                          bond_to_feature_vector)


def smiles2graph(smiles_string: str):
    """
    Converts a SMILES string to a graph data structure represented as a dictionary.
    This version includes robust error handling for invalid SMILES strings.

    :param smiles_string: The input SMILES string.
    :return: A dictionary representing the graph, or None if the SMILES is invalid.
    """

    # --- CRITICAL FIX ---
    # Attempt to create a molecule object from the SMILES string.
    # If the string is invalid, RDKit will return None.
    mol = Chem.MolFromSmiles(smiles_string)

    # Add a safety check. If the molecule object is None, it means the SMILES
    # was invalid. We must return None here to prevent the code from crashing.
    if mol is None:
        return None
    # --- END FIX ---

    # Process atoms to create node features
    atom_features_list = []
    for atom in mol.GetAtoms():
        atom_features_list.append(atom_to_feature_vector(atom))
    x = np.array(atom_features_list, dtype=np.int64)

    # Process bonds to create edge index and edge features
    if len(mol.GetBonds()) > 0:
        edges_list = []
        edge_features_list = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edge_feature = bond_to_feature_vector(bond)

            # Add edges in both directions for an undirected graph
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)

        # edge_index: Graph connectivity in COO format with shape [2, num_edges]
        edge_index = np.array(edges_list, dtype=np.int64).T

        # edge_attr: Edge feature matrix with shape [num_edges, num_edge_features]
        edge_attr = np.array(edge_features_list, dtype=np.int64)

    else:  # Handle molecules with no bonds (e.g., single atoms like "[Na+]")
        edge_index = np.empty((2, 0), dtype=np.int64)
        edge_attr = np.empty((0, 3), dtype=np.int64) # Assuming 3 bond features

    # Assemble the final graph dictionary
    graph = {
        'edge_index': edge_index,
        'edge_feat': edge_attr,
        'node_feat': x,
        'num_nodes': len(x)
    }

    return graph


if __name__ == '__main__':
    # Example with a valid SMILES string
    valid_smiles = 'CCO' # Ethanol
    graph = smiles2graph(valid_smiles)
    if graph:
        print(f"Graph for {valid_smiles}:")
        print(f"  Node features shape: {graph['node_feat'].shape}")
        print(f"  Edge index shape: {graph['edge_index'].shape}")
    else:
        print(f"Could not process SMILES: {valid_smiles}")
        
    # Example with an invalid SMILES string
    invalid_smiles = 'ThisIsNotSMILES'
    graph = smiles2graph(invalid_smiles)
    if graph:
        print(f"\nGraph for {invalid_smiles}: {graph}")
    else:
        print(f"\nCorrectly identified invalid SMILES: '{invalid_smiles}'")