# Sequence simulation using backpropagation through AlphaFold2

Notebook-based examples for sequence optimization by backpropagation through AlphaFold2, using ColabDesign. The provided notebook demonstrates optimization against a fixed target structure, visualization of optimization metrics, and propagation along a rooted phylogenetic tree.

## 1. Installation

The environment targets **Linux x86_64 with an NVIDIA GPU**, a compatible CUDA 12 NVIDIA driver, and Conda (or Miniforge). An internet connection and several GB of disk space are required for Python dependencies and model parameters. Run the following from the repository root:

```bash
conda env create -f environment.yml
conda activate afbackpropagation
bash download_data.sh
python -m ipykernel install --user --name afbackpropagation --display-name "AFBackpropagation"
```

The environment pins Python 3.10.16, JAX/JAXlib 0.4.38, the CUDA 12 JAX plugins, cuDNN 9.6.0.74, NumPy 1.26.4, and the original ColabDesign Git commit `4c0bc6d67f8f967135ecccc135a26b3bfded25e8`. CUDA runtime libraries are installed through pip; the NVIDIA driver must be installed on the host. A separate system CUDA toolkit is not normally required. On an HPC system, run notebook computations on an allocated GPU node rather than a CPU-only login node. Avoid loading incompatible CUDA modules or library paths.

## 2. Run the examples

Open `afback_example.ipynb` from the repository root and run cells in order. The configuration cell defines the paths to model parameters, the target structure, the chain identifier, and the Newick tree. The first example runs 100 optimization steps and plots six trajectory metrics. The second runs a 30-step root initialization with ProteinMPNN guidance and then optimizes sequences along tree branches, writing named-node sequences to `outputs/tree_sequences.fasta`.

- `AF_DATA_DIR`: directory containing the `params/` subdirectory. You can point this to existing AlphaFold parameters instead of downloading them.
- `PDB_FILE`, `CHAIN`: target structure and chain. The default uses PDB entry [1AW0](https://www.rcsb.org/structure/1AW0), chain A (downloaded from RCSB PDB).
- `TREE_FILE`: rooted Newick file read with ETE3 (`format=1`). The included `demo_tree.nwk` is a synthetic three-tip demonstration, not an experimentally inferred tree. Use unique names for nodes whose sequences you want to retain; unnamed nodes are not recorded.
- `step_per_unit`: the number of optimization steps per branch length unit (500 in the tree example); each branch has at least one step.

For more adjustable parameters, see the notebook for details.

## 3. Model weights and upstream software

AlphaFold weights are downloaded from the public 2022-12-06 archive following the [ColabDesign setup instructions](https://github.com/sokrypton/ColabDesign/tree/main/af). You can download the weight [here](https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar).

ProteinMPNN is accessed through the pinned ColabDesign installation. Model weights are not redistributed in this repository. See the upstream projects for their respective licenses and citation requirements:

- [ColabDesign](https://github.com/sokrypton/ColabDesign) - Frank et al., Science (2024), DOI: 10.1126/science.adq1741
- [AlphaFold](https://github.com/google-deepmind/alphafold) — Jumper et al., Nature (2021), DOI: 10.1038/s41586-021-03819-2.
- [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) — Dauparas et al., Science (2022), DOI: 10.1126/science.add2187.

## 4. Citation

Please cite the associated paper when using this workflow: Simulating protein evolution with programmable fitness objectives derived from modern protein models. bioRxiv (2026). https://doi.org/10.64898/2026.10.26.761958, in addition to the upstream software as appropriate.
