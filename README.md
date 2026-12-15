# AFBackpropagation

Notebook-based examples for sequence optimization by backpropagation through AlphaFold2, using ColabDesign and optional ProteinMPNN guidance. The notebook demonstrates optimization against a fixed target structure, visualization of optimization metrics, and propagation along a rooted phylogenetic tree.

## 1. Installation

The environment targets **Linux x86_64 with an NVIDIA GPU**, a compatible CUDA 12 NVIDIA driver, and Conda (or Miniforge). An internet connection and several GB of disk space are required for Python dependencies and model parameters. Run the following from the repository root:

```bash
conda env create -f environment.yml
conda activate afbackpropagation
bash download_data.sh
python -m ipykernel install --user --name afbackpropagation --display-name "AFBackpropagation"
```

The environment pins Python 3.10.16, JAX/JAXlib 0.4.38, the CUDA 12 JAX plugins, cuDNN 9.6.0.74, NumPy 1.26.4, and the original ColabDesign Git commit `4c0bc6d67f8f967135ecccc135a26b3bfded25e8`. CUDA runtime libraries are installed through pip; the NVIDIA driver must be installed on the host. A separate system CUDA toolkit is not normally required. On an HPC system, run notebook computations on an allocated GPU node rather than a CPU-only login node. Avoid loading incompatible CUDA modules or library paths.

The environment contains the notebook kernel, not a Jupyter server. Open the notebook with an existing JupyterLab/Jupyter Notebook installation (which may run in another environment), or VS Code with its Jupyter extension, and select the **AFBackpropagation** kernel. If no frontend is installed, JupyterLab can be installed in a separate Conda environment:

```bash
conda create -n afback-jupyter -c conda-forge jupyterlab
conda activate afback-jupyter
jupyter lab
```

Optional diagnostic commands, after activating `afbackpropagation` on a GPU node:

```bash
python -m pip check
python check_environment.py
```

## 2. Run the examples

Open `afback_example.ipynb` from the repository root and run cells in order. The configuration cell defines the paths to model parameters, the target structure, the chain identifier, and the Newick tree. The first example runs 100 optimization steps and plots six trajectory metrics. The second runs a 30-step root initialization with ProteinMPNN guidance and then optimizes sequences along tree branches, writing named-node sequences to `outputs/tree_sequences.fasta`.

- `AF_DATA_DIR`: directory containing the `params/` subdirectory. You can point this to existing AlphaFold parameters instead of downloading them.
- `PDB_FILE`, `CHAIN`: target structure and chain. The default uses PDB entry [1AW0](https://www.rcsb.org/structure/1AW0), chain A (downloaded from RCSB PDB).
- `TREE_FILE`: rooted Newick file read with ETE3 (`format=1`). The included `demo_tree.nwk` is a synthetic three-tip demonstration, not an experimentally inferred tree. Use unique names for nodes whose sequences you want to retain; unnamed nodes are not recorded.
- `RG_MODE`: selects the original or manuscript-style radius-of-gyration expression; default `manuscript`. The radius-of-gyration weight is zero in both supplied examples, as in the original notebook.
- `step_per_unit`: the number of optimization steps per branch length unit (500 in the tree example); each branch has at least one step.

The original local PDB and Newick files were not included with the notebook. The public PDB download may differ from the locally prepared structure, and the demonstration tree intentionally differs from the original tree. To reproduce the original inputs, replace the downloaded PDB and set `TREE_FILE` to the original Newick file. Model selection and optimization are stochastic; exact numerical identity is not promised.

## 3. Model weights and upstream software

AlphaFold weights are downloaded from the public 2022-12-06 archive following the [ColabDesign setup instructions](https://github.com/sokrypton/ColabDesign/tree/main/af). ProteinMPNN is accessed through the pinned ColabDesign installation. Model weights are not redistributed in this repository. See the upstream projects for their respective licenses and citation requirements:

- [ColabDesign](https://github.com/sokrypton/ColabDesign)
- [AlphaFold](https://github.com/google-deepmind/alphafold) — Jumper et al., Nature (2021), DOI: 10.1038/s41586-021-03819-2.
- [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) — Dauparas et al., Science (2022), DOI: 10.1126/science.add2187.
- [RCSB PDB entry 1AW0](https://www.rcsb.org/structure/1AW0)

## 4. Reproducibility and scope

This distribution is based on the original working notebook and environment exports. It retains the original optimization weights, iteration counts, ProteinMPNN loss and tree traversal. Notebook outputs were cleared to avoid confusing historical results with fresh runs. The environment and notebook have been checked statically, but a fresh installation and end-to-end GPU run have not been performed. The exact historical ColabDesign commit could not be independently inspected during preparation. The original shallow-copy implementation (`copy.copy`) for tree branches has been retained; independence of mutable model and optimizer state across sibling branches has not been validated. This is a research example, not a validated general-purpose simulator.

## 5. Citation and licensing

Please cite the associated AFBackpropagation research article when using this workflow, in addition to the upstream software and input structure as appropriate. Article metadata and a license for the original notebook code should be supplied by the repository maintainer before public distribution; no new license is asserted here. Third-party components remain subject to their own terms.
