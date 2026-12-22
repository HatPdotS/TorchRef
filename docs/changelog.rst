Changelog
=========


Unreleased
----------

- ``Scaler`` accepts a ``MixedModel``: each member gets its own bulk solvent, and they are combined at the mixture's current fractions on every evaluation, so the solvent follows a fraction refinement and contributes to its gradient
- New ``ModelFT.solvate(data)`` adds water oxygens picked from the model's sigma_A-weighted mFo-DFc map, in place, and ``ModelFT.pick_waters(data)`` returns the sites without adding them; both maps leave out the free reflections. The picker itself (``torchref.model.picking.pick_waters``, thresholds in ``WaterPickingRules``) takes the two maps
- New ``Model.add_atoms`` and ``Model.remove_atoms`` change a model's atom set in place: the model and its context stay, values and refinable sets carry over, the hydrogen policy applies to added atoms, and restraints rebuild on next access; a refinement that holds the model carries on without a reset. Underneath, ``Topology.with_atoms`` / ``without_atoms`` and ``ModelContext.replace_atoms``
- State built over a model's atoms is keyed on the atom set (``torchref.utils.IdentityKey`` over ``ctx.topology``) rather than cleared by hand: the model's per-atom buffers, the ADP locality and SIMU pair lists, the coordinate-similarity atom map, the bulk-solvent mask and an ``AmberTarget``'s OpenMM system rebuild by themselves after an atom-set change.
- ``Map`` computes sigma_A-weighted ``"2mFo-DFc"`` and ``"mFo-DFc"`` maps (``sigma_a``; estimated by the new ``sigma_a_from_data``, which the ``ml``-family X-ray targets read too, and available from their new ``sigma_a_estimate()``), can leave out the free reflections (``exclude_free``) and can give those the model's own term instead (``fill_free``); ``weighted_map_coefficients`` and ``figure_of_merit`` form the coefficients
- New ``torchref.topology.contacts`` (``image_pairs``, ``nearest_images``: distances between two sets of sites across symmetry and lattice translations) and ``torchref.base.fourier.peaks`` (``local_maxima``, ``interpolate_trilinear`` on a periodic map)
- Batched molecular-replacement maps on CUDA (Triton): ``rotation_function_maps`` returns ``(B, n_beta, N, N)`` rotation-function maps and ``translation_function_maps`` ``(R, nx, ny, nz)`` translation-function maps per system, for many (model, data) systems in one call
- Fixed ``Model.rotate`` and the molecular-replacement pipeline's oriented search model leaving anisotropic ADPs unrotated: ``U`` now turns with the coordinates, ``U' = R U R^T``
- Fixed float32 accuracy loss in the fast rotation function's spherical Bessel table near the zeros of ``j_0``: it normalises on ``j_0`` or ``j_1``, whichever is larger
- Fixed ``fast_translation_function`` failing when the candidate's ``h_R`` is not on the default device
- Added the intensity maximum-likelihood target ``--xray-mode ml_i``: the Rice model error of ``ml_full`` with the measurement error a Gaussian on the observed intensity, so negative intensities are fitted as measured and no French-Wilson amplitude enters the likelihood
- Faster VDW pair-list builds for models with many alternates or with atoms spread over the cell: the search skips symmetry images out of reach of the model and pairs between different altlocs
- ``torchref.model`` and the voxel-list density splat no longer need ``torch.jit.script``, which torch 2.16 removed
- Symmetry origin shifts, polar axes and crystallographic pose equivalence: ``Symmetry.centring_vectors``, ``polar_axes``, ``allowed_origin_shifts`` and ``cartesian_rotations`` derive translational Euclidean normalizers for every space-group setting; ``equivalent_poses``, ``pose_distance`` and ``poses_equivalent`` compare placements up to symmetry, lattice and origin shifts; ``torchref.base.alignment`` adds ``so3_exp``, ``rotation_angle``/``rotation_angle_deg``, ``kabsch`` and rigid-motion gradient projection
- New ``LossState.maintenance(prefix=None)`` runs the between-step hook of every registered target, or of those under a key prefix, for loops that drive ``LossState.aggregate`` themselves
- New ``batched_geometry_nll`` (``torchref.refinement.targets.geometry``) computes the summed bond, angle, chiral, torsion, omega and plane NLL of a ``(B, n_atoms, 3)`` batch of conformers sharing one ``Restraints``, with one kernel call per term
- New ``BabinetScaler`` (``torchref.scaling``): a ``ScalerBase`` with a multiplicative Babinet bulk-solvent factor ``1 - k_sol * exp(-B_sol * (sin(theta)/lambda)^2)``, for fits that have ``F_calc`` but no mask; it refuses a mask-based solvent on top
- ``ml_full`` and ``ml_i`` run fused float32 kernels on CUDA (Triton), MPS (Metal) and the CPU (Rust; requires ``torchref-kernels`` 0.3.0; in a source checkout, rebuild with ``pip install ./kernels``). They return first derivatives only: ``create_graph=True`` through these targets raises, and ``torchref.utils.use_portable()`` selects the eager form
- Removed the ``TORCHREF_COMPILE_TARGETS`` setting (``torchref.config.compile_targets``, ``get_compile_targets``): the fused kernels replace the compiled ``ml_full`` quadrature, and the environment variable has no effect
- Twin refinement for two-domain (pseudo-)merohedral twins, owned by the scaler (``TwinScaler``, ``CollectionTwinScaler``): ``--twin-law``, ``--twin-fraction``, ``--refine-twin-fraction`` in ``torchref.refine`` and ``torchref.difference-refine``, or ``Refinement(twin_law=...)``. Every loss, R-factor and scale fit sees the twinned prediction; the Gaussian and least-squares rows need nothing more, and the new ``ml_i_twin`` row (and the collection ``ml_twin`` channel) moment-match the two domains' Rice densities. A law starting with ``-`` is accepted as given
- Under a twin law the free set is closed by default (a work reflection whose mate is free becomes free; ``--keep-free-set`` keeps the input set), and ``torchref.uniform-rfree --twin-law`` and ``ReflectionData.generate_rfree_flags(twin_law=...)`` draw twin mates into one set
- The twin fraction is estimated from absolute intensities with a per-shell slope, intercept and residual variance (``estimate_twin_fraction``) rather than through an X-ray target, which would bias it toward 0.5 under model error. Data indexed in the twin law's other setting are flagged with a warning, and the fraction in use is kept, instead of being reported as a fraction of 0.5
- ``ml_i_twin`` and the collection ``ml_twin`` channel fit ``sigma_A``, ``alpha`` and the model error per twin domain (``TwinMates``), average neither the measurement error nor reflections the twin law maps onto themselves, and so no longer understate the variance of twinned data
- A twin law that relates no two reflections (the identity, or a symmetry of the crystal) or does not preserve the crystal's symmetry is refused; a refused ``Refinement.set_twin`` leaves the refinement unchanged; and ``Refinement.load_state`` restores the twin fraction and refuses a checkpoint refined with another twin law
- ``torchref.difference-refine`` names the target whose weight it calibrates in the log, instead of calling every one "two-moment"


Version 0.8.1
-------------

- New ``ModelContext.from_sequence`` builds a model context from chain sequences, with no atom table or coordinates; its restraints need none either (``peptide_links="sequence"``, ``disulfides="open"``)
- FFT structure factors no longer depend on ``--dmin`` through grid aliasing: atoms are blurred to keep the alias error below ``TORCHREF_ALIASING_TOLERANCE`` (new, default 1e-2), and ``F`` is unblurred after the FFT
- Fixed silently wrong CUDA (Triton) restraint targets on non-contiguous inputs, and disulfides and links missing from PDB/mmCIF output
- Fixed bug in CPU density splat on x86-64 causing significant slowdown; requires ``torchref-kernels`` 0.2.1


Version 0.8.0
-------------

Breaking changes
~~~~~~~~~~~~~~~~
- Output goes through the standard ``logging`` module (one logger per module under ``torchref``) and the ``verbose`` argument is gone from every class, function and method. As a library TorchRef now shows only warnings; use ``torchref.set_verbosity(1)`` (or ``TORCHREF_LOG_LEVEL``) for progress, ``torchref.verbosity(...)``/``torchref.quiet()`` for a block. The CLI ``-v`` levels are unchanged
- Warnings about runtime and data conditions (CPU fallback, thread count, R-free flag balance, Wilson B, CRYST1 mismatch, occupancy clamping, stale checkpoint keys) are log records, not Python warnings; deprecations and API misuse still raise ``warnings.warn``
- The finite-value asserts and the setup-failure state dump that ran at ``verbose`` 2-3 are controlled by ``TORCHREF_DEBUG_CHECKS``
- ``import torchref`` no longer imports torch: the top-level names (``Model``, ``ReflectionData``, ``dtypes``, ...) load on first access, and ``TORCHREF_DTYPE_*``/``TORCHREF_DEVICE`` are read then
- ``torchref.difference-map`` takes ``-o`` as a directory (``difference_map.mtz``, ``summary.json``) and gains ``--dmax``; the difference MTZ adds ``DELFWT`` (``dF`` times the ``--ded-weight`` weight), writes the phase-aware and scalar extrapolations by default, and renames ``FC``/``PHIC``/``PHIC_diff`` to ``Fc_light``/``PHFc_light``/``PHdFc``

New features
~~~~~~~~~~~~
- CLI ``-q`` and ``--log-file``; warnings go to stderr, progress and results to stdout
- Batched structure factors: the density splats, ``build_electron_density``, map symmetry, the reciprocal extractor and ``SfFFT`` take a batch of models sharing one crystal, as dense ``(B, N, ...)`` atoms or flat atoms with ``batch_offsets``, and return ``(B, ...)`` maps and ``(B, n_reflections)`` structure factors
- The CUDA (Triton) density splat runs in float64 instead of falling back to the portable splat
- The CUDA (Triton), Metal and fused CPU (Rust) density splats have analytic second derivatives: a Hessian-vector product through them (``create_graph=True``) runs in the native kernels, where CUDA and Metal raised and the CPU recomputed through the portable splat

Performance
~~~~~~~~~~~
- Every command-line tool answers ``--help`` and argument errors without importing torch

Fixes that change results
~~~~~~~~~~~~~~~~~~~~~~~~~
- Difference maps take their phases from a fit of the dark model alone, so they no longer change with ``-lm``; without ``--dmin`` the models' FFT grid follows the data instead of a fixed 1.0 Å
- Disulfide detection no longer bonds conformer ``A`` of one cysteine to conformer ``B`` of its partner: an ``SG`` with an altloc pairs only with the same altloc or a blank one
- Amino acids gain C-beta dihedral restraints (``N-C-CA-CB``, ``C-N-CA-CB``, σ 2.5°, as in Phenix), torsion origin ``cbeta``; refined models no longer show MolProbity C-beta outliers from the loose library CA angles
- Staggered (period-3) dictionary torsions about bonds in rings of five or fewer atoms are no longer restrained: no ring pucker can reach them, so proline and hydroxyproline rings were strained toward impossible geometry

Other fixes
~~~~~~~~~~~
- The CPU and Metal density splats no longer raise in backward on non-contiguous ``xyz`` or ADPs (e.g. a transposed view)

Dependencies
~~~~~~~~~~~~
- Requires ``torchref-kernels`` 0.2.0 (ABI 2), whose CPU splat entry points take batch offsets; in a source checkout, rebuild with ``pip install ./kernels``
- ``tqdm`` accepted up to 4.70


Version 0.7.0
-------------

Breaking changes
~~~~~~~~~~~~~~~~
- Atom identity, topology, restraints and hydrogen policy moved from ``Model`` to ``ModelContext``; ``Model.pdb`` is deprecated
- ``torchref.restraints`` moved into ``torchref.topology``; ``Restraints`` takes the coordinates it scores
- ``--hydrogens keep|add|strip`` and ``--hydrogen-mode atoms|riding`` replace ``strip_H``/``add_hydrogens``
- Anomalous scattering is off unless ``--wavelength`` is given (it defaulted to 1.0 Å)
- Bulk-solvent phase offset removed; ``optimize_phase`` is deprecated
- ``phased-difference-map`` is now ``difference-map``: fewer default columns (``--all-columns``), renamed (``dF``, ``W_InVa``)
- Refinement checkpoints restore only through ``load_state``; ``Refinement.create_from_state_dict`` is removed
- ``french_wilson_auto`` moved to ``torchref.io.datasets``; ``CollectionRiceTarget`` is now ``CollectionMLTarget``
- Refinement writes its own PDB/mmCIF header instead of copying the input's
- ``DatasetCollection.scale()`` returns ``ScaledDataset`` members; ``ReflectionData`` holds no scale parameters or E values (use ``WilsonNormaliser``)
- Many unused public functions, classes and aliases removed; numba is no longer a dependency

New features
~~~~~~~~~~~~
- Node-field ADP representation (``--adp-mode field|field_aniso|preserve``)
- Refinable riding hydrogens, generated from monomer-library templates
- Topology graph (``Topology``, ``AtomGraph``, ``ResidueGraph``) with Phenix-style ``select``
- Joint relative scaling of observed datasets with no reference dataset (``DatasetScaler``)
- DED weights without resolution shells (``--ded-weight``, default ``q``; ``--difference-sigma-scale``) and ``--two-moment``
- New CLIs ``torchref.uniform-rfree`` and ``torchref.simulate-noisy-data``; CrystFEL ``.hkl`` reader
- French–Wilson fits a smooth anisotropic Wilson prior and shrinks weak reflections instead of rejecting them

Performance
~~~~~~~~~~~
- CPU density kernels ship prebuilt in the new ``torchref-kernels`` package (Rust): nothing is compiled at runtime, ``ninja`` is no longer a dependency, and the CPU splat is multithreaded on macOS. Wheels cover Linux x86_64/aarch64, macOS arm64 and Windows x86_64; other platforms run the portable CPU kernels unless ``torchref-kernels`` is built from source
- Faster CPU VDW pair search, hydrogen-mode switching and ADP-locality neighbours; ``SfFFT`` stores no real-space grid
- The command-line tools set ``OMP_WAIT_POLICY=PASSIVE``, so idle OpenMP workers no longer spin on the cores the CPU kernels need: multithreaded CPU refinement is faster. Library use is unchanged; see the CLI guide to opt in

Fixes that change results
~~~~~~~~~~~~~~~~~~~~~~~~~
- Unit-cell metric for triclinic and rhombohedral cells; dihedral sign for sugar and nucleotide torsions
- Anomalous f′/f″ applied in every space group, with B-factors
- Maps: centric reflections counted once, 2Fo−Fc sign in written MTZs, ``Map`` uses scaled F_calc
- Reading: CIF loop rows, ANISOU columns, SF-mmCIF intensities and free flags, multi-model PDBs, non-reference settings
- Restraints: shared restraints counted once across conformers, non-bonded exclusions and H-bonds, X-Pro PTRANS
- Refinement: frozen parameters stay frozen, rigid-body translations refine, the scaler is refit warm each cycle
- Density kernels on CPU, CUDA and MPS; long matrix products on MPS; REMARK 3 angle RMSD reported in degrees
- CUDA ``ls``/``nll`` X-ray kernels score a signed ``F_calc`` as ``|F_calc|``, as the eager path does
- ``WilsonNormaliser`` with ``s_lo``/``s_hi`` wider than the data: stable in float32 and no longer truncated by its log clamp

Other fixes
~~~~~~~~~~~
- Many crash, device and dtype fixes across CPU, CUDA and MPS
- Fixed bug where the forward cache could serve stale results when given a new input tensor and the old tensor was already freed

Experimental
~~~~~~~~~~~~
- Molecular replacement reworked; solutions are placed in the data's unit cell
- OpenMM adapter with GAFF2 ligands; Amber targets rebuilt on it; ensemble, kinetic and real-space target fixes

Internal
~~~~~~~~
- Integer tensors follow ``TORCHREF_DTYPE_INT``; tests are selected by path; CPU and MPS CI run on pull requests
- The paper's figure scripts, source data and manuscript moved out of ``paper/`` into the companion repository `HatPdotS/TorchRef-paper <https://github.com/HatPdotS/TorchRef-paper>`_


Version 0.6.4
-------------
- Fixed the bulk-solvent ``F_sol`` staying at the starting model's mask for every refinement macrocycle
- Fixed restraint dictionaries defining several compounds yielding restraints for only one of them
- Fixed chirality restraints being dropped for the ``positiv``/``negativ`` spellings used by the CCP4 library
- Compounds that come back with no bond restraints are now reported
- Fixed written phases (``PH-model``, ``PHWT``, ``PHDELWT``) being negated for reflections whose input Miller indices lay outside the CCP4 ASU
- Reflections remapped to the CCP4 ASU on load are now reported
- Switched the scaler's default scale-fit objective from ``nll`` to unit-weight ``ls``
- Replaced the per-bin ``log_scale`` with a Chebyshev polynomial ``c_iso`` in sin(theta)/lambda
- Replaced the solvent Debye-Waller factor with ``k_sol exp(-ln2 (ss/ss_half)^n)``, merged sigmoid exponential form
- Fixed the solvent-mask candidate enumeration, which missed voxels near the atom's grid node
- Removed the solvent-mask Gaussian smoothing
- Fixed the scale fit's float64 normalisation constant, which broke MPS
- Batched direct summation now returns ``dtypes.complex`` instead of always ``complex128``


Version 0.6.3
-------------
- Fixed peptide-linked residues keeping their free-amino-acid restraint angles
- Added switch to turn off caching mixin
- Switched the ADP distribution restraint from a Gaussian in log(B) to the shifted inverse-gamma distribution of Masmaliyeva & Murshudov (2019)
- Reworked outlier rejection to follow Wilson criteria
- Reworked free flag generation so Friedel pairs get matching flags
- Fixed a bug where σ_A estimation did not work on MPS


Version 0.6.2
-------------
- Deprecated outlier flagging strategy
- Rewrote X‑ray targets into five independent classes (nll, nll_beta, ml, ml_noalpha, ml_full) and XRAY_TARGETS.by_name.
- Consolidated X‑ray loss math into Gaussian, Rice, marginalised Rice primitives; NLLXrayTarget replaces GaussianXrayTarget.
- Fixed crash in difference refinement with mismatched reflection files: HKL reindexing (``validate_hkl``/``remap``/``reduce_to_spacegroup``) now carries all per-reflection fields (including the anomalous bookkeeping read by ``hkl_for_sf()``) instead of a hardcoded subset.
- Added a metal shader for structure factor calculation
- Standardized structure factor calculation geometry
- Split gpu tests into cuda and mps
- Reworked VDW pair list creation
- Reworked backend dispatch: which kernel runs is now read from one declarative table per kernel family (device, dtype, availability probe, failure policy), replacing two hand-written if/elif ladders.
- Added preconditioned L-BFGS optimizer for joined refinement.


Version 0.6.1
-------------
- Fixed bug in beta estimation that caused instability in GPU refinement
- Fixed reporting bug in the collection scaler where R-factor reporting ignored masks


Version 0.6.0
-------------
- Switched to per-atom cutoff radii for the electron-density sampling and added a global sigma cutoff
- Implemented Phenix style sigma A weighting in the Maximum likelihood target (New default for refinement)
- Set Ramachandran restraints to be off by default (to enable specify a non zero weight)
- Added collection versions of the sigma A target
- Fixed bug in Rfree-generation now min 1000 reflections per bin, min 50 free reflections max 2% and 10 bins
- Deprecated internal coordinates
- Renamed Maximum likelihood target to Rice target, Sigma A target to Maximum likelihood target.
- Moved alignment into experimental
- Fixed Fast rotation function, current blocker on alignment is the rescoring function
- Moved kinetic to experimental
- Added monolithic refinement under experimental
- Moved ensemble refinement to experimental
- Fixed antechamber handling of non-standard residues
- Refinement now freezes all residues missing restraints (xyz)
- Changed reflection data accessor api to use property style data selection
- Added benchmark to the paper folder where we refine from alphafold start coordinates
- Added isotropic / anisotropic switch and selection to refinement cli
- Updated many docstrings, and fixed some bugs


Version 0.5.3.3
---------------
- Fixed U_aniso parametrization and line search instability during refinement with anisotropic b-factor
- Fixed kinetic module import
- Set default similarity weight in difference refinement to 0


Version 0.5.3.2
---------------
- Added 10 GB VRAM requirement for default GPU device selection
- Slaved CLI device detection to the default device selection
- Fixed device mismatch crash on CUDA/MPS when the VDW pair list was refreshed mid-refinement: the maintenance-triggered rebuild now migrates the fresh VDW pair list, hydrogen topology, and exclusion hash to the model device (PR #19)


Version 0.5.3.1
---------------
- Fixed problem where TorchRef defaults to old gpus and crashes, now checking if gpu is actually usable, before setting default device to cuda, if not it will default to cpu and print a warning.


Version 0.5.3
-------------
- Fixed dtype inconsistencies and centralized dtype handling
- Centralized default device handling
- Added compatibility with Metal Performance Shaders


Version 0.5.2
-------------
- Cleaned up build solvent mask calculation
- Added DeviceMixin for centralizing device handling across all classes


Version 0.5.1
-------------
- Fixed masked tensor problem under torch 2.9
- Added Link parsing and restraint as bond
- Reduced memory usage during neighbor search for VDW target
- Separated out loss functions from targets, logic moved to base/targets
- Added Triton kernels with analytic backward for all four xray Targets and most other Targets
- Cached XrayTarget.get_data constants across closures
- Replaced slow tensor[indices] backwards (sort + dedup scatter) with ``index_add_`` in the symmetry extractor, scaler bin gathers, and MixedTensor; skip the indexing in get_iso / get_aniso when it covers all atoms


Version 0.5.0
-------------
- Fixed two bugs in restraints related to peptide bonds
- Centralized closure infrastructure in LossState, added systematic parameter freezing and cache management to the optimization functions as well as step pruning
- Switched main xray target to bhattacharyya distance between observed and calculated structure factor distributions.
- Added model error estimation based on bfactor distribution and Fisher information
- Fixed weighting necessity by moving to unscaled log likelihoods for all targets, overfitting weights remain
- Fixed missing angle in Proline geometry
- Fixed restraint issues where peptide bonds were not being recognized across altlocs
- Fixed OOM errors in refinement caused by solvent map creation by explicitly handling symmetry
- Implemented VDW restraints between symmetry mates, and vectorized spatial hashing for gpu friendly neighbor search
- Migrated difference-refine script to the collection infrastructure, similarly migrated validate_ded and phased difference map
- Added free CC calculation to validation_ded in reciprocal space
- Deprecated scaler cli args as they are now always scaled together
- Merged collection and basic kinetic infrastructure
- Renamed column names in difference-refine output to be more concise and accurate
- Fixed some bugs in collection architecture and
- Added PDB deposition headers (REMARK 3 with refinement statistics) and mmCIF coordinate writing
- Added unified RefinementMetadata that renders to both PDB and mmCIF using PDBx/wwPDB field names
- All refinement CLI scripts now write both PDB and mmCIF by default
- Added torchref.add-metadata CLI tool for adding metadata to existing files
- Added input file header pass-through for PDB and mmCIF


Version 0.4.3
-------------

- Refactored and standardised cli args
- Unified validation-ded and difference-refine scaler logic and added flags for separate vs shared scalers
- Added option for other difference targets mainly rice, Does not seem to make a difference


Version 0.4.2
-------------

- Fixed bug where reflection data object in the refinement was not created on cuda when specified.
- Fixed macos crash, not catching compilation error in c++ extension for scatter add


Version 0.4.1
-------------

- fixed weird pytorch numpy compatibility issues


Version 0.4.0
-------------

- Added cli tool for running difference refinement
- Refactored targets
- Cleaned up and refactored dispatch in Structure factor calculation
- Added fast cpu scatter c++ implementation for structure factor calculation
- Added 2 custom triton kernels for structure factor calculation, one for the general case and one optimized for the common case of isotropic B factors and orthogonal cells
- Added difference target
- Added dataset scaling to DatasetCollection
- Added Ramachandran restraints
- Added partial compilation support for loss states
- Added map module for calculating and writing maps
- Added real space targets for refinement
- Finetuned default hyperparameters for LBFGSRefinement
- Switched from downloaded entire monomer library to lazy downloading of required monomers

- Added basic Langevin thermostat based SA refinement implementation, needs testing and validation
- Added 2 dev implementations of internal coordinate parametrisations, need more testing
- Added a Amber loss target function, needs valdiation


Version 0.3.2
-------------

- Hotfix for imports, bundled data and a minor bug in LBFGSRefinement


Version 0.3.0
-------------

- Initial public release

Major changes:

- Separated ED building and SF calculations out of the ModelFT module
- Resolved scaler model dependency
- Restraints are now tracked by the base model object instead of refinement
- Targets are no longer dependent on the refinement object, only reference the respective model and if required ReflectionData object
- Restructured math functions and renamed to base
- Introduced centralized dtype handling for all functions to avoid conflicts, default dtypes are torch.float32, torch.int32, and torch.complex64
- Unified base Symmetry and SpaceGroup object into the SpaceGroup object

Additions

- Implemented Fast translation and rotation search functions for alignment module (rotation search does not work reliably at the moment)
- Implemented Rigidbody refinement
- Implemented and validated scaffold for full stack alignement (does not work reliably)
- Added E factor conversion to the reflection_data class


Version 0.2.0
-------------

- Core refinement framework
- Support for MTZ, PDB, and CIF file formats
- Geometry restraints (bonds, angles, torsions, planes)
- Bulk solvent model
- GPU acceleration via CUDA
- Full state_dict support for checkpointing


Version 0.1.0
-------------

*Internal release*

- Initial implementation
- Basic structure factor calculations
- Least squares target function
