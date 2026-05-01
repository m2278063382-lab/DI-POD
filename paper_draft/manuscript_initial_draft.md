# A Task-Oriented DI-POD Framework for Projection-ROM-Based Sparse-Sensor Damage Localization

Manuscript type: Research Article

## Highlights

- A task-oriented reduced-basis design framework is proposed for projection-ROM-based sparse-sensor SHM.
- Basis selection combines normalized full-field and sparse-sensor damage-indicator and localization metrics rather than reconstruction error alone.
- Response POD, curvature-sensitive modes, and damage-induced residual modes are combined in a task-aware candidate dictionary.
- Validation-based automatic rank selection is used under shared noisy sparse-sensor comparison protocols.
- Beam, plate, and a cross-stiffened-panel extension clarify the contribution boundary within the projection-ROM family, while direct sensor-library baselines remain competitive.

## Abstract

Projection-based reduced-order models are attractive for structural health monitoring because they can accelerate repeated finite element evaluations and provide compact physics-based state representations for repeated diagnosis. However, a conventional proper orthogonal decomposition (POD) basis is optimized for global response reconstruction, whereas sparse-sensor damage localization depends on preserving damage-sensitive modal-strain-energy, curvature, and residual information that may lie in low-energy subspaces. This mismatch is amplified under sparse sensing, because a basis that is accurate in the full field is not necessarily well aligned with the sensor matrix. This paper proposes a task-oriented damage-indicator POD (DI-POD) framework for projection-ROM-based sparse-sensor damage localization. The candidate dictionary combines response POD modes, curvature-weighted POD modes, and damage-induced residual modes. A greedy validation objective then selects reduced bases using normalized full-field and sparse-sensor damage-indicator, localization, curvature-feature, and reconstruction metrics, followed by automatic rank selection under a common evaluation protocol for all compared ROMs.

The framework is assessed on a one-dimensional Euler-Bernoulli cantilever beam, a two-dimensional Mindlin rectangular plate, and a supplementary cross-stiffened panel extension benchmark. In the plate case with nine displacement sensors and 3% measurement noise, the primary task-oriented DI-POD variant increases the engineering-facing Top-3 patch hit rate from 0.1429 to 0.2262 relative to POD and reduces the predicted-center distance from 0.3166 to 0.3017, while also outperforming reconstruction-oriented DI-POD on the main localization metrics. Additional plate stress tests for nonuniform stiffness mismatch, boundary-adjacent stiffness reduction, sensor dropout, and sensor gain bias show that the task-oriented basis remains more competitive within the projection-ROM family than reconstruction-oriented alternatives. The computational benchmark indicates a reduction in single-case online diagnosis time from 136.56 ms for direct full-order recomputation to 6.14 ms with a retained-basis representation of 0.051 MB. In the cross-stiffened panel extension, the task-oriented basis still improves Top-3 hit over POD but does not retain a center-distance advantage. However, the direct `Sensor-library direct DI` baseline remains stronger on the main plate engineering metrics. The contribution of this study is therefore a task-aware reduced-basis design strategy for projection-ROM-based SHM rather than a universal replacement for direct memory-based localization baselines, and experimental validation remains future work.

Keywords: reduced-order model; proper orthogonal decomposition; structural health monitoring; sparse sensors; damage localization; modal strain energy; digital twin

## Nomenclature

| Symbol | Meaning |
| --- | --- |
| `X` | snapshot matrix assembled from modal displacement vectors |
| `U_r` | reduced basis with rank `r` |
| `S` | sparse sensor selection matrix |
| `B` | curvature or bending-feature operator |
| `DI` | modal-strain-energy-based damage indicator |
| `J` | task-oriented DI-POD basis-selection objective |
| `wSparseDI` | weight of sparse-sensor damage-indicator error |
| `wSparseSoft` | weight of sparse-sensor soft localization error |
| `wSparsePatch` | weight of sparse-sensor patch localization penalty |

## 1. Introduction

Structural health monitoring (SHM) aims to transform measured structural responses into actionable information on structural safety, damage location, and maintenance decisions. Classical SHM studies have emphasized that a monitoring method should not only detect changes but also support localization, severity assessment, and decision-making under limited and noisy measurements [13,14]. Recent reviews further show that modern SHM is moving toward large-scale sensing, data-driven diagnosis, and digital-twin-style decision support [7-11]. Nevertheless, practical SHM deployment remains difficult because sensors are sparse, environmental and operational uncertainties are unavoidable, and full-field structural states are usually unavailable [11].

Finite element (FE) models provide a physics-based route for simulating damage-induced changes in modal parameters and strain energy distributions. Modal-strain-energy-based indices are widely used for vibration-based damage localization because damage modifies local stiffness and therefore changes modal strain energy distributions [12]. However, high-fidelity FE simulations are often too expensive for repeated parametric studies, uncertainty analysis, or real-time updating. Reduced-order modeling (ROM), especially projection-based ROM, has therefore become a central tool for accelerating high-dimensional physics-based models [1]. For parametric systems and digital twins, ROM can reduce computational cost while retaining interpretable physics [1,5,6].

Proper orthogonal decomposition (POD) is one of the most widely used projection bases. It represents structural responses with dominant data-driven modes obtained from a snapshot matrix. POD is closely connected to principal component analysis and has been used extensively for surrogate modeling and physics-based machine learning [4]. Non-intrusive ROM, operator inference, and dynamic data-driven model reduction further broaden the applicability of ROM when full FE operators are not directly available [2,3]. In digital-twin applications, ROM is often viewed as a key enabling technology because it can provide fast physics-based prediction and updating [5,6].

Despite these advantages, conventional POD is not automatically optimal for SHM. The standard POD objective minimizes global reconstruction error. Damage-sensitive components, however, may have small energy but high diagnostic value. Preserving dominant displacement modes may therefore be insufficient for accurate damage localization. This limitation is particularly relevant when only sparse sensors are available, because sparse reconstruction quality depends not only on the full-field basis but also on the interaction between the basis and the sensor matrix. Sparse sensor placement and reconstruction methods have shown that low-dimensional patterns can be exploited to recover high-dimensional states from few measurements [15,16]. However, many sparse-sensor studies optimize reconstruction or classification, while the reduced basis itself is not necessarily optimized for damage-indicator accuracy or localization performance.

Recent deployment-oriented SHM studies further show that the practical bottleneck is not only feature sensitivity but also benchmarkability, transferability, and data quality management. Buckley et al. benchmarked feature extraction and feature-selection strategies on the S101 and Z24 bridge datasets [17], while Pan et al. used transfer learning to detect anomalous monitoring data across long-span bridges under scarce labels [18]. Sensor reliability itself has also become a first-order topic: recent works address vibration-based sensor fault diagnosis under ambient excitation [22], information-theoretic SHM reliability under sensor failures [23], and Bayesian treatment of removable-sensor attachment uncertainty [24]. These studies strengthen the case that SHM methods should be evaluated not only under nominal noise, but also under deployment-imperfect sensing conditions.

Recent SHM reviews show rapid progress in machine learning and deep learning for vibration-based damage detection [7,9]. These methods can be powerful, but they often require large labeled datasets and may have limited interpretability for structural diagnosis. A physics-informed ROM can provide a complementary route: it keeps a clear link with FE models and modal damage indicators, while still enabling fast sparse-sensor diagnosis. The remaining gap is that the ROM basis should be selected for the actual SHM task, rather than for full-field reconstruction alone.

In parallel, recent digital-twin and hybrid physics-data studies increasingly combine monitored data with FE models through reduced-order, multi-fidelity, and uncertainty-aware pipelines. Examples include a digital-twin framework enhanced by physics-based reduced-order modeling and stochastic time-series models [19], a multi-fidelity SHM surrogate that combines reduced-order models and neural networks [20], a recent review of digital-twin-enabled structural integrity management [21], deep surrogate models for spatial-field reconstruction with quantified uncertainty [25], physics-informed digital twins for concrete structural assessment [26], and digital-twin-driven condition monitoring using multi-datasets and hierarchical Bayesian FE uncertainties [27]. These works clearly demonstrate the momentum of hybrid physics-data SHM, but their reduced or surrogate models are primarily used to accelerate simulation, align physical and virtual states, or support downstream monitoring, not to choose a projection basis that explicitly preserves sparse-sensor localization information.

This paper addresses this gap by proposing a task-oriented DI-POD framework for projection-ROM-based SHM. The central idea is to design the reduced basis for sparse-sensor damage-indicator preservation and localization rather than for full-field response reconstruction alone. Within the broader SHM chain, the present study focuses on localization under sparse sensing rather than on severity estimation. The primary contribution is the basis-selection strategy without a patch penalty; a patch-level term is retained only as an exploratory plate-specific extension in the later sensitivity study. The method is not presented as a universal replacement for all SHM strategies; instead, it is positioned as a task-aware basis-design method inside the projection-ROM workflow. The contributions are:

1. A task-oriented reduced-basis selection objective is formulated to couple normalized full-field and sparse-sensor SHM metrics and explicitly target damage-indicator preservation and localization.
2. A projection-ROM candidate dictionary is constructed from response POD modes, curvature-sensitive modes, and damage-induced residual modes, together with greedy validation-based basis selection and automatic rank selection.
3. A controlled repeated-noise evaluation protocol with shared seeds and identical sparse-sensor layouts is used to compare the proposed method against POD, Curv-POD, reconstruction-oriented DI-POD, and direct sensor-library SHM baselines.
4. Beam and plate studies quantify localization trade-offs within the projection-ROM family, computational cost, and robustness to model mismatch and sensor anomalies, while also exposing the remaining gap to stronger memory-based SHM baselines.

The remainder of this paper is organized as follows. Section 2 introduces the FE-based damage dataset, POD baseline, sparse reconstruction, damage indicator, soft localization metric, and proposed sparse-task DI-POD objective. Section 3 describes the beam and plate numerical examples. Section 4 reports the main comparison, robustness tests, and ablation results. Section 5 summarizes the conclusions and limitations.

## 2. Methodology

### 2.1 Task-oriented basis-design rationale

For a fixed rank `r`, conventional POD solves a reconstruction problem of the form

```math
\min_{U_r^T U_r = I} ||X - U_r U_r^T X||_F^2,
```

so the retained subspace is optimal for preserving the most energetic content of the snapshot matrix `X`. This objective is appropriate when the downstream quantity of interest is full-field response recovery, but it does not directly preserve the quantities used for vibration-based damage localization.

In the present SHM setting, localization is inferred from modal-strain-energy redistribution, curvature-sensitive features, and damage-induced residual patterns. These quantities depend on spatial derivatives and local stiffness contrasts rather than on displacement energy alone. A mode or residual vector can therefore be low-energy in the Euclidean snapshot norm but still be important for reconstructing the damage-indicator field or the predicted damage center.

Sparse sensing introduces a second mismatch. The damaged state is not observed directly in the full field; it is inferred from `y = S x + eta`, where `S` is the sensor matrix. A basis that is near-optimal for full-field projection can still interact poorly with `S`, leading to unstable coefficient recovery or loss of localization information after sparse reconstruction.

These observations motivate the proposed task-oriented basis design. First, the candidate dictionary is enriched beyond response POD by adding curvature-sensitive modes and damage-induced residual modes, so that low-energy but diagnosis-relevant directions are available for selection. Second, basis selection is driven by validation metrics that directly measure damage-indicator preservation and localization under sparse sensing, rather than by reconstruction error alone. The proposed framework is therefore intended to improve the localization relevance of projection-ROM bases within sparse-sensor SHM workflows.

### 2.2 FE modal snapshots and damage parameterization

The high-fidelity model is written in the standard undamped eigenvalue form

```math
K(theta) phi_j(theta) = omega_j^2(theta) M phi_j(theta),
```

where `K(theta)` and `M` are the stiffness and mass matrices, `theta` denotes the damage parameters, `omega_j` is the `j`th natural circular frequency, and `phi_j` is the corresponding mode shape. Damage is modeled as a local stiffness reduction in selected elements or element patches. For a damaged element set `Omega_d`, the local stiffness contribution is scaled as

```math
K_e(theta) = (1 - alpha) K_e^0,  e in Omega_d,
```

where `alpha` is the damage severity and `K_e^0` is the undamaged element stiffness. For each damage case, the first several modes are solved and aligned with the healthy modes to avoid arbitrary sign flips. The modal snapshot matrix is

```math
X = [phi_1(theta_1), ..., phi_m(theta_1), ..., phi_1(theta_N), ..., phi_m(theta_N)],
```

where `N` is the number of damage cases and `m` is the number of retained modes per case.

### 2.3 POD baseline

The conventional POD basis is obtained from the singular value decomposition

```math
X = U Sigma V^T.
```

For a target rank `r`, the POD basis is `U_r = U(:,1:r)`. The full-field projection reconstruction is

```math
X_hat = U_r U_r^T X.
```

POD is used as the main baseline because it is the standard data-driven basis for projection ROM. Its limitation in this study is also clear: the optimization criterion is response reconstruction, not damage localization.

### 2.4 Sparse-sensor reconstruction

In realistic SHM, only sparse sensor measurements are available. Let `S` be the sensor selection matrix and `y` the measured sparse response:

```math
y = S x + eta,
```

where `eta` is measurement noise. Given a basis `U_r`, the full-field modal vector is reconstructed as

```math
x_hat = U_r a_hat,
```

with Tikhonov-regularized least squares

```math
a_hat = arg min_a ||S U_r a - y||_2^2 + beta ||a||_2^2.
```

In the implemented MATLAB solver, `beta` is chosen adaptively as

```math
beta_r = max(alpha_beta tr((S U_r)^T (S U_r)) / r, beta_min),
```

with `alpha_beta = 1e-8` and `beta_min = 1e-10` in the default experiments. Noise is injected as `eta ~ N(0, sigma^2 I)` with `sigma = noiseLevel * max(std(S x), 1e-12)`. The same sparse reconstruction protocol is applied to POD and all DI-POD variants so that the comparison reflects basis quality rather than different inverse solvers. Appendix A later reports a sensitivity scan over `alpha_beta in {1e-9, 1e-8, 1e-7}`.

### 2.5 Damage indicator and soft localization

The damage indicator is based on modal strain energy. For each element, the modal strain energy is computed using the healthy stiffness distribution, and the damage indicator is defined from the normalized change between the healthy and reconstructed damaged modal energy distributions [12]. Let `DI_true` be the indicator computed from the high-fidelity damaged modes and `DI_hat` be the indicator computed from reconstructed modes. The DI error is

```math
e_DI = ||DI_true - DI_hat||_2 / (||DI_true||_2 + epsilon).
```

Peak-based localization uses the element with the maximum `DI_hat`, but this metric is discontinuous and can become unstable under noise. Therefore, a soft/centroid localization metric is also used. For nonnegative indicator values `d_i`, the normalized weights are

```math
p_i = d_i^q / sum_j d_j^q,
```

where `q` controls the sharpness of the soft localization. The default implementation uses `q = 4`, and Appendix A reports the sensitivity range `q in {2, 4, 6, 8}`. The predicted continuous damage center is

```math
c_hat = sum_i p_i c_i,
```

where `c_i` is the normalized element center. The soft localization error is `||c_hat - c_true||_2` for the plate and `|x_hat - x_true|` for the beam. In the plate results section, this quantity is reported with the more engineering-facing name predicted-center distance to the true damage center.

For the plate, the true damaged patch is first converted into an element mask `P_true` using the rectangular patch geometry and the helper routine `findPlatePatchElements`. The plate patch accuracy is then defined as

```math
A_patch,plate = (1 / N_case) sum_case I[arg max_i DI_hat,i in P_true,case].
```

That is, a hit is counted when the peak predicted damage indicator falls inside the true rectangular damage patch. In the revised plate evaluation, this is explicitly reported as the Top-1 patch hit rate. A second metric, the Top-3 patch hit rate, is also used:

```math
H_top3 = (1 / N_case) sum_case I[exists i in Top3(DI_hat) : i in P_true,case].
```

This metric is more forgiving than a strict peak-only hit and better matches the engineering question of whether the highest-risk predicted region overlaps the true patch. A third engineering-facing metric is the predicted-center neighborhood success rate. Let `B(P_true)` be the axis-aligned bounding box of the true damaged patch in normalized plate coordinates. The neighborhood is defined by expanding this box by one element spacing in `x` and `y`. A success is counted when the soft/centroid prediction `c_hat` falls inside that expanded neighborhood.

For the beam, a smoother DI-weighted local-mass proximity metric is used because strict element-level hit accuracy was too sparse and could produce all-zero scores:

```math
A_patch,beam = sum_i exp(-((x_i - x_true)/rho)^2) d_i / (sum_i d_i + epsilon).
```

Thus, the beam patch metric is only supporting evidence. For the plate, the principal engineering localization metrics are Top-1 patch hit rate, Top-3 patch hit rate, predicted-center distance, and predicted-center neighborhood success rate. The DI error is still retained as an auxiliary model-oriented metric because it is directly related to the objective optimized by DI-POD, but the localization discussion in Section 4 prioritizes the more intuitive hit-rate and distance measures.

### 2.6 Proposed task-oriented DI-POD basis-selection objective

The proposed DI-POD method changes the basis-selection criterion from reconstruction-oriented to SHM-task-oriented. The candidate basis dictionary contains:

1. response POD modes from `X`;
2. curvature-weighted POD modes computed with `I + lambda B^T B` for several `lambda` values;
3. damage-induced residual modes from `Phi_damaged - Phi_healthy`, orthogonalized against the response POD space.

For the beam, the curvature-weighted block uses `lambda in {0.03, 0.1, 0.3, 1, 3, 10, 30}`. For the plate, it uses `lambda in {0.03, 0.10, 0.30, 1.0, 3.0}`. With `r_max = 12`, these settings correspond to raw candidate dictionaries of size `108` for the beam and `84` for the plate before orthonormalization. Each damage-residual column is normalized to the mean Euclidean norm of the training response snapshots before the residual SVD block is appended.

The basis is then selected greedily. At each rank, one candidate vector is added and the candidate that minimizes the validation objective is retained. The final objective is normalized by the same-rank POD validation reference:

```math
J(U_r) =
w_DI * N(e_DI,full)
+ w_SoftLoc * N(e_soft,full)
+ w_Recon * N(e_recon,full)
+ w_Curv * N(e_curv,full)
+ wSparseDI * N(e_DI,sparse)
+ wSparseSoft * N(e_soft,sparse)
+ wSparsePatch * N(e_patch,sparse).
```

Here `N(a,b) = a / max(|b|, 1e-12)` denotes normalization by the corresponding same-rank POD metric. The sparse patch penalty is

```math
e_patch,sparse = 1 - A_patch,sparse.
```

This normalization is important because DI error, soft localization error, reconstruction error, and patch accuracy have different numerical scales. Without normalization, the largest-magnitude term can dominate the objective and obscure the role of the SHM task metrics. In code, the candidate matrix is orthonormalized by columnwise Gram-Schmidt with tolerance `1e-10`, and each trial augmented basis is re-orthonormalized with tolerance `1e-12`. The greedy search itself always continues to the fixed maximum rank `r_max = 12`; there is no early stopping inside the basis-construction loop. To avoid pathological candidates that severely degrade full-field response quality, a reconstruction barrier is added whenever `e_recon,full` exceeds `max(1.5 e_recon,POD(r), e_recon,POD(r) + 1e-3)`.

When `wSparsePatch = 0`, the objective defines the primary task-oriented DI-POD studied in this paper. When `wSparsePatch > 0`, it becomes a patch-augmented extension intended for two-dimensional plate localization.

For the plate, `wSparsePatch = 0.25` is examined as a representative extension value selected from a sensitivity scan over `0.00, 0.25, 0.50, 0.75, 1.00`. However, because the present results show that the patch term provides only a modest and non-uniform trade-off, the manuscript treats the `wSparsePatch = 0` task-oriented DI-POD as the primary proposed method and the patch-augmented version as a secondary plate-specific variant. The beam keeps the sparse-task objective but is not used to claim a significant isolated patch-term effect.

### 2.7 Validation-based automatic rank selection

The reduced rank is selected automatically for each method using the validation set. For each candidate rank `r`, sparse-sensor reconstruction is evaluated under the validation noise protocol. The rank score is

```math
J_rank =
wSparseDI * e_DI,sparse
+ wSparseSoft * e_soft,sparse
+ wSparsePatch * (1 - A_patch,sparse).
```

The rank with the smallest validation score is selected and then fixed for final test reporting. This avoids manually choosing a favorable rank for one method and makes the comparison closer to a journal-paper evaluation protocol.

### 2.8 Reproducible implementation details

Table A1 summarizes the implementation choices that are required for exact reproduction.

Table A1. Hyperparameters and implementation details used in the MATLAB implementation.

| Item | Beam setting | Plate setting | Implemented detail |
| --- | --- | --- | --- |
| Maximum greedy rank `r_max` | 12 | 12 | The greedy basis-construction loop always runs to `r_max`; the deployed rank is chosen later on validation. |
| Validation rank set | `5:12` | `6:12` | Automatic rank selection is carried out only on these candidate ranks. |
| Soft localization power `q` | 4 | 4 | Appendix A scans `q in {2, 4, 6, 8}` for the plate main method. |
| Tikhonov coefficient `alpha_beta` | `1e-8` | `1e-8` | Adaptive sparse reconstruction uses `beta_r = max(alpha_beta tr((S U_r)^T (S U_r))/r, beta_min)`. |
| Tikhonov floor `beta_min` | `1e-10` | `1e-10` | Prevents singular or near-singular sparse inverse systems. |
| Curvature `lambda` candidates | `0.03, 0.1, 0.3, 1, 3, 10, 30` | `0.03, 0.10, 0.30, 1.0, 3.0` | Used both for the curvature-weighted POD block and the dictionary-size sensitivity analysis. |
| Raw candidate dictionary size | 108 | 84 | Computed as response POD block + all curvature blocks + residual block at `r_max = 12`. |
| Dictionary orthogonalization | same | same | Columnwise Gram-Schmidt; tolerance `1e-10` for dictionary cleanup and `1e-12` for trial basis augmentation. |
| Residual snapshot scaling | same | same | Each nonzero residual column is rescaled to the mean `l2` norm of the training response snapshots before the residual SVD block is added. |
| Greedy stopping rule | same | same | No early stop; the basis is built until `r_max`, then the final rank is selected from the validation table. |
| Mode sign alignment | same | same | `alignModeSigns` flips each reconstructed mode so that its dot product with the paired reference mode is positive. |
| Beam patch metric | `rho = 0.15 L` | NA | DI-weighted Gaussian proximity around the true beam damage center. |
| Plate patch accuracy | NA | rectangular patch hit | A case is counted as correct when `argmax DI_hat` lies inside the true rectangular patch mask. |

Algorithm 1 lists the full training, rank-selection, and testing workflow.

```text
Algorithm 1  Task-oriented DI-POD with validation-based auto-rank
Input: train/validation/test snapshot sets, healthy modes Phi_H, feature operator B,
       sparse sensor matrix S, maximum rank r_max, rank set R_rank, weight vector w
Output: selected basis U_{r*}, validation-best rank r*, test metrics

1. Build response POD block U_resp from the training snapshot matrix X_train.
2. For each lambda in the prescribed curvature list:
      form W_lambda = I + lambda B^T B,
      compute a weighted POD block U_curv^(lambda).
3. Build residual snapshots Delta X = Phi_damaged - Phi_healthy,
      normalize each nonzero column to the mean norm of X_train,
      remove the projection onto U_resp, and extract the residual SVD block U_delta.
4. Form the raw candidate dictionary
      D = [U_resp, U_curv^(lambda_1), ..., U_curv^(lambda_m), U_delta],
      then orthonormalize D by Gram-Schmidt.
5. For k = 1, 2, ..., r_max:
      5.1 Compute the same-rank POD validation reference metrics.
      5.2 If k is inside the initial response-POD range, set U_k = U_resp(:, 1:k).
      5.3 Otherwise, test each remaining candidate vector:
            - augment the current basis and re-orthonormalize;
            - evaluate full-field and sparse-sensor validation metrics;
            - normalize each metric by the same-rank POD reference;
            - compute the task-oriented objective J(U_k);
            - add a reconstruction barrier if full-field reconstruction degrades too much.
      5.4 Keep the candidate that minimizes the validation objective and remove it from D.
6. For each candidate rank r in R_rank:
      evaluate the sparse validation rank score
      J_rank = wSparseDI e_DI,sparse + wSparseSoft e_soft,sparse + wSparsePatch (1 - A_patch,sparse).
7. Select r* = arg min_r J_rank.
8. On the test set, reconstruct sparse snapshots by Tikhonov least squares with adaptive beta_r,
      align mode signs, compute DI / soft-location / patch metrics, and report mean +- std.
```

## 3. Numerical Examples

### 3.1 Cantilever beam

The first example is an Euler-Bernoulli cantilever beam. The model parameters are:

- length `L = 1.0 m`;
- width `b = 0.02 m`;
- height `h = 0.005 m`;
- Young's modulus `E = 70 GPa`;
- density `rho = 2700 kg/m^3`;
- 60 beam elements;
- first 6 modes per case.

Damage is modeled as a local stiffness reduction at selected beam elements. The train, validation, and test locations are separated to test interpolation and extrapolation:

- training locations: `x/L = 0.15, 0.35, 0.55`;
- validation location: `x/L = 0.75`;
- test locations: `x/L = 0.25, 0.45, 0.65, 0.85`;
- training and validation severities: `5%, 10%, 20%, 30%`;
- test severities: `1%, 3%, 7%, 15%, 25%`.

Sparse sensing uses five displacement sensors located at `x/L = 0.15, 0.35, 0.55, 0.75, 0.95`. The main beam reporting condition is 3% additive measurement noise with 20 random repeats.

### 3.2 Rectangular plate

The second example is a two-dimensional rectangular plate modeled with Mindlin plate elements. The parameters are:

- length `Lx = 0.60 m`;
- width `Ly = 0.40 m`;
- thickness `h = 0.006 m`;
- Young's modulus `E = 70 GPa`;
- density `rho = 2700 kg/m^3`;
- mesh `18 x 12` elements;
- first 6 modes per case.

Damage is represented by a rectangular stiffness-reduction patch. The dataset uses:

- damage centers in `x/Lx = 0.30, 0.45, 0.60, 0.75`;
- damage centers in `y/Ly = 0.25, 0.50, 0.75`;
- severities `5%, 10%, 20%, 30%`;
- patch size `0.18 Lx x 0.18 Ly`.

The train/validation/test split follows a checkerboard-like spatial split and yields `18 / 9 / 21` damage cases. The test set includes unseen positions and 5% weak-damage cases to make the problem more demanding. For each plate case, the true rectangular patch is converted into an element mask through `findPlatePatchElements`, and this mask is then used in the patch-accuracy definition of Section 2.5. Sparse sensors are placed as plate deflection sensors. The main plate condition uses the S9 layout with sensors at normalized coordinates `(0.20,0.20)`, `(0.50,0.20)`, `(0.80,0.20)`, `(0.20,0.50)`, `(0.50,0.50)`, `(0.80,0.50)`, `(0.20,0.80)`, `(0.50,0.80)`, and `(0.80,0.80)`. Sensor/noise robustness tests use S4, S9, and S16 layouts under 1%, 3%, and 5% noise.

As a higher-value structural extension beyond the uniform plate, a supplementary cross-stiffened panel benchmark is also generated from the same Mindlin formulation, damage grid, and sparse-sensor protocol. The base panel adds one longitudinal stiffener band over `0.42 <= y/Ly <= 0.58`, two transverse stiffener bands over `0.28 <= x/Lx <= 0.39` and `0.61 <= x/Lx <= 0.72`, and locally increased thickness scales of `1.65`, `1.80`, and `2.10` at the stiffener intersections. The same checkerboard train/validation/test split and S9 final reporting condition are reused so that the cross-stiffened results act as a harder structural-transfer benchmark rather than as a different data protocol.

To move beyond ideal additive white-noise tests, an additional plate uncertainty protocol is used. The ROM bases and validation-selected ranks are kept fixed at their nominal values, while the test snapshots are regenerated under perturbed FE, sensing, and modal-identification settings: `E = 0.95 E0`, `E = 1.05 E0`, `h = 0.95 h0`, `h = 1.05 h0`, a smooth x-direction stiffness gradient with amplitude `0.20`, a `20%` stiffness reduction in the element column adjacent to the clamped edge, random loss of one sensor from the S9 layout, a `+20%` gain bias on one randomly selected S9 sensor, spatially correlated modal-shape identification error, adjacent-mode mismatch induced by frequency perturbation, one missing identified mode, and a joint sensor-location bias `(+/-5%)` with one-sensor gain `+20%`. A final composite OMA-like chain combines the correlated modal-shape contamination, adjacent-mode swap stress, one missing mode, and the joint sensor bias/gain perturbation in a single repeat-level test. The global `E` and `h` perturbations are retained only as weak sanity checks, whereas the nonuniform stiffness field, boundary mismatch, and OMA-like identification/sensor anomalies are the intended SHM-relevant stressors. All uncertainty cases are evaluated at 3% measurement noise and 20 repeats using shared random seeds across methods and scenarios.

### 3.3 Compared methods and metrics

Six methods are compared in the main beam benchmark and in the default plate screen:

1. POD;
2. Curv-POD, which augments POD through curvature-weighted snapshots but does not use task-oriented greedy basis selection;
3. Sensor-library recon + MSE, a direct SHM baseline that matches sparse modal signatures to a training library and then performs damage localization without an explicit reduced basis;
4. DI-POD sparse-recon;
5. task-oriented DI-POD (`wSparsePatch = 0`);
6. task-oriented DI-POD + patch term (`wSparsePatch = 0.25`) for the plate-oriented extension.

For the plate-only external benchmark extension in Appendix B, a seventh method is added: `Sensor-library direct DI`, which uses the same sparse-signature library but predicts the damage-indicator field directly instead of first reconstructing full-field modal snapshots.

The six-method comparison is retained in the main beam benchmark, while Appendix B collects the broader plate external-baseline screen. The main-text plate results then zoom in on the four ROM-family methods plus the strongest direct-SHM comparator, because Curv-POD is a POD enhancement and the sensor-library methods are memory-based direct SHM baselines rather than projection-ROM methods.

The main metrics are:

- for the beam, sparse-sensor DI error, soft localization error, and DI-weighted patch-proximity score;
- for the plate main text, Top-3 patch hit rate, predicted-center distance to the true damage center, and predicted-center neighborhood success rate;
- sparse reconstruction error, lower is better;
- validation-selected rank.

Auxiliary plate metrics including DI error, soft localization error, peak-hit patch accuracy, and strict Top-1 hit rate are retained only in Appendix B or in the archived result files. DI error is especially useful because it is directly connected to the DI-POD objective, but it is not the primary engineering interpretation metric in the revised plate narrative. The auxiliary external-baseline screen in Appendix B1 is reported over 50 paired noisy repeats and analyzed by exact paired sign tests and Cohen's `d_z`, whereas the regenerated uncertainty screen in Appendix B2 follows the 20-repeat shared-seed protocol used for the perturbed FE/OMA test cases. The main-text plate engineering table and the broader sensor-density robustness figures are also reported over 20 repeats with shared seeds, because their role is comparative interpretation rather than primary hypothesis testing.

The repeat protocol should be interpreted carefully. The `50` noisy repeats are not `50` independent physical specimens or `50` independently manufactured structures; they are `50` Monte Carlo noise realizations applied to the same fixed train/validation/test split, with the same repeat seeds shared across methods so that each comparison is paired repeat-by-repeat. Accordingly, the exact sign tests quantify whether one method is directionally better than another under the chosen synthetic noise model and fixed case set, not whether a population-level effect has been established over independent experimental articles. Very small `p` values can therefore arise from highly consistent paired differences even when the absolute engineering gain is modest. For that reason, the manuscript interprets statistical evidence only together with mean deltas, Cohen's `d_z`, and the engineering-facing metric magnitudes.

## 4. Results and Discussion

### 4.1 Main beam comparison and auxiliary plate screening

To keep the plate narrative on a single engineering-facing metric family, Table 1 now reports only the beam six-method benchmark. The broader plate external-baseline screen is moved to Appendix Table B1, where DI error and peak-hit patch accuracy are retained as auxiliary, objective-linked indicators for external-baseline interpretation.

Table 1. Main beam results using validation-selected ranks.

| Case | Sensor | Noise (%) | Method | Rank | DI error | Soft loc. error | Patch metric | Recon. error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1D beam | S5 | 3 | POD | 10 | 1.5324 +/- 0.0069 | 0.1964 +/- 0.0038 | 0.2764 +/- 0.0017 | 0.7246 +/- 0.0000 |
| 1D beam | S5 | 3 | Curv-POD | 11 | 1.4621 +/- 0.0032 | 0.1960 +/- 0.0013 | 0.2895 +/- 0.0022 | 0.6940 +/- 0.0001 |
| 1D beam | S5 | 3 | Sensor-library recon + MSE | 0 | 1.2841 +/- 0.0332 | 0.3443 +/- 0.0391 | 0.2053 +/- 0.0421 | 0.0128 +/- 0.0011 |
| 1D beam | S5 | 3 | DI-POD sparse-recon | 7 | 1.3801 +/- 0.0000 | 0.1958 +/- 0.0000 | 0.2902 +/- 0.0000 | 0.7064 +/- 0.0000 |
| 1D beam | S5 | 3 | Task-oriented DI-POD | 7 | 1.3674 +/- 0.0000 | 0.1958 +/- 0.0000 | 0.3044 +/- 0.0000 | 0.7475 +/- 0.0000 |
| 1D beam | S5 | 3 | Task-oriented DI-POD + patch term | 7 | 1.3674 +/- 0.0000 | 0.1958 +/- 0.0000 | 0.3044 +/- 0.0000 | 0.7475 +/- 0.0000 |
In Table 1, the beam patch metric is the patch-proximity score.

For the beam, the first question is the internal ROM-family comparison. Curv-POD improves over POD, confirming that a non-task ROM enhancement already helps, but the task-oriented DI-POD still gives the lowest validation score among the rank-based ROM methods and the highest beam patch metric (`0.3044`). The paired 50-repeat sign test sharpens this internal comparison: relative to POD, the task-oriented DI-POD significantly reduces beam DI error (`Delta = -0.1650`, `p < 1e-14`, `d_z = -23.85`) and significantly increases patch proximity (`Delta = 0.0280`, `p < 1e-14`, `d_z = 16.63`), while the soft-location difference is not significant (`Delta = -5.64e-4`, `p = 0.322`, `d_z = -0.15`). Here, the very small `p` values should be read as repeat-consistent directional evidence under paired shared-seed noise realizations rather than as a surrogate for `50` independent beam experiments. Because the beam patch-augmented variant is exactly identical to the no-patch variant, the same POD-versus-final statistics apply there as well.

The second beam question is the external comparison. The direct sensor-library baseline achieves the smallest DI error and reconstruction error because it retrieves whole modal cases from the training dictionary, but its soft localization error rises to `0.3443`, showing that direct sparse-signature matching is not automatically the best balanced localization strategy in the beam setting. Accordingly, the beam evidence supports a task-oriented localization gain inside the ROM family rather than uniform dominance on every metric.

For the plate, the auxiliary external-baseline screen is retained in Appendix Table B1 rather than the main text. That appendix table still serves two purposes. First, inside the projection-ROM family it confirms that Curv-POD remains nearly indistinguishable from POD and that the task-oriented DI-POD improves auxiliary patch accuracy and reconstruction relative to POD while changing the DI-error and soft-localization trade-off. Second, against the external baselines it now makes the remaining gap sharper: the older `Sensor-library recon + MSE` baseline still gives the strongest reconstruction-based patch accuracy, but the new `Sensor-library direct DI` baseline further reduces auxiliary DI error to `0.9583` and soft localization error to `0.2542`, becoming the strongest overall external comparator under S9 and 3% noise. The appendix screen is therefore important for completeness, but it is not used as the main plate results table because DI error greater than one and single-peak patch accuracy are less direct engineering inspection metrics than the center-distance and Top-3 measures emphasized below.

The rank-selection curves are shown in Fig. 1. The figure focuses on the ROM-family variants used in the detailed ablation, because the sensor-library baselines have no rank axis and Curv-POD introduces an additional lambda scan. The figure still demonstrates that the reported ROM comparison is not based on a manually fixed rank, and it explains why the no-patch task-oriented basis remains the primary sparse-task variant: among the plate sparse-task candidates, it gives the lowest validation score (`1.5238`) before the held-out 50-repeat significance analysis is applied.

![Fig. 1. Validation rank selection for the ROM-family plate methods.](../rectangular_plate_matlab/results/plate_final_robustness/paper_rank_selection_final_methods.png)

### 4.2 Main plate engineering-facing localization metrics under the S9 condition

The main plate table is intentionally narrower than Appendix Table B1. Instead of repeating the full auxiliary DI-based metric family, Table 2 reports only the engineering-facing indicators that most directly support localization under sparse sensing: Top-3 hit rate, predicted-center distance, center-in-neighborhood success, and reconstruction error. The table keeps the ROM-family methods together but also includes the strongest direct-SHM library comparator so that the contribution boundary stays visible in the main text.

Table 2. Plate engineering-facing localization metrics under S9 sensors and 3% noise.

| Method | Rank | Top-3 hit | Center distance | Neighborhood success | Recon. error |
| --- | --- | --- | --- | --- | --- |
| POD | 7 | 0.1429 +/- 0.0691 | 0.3166 +/- 0.0213 | 0.1143 +/- 0.0606 | 0.0390 +/- 0.0012 |
| DI-POD sparse-recon | 9 | 0.1357 +/- 0.0495 | 0.3690 +/- 0.0242 | 0.0976 +/- 0.0523 | 0.1209 +/- 0.0049 |
| Task-oriented DI-POD | 9 | 0.2262 +/- 0.0801 | 0.3017 +/- 0.0166 | 0.1262 +/- 0.0713 | 0.0805 +/- 0.0043 |
| Task-oriented DI-POD + patch term | 9 | 0.2262 +/- 0.0801 | 0.3017 +/- 0.0166 | 0.1262 +/- 0.0713 | 0.0805 +/- 0.0043 |
| Sensor-library direct DI | 0 | 0.2452 +/- 0.0696 | 0.2553 +/- 0.0266 | 0.1357 +/- 0.0678 | 0.0113 +/- 0.0003 |

Under this unified engineering metric set, the internal ROM-family effect becomes more concrete. POD keeps the smallest reconstruction error (`0.0390`) among the ROM-family methods, but its localization balance is weaker: its Top-3 hit rate is only `0.1429`, its predicted-center distance is larger than the task-oriented DI-POD (`0.3166` versus `0.3017`), and its neighborhood success rate is lower (`0.1143` versus `0.1262`). The reconstruction-oriented DI-POD sparse-recon does not recover this trade-off, because it performs worst on center distance (`0.3690`) and also remains below the task-oriented variant on both Top-3 hit rate and neighborhood success. Within the projection-ROM family, the task-oriented basis therefore gives the strongest overall localization balance across the three main engineering indicators even though POD still minimizes reconstruction error.

The external benchmark boundary is now also explicit in the same table. The `Sensor-library direct DI` baseline, validated over `k in {1, 3, 5}` and selecting `k = 5`, attains the best overall engineering metrics under the S9, 3% final-robustness protocol: Top-3 hit rate `0.2452`, center distance `0.2553`, neighborhood success `0.1357`, and reconstruction error `0.0113`. Relative to the task-oriented DI-POD, the margin is modest but consistent on the localization indicators (`0.2452` versus `0.2262` for Top-3 hit rate and `0.1357` versus `0.1262` for neighborhood success), and clearer on center distance (`0.2553` versus `0.3017`) and reconstruction error (`0.0113` versus `0.0805`). Appendix Table B1 shows the same boundary on the auxiliary objective-level metrics, where the direct-DI library also attains the lowest DI error and soft localization error among the external baselines. The patch-augmented variant is numerically identical to the no-patch variant under the deployed rank-9 setting, so in the present final workflow the patch term does not change the engineering localization result.

This engineering-facing view should therefore be read in two layers. Inside the projection-ROM family, task-aware basis design meaningfully improves localization balance. Against the strongest direct-SHM benchmark, however, the contribution boundary remains: task-aware training makes the reduced basis better aligned with sparse-sensor localization, but it does not yet surpass the best memory-based SHM alternative on the S9 plate condition.

Fig. 2 shows the full case-wise predicted-center distance distributions, and Fig. 3 gives a representative same-case DI-field comparison. The CDF and boxplot confirm that the task-oriented DI-POD shifts the distance distribution leftward relative to POD and sparse-recon. The representative case in Fig. 3 is an unseen weak-damage case at `x/Lx = 0.60`, `y/Ly = 0.75`, severity `5%`, under one noisy repeat automatically selected for being discriminative. In that case, both POD and sparse-recon place dominant peaks away from the true patch, whereas the task-oriented DI-POD places one of its dominant peaks inside the true damaged region.

![Fig. 2. Case-wise predicted-center distance CDF and boxplot under S9 and 3% noise.](../rectangular_plate_matlab/results/plate_final_robustness/paper_center_distance_cdf_boxplot.png)

![Fig. 3. Case-wise DI-field comparison for a representative unseen weak-damage plate case.](../rectangular_plate_matlab/results/plate_final_robustness/paper_plate_casewise_method_comparison.png)

### 4.3 Plate sensor and noise robustness of the shortlisted ROM methods

After the engineering reinterpretation of the S9 main condition, the broader robustness study is again restricted to the four ROM-family methods. Table 3 reports the sparser S4 and denser S16 layouts at 3% noise using the revised localization metrics, while Fig. 4 shows the full S4/S9/S16 and 1%/3%/5% trends.

Table 3. Plate robustness at 3% noise under different sensor densities using the unified engineering-facing metric set.

| Sensor | Method | Rank | Top-3 hit | Center distance | Neighborhood success | Recon. error |
| --- | --- | --- | --- | --- | --- | --- |
| S4 | POD | 7 | 0.0048 +/- 0.0147 | 0.2307 +/- 0.0041 | 0.1929 +/- 0.0106 | 0.7767 +/- 0.0001 |
| S4 | DI-POD sparse-recon | 9 | 0.0952 +/- 0.0000 | 0.4062 +/- 0.0075 | 0.0548 +/- 0.0233 | 0.8430 +/- 0.0000 |
| S4 | Task-oriented DI-POD | 9 | 0.1714 +/- 0.0285 | 0.2932 +/- 0.0054 | 0.0524 +/- 0.0461 | 0.8166 +/- 0.0001 |
| S4 | Task-oriented DI-POD + patch term | 9 | 0.1762 +/- 0.0382 | 0.2911 +/- 0.0046 | 0.0810 +/- 0.0515 | 0.8167 +/- 0.0001 |
| S16 | POD | 7 | 0.1548 +/- 0.0575 | 0.2884 +/- 0.0261 | 0.1524 +/- 0.0826 | 0.0300 +/- 0.0012 |
| S16 | DI-POD sparse-recon | 9 | 0.1524 +/- 0.0503 | 0.2889 +/- 0.0209 | 0.1500 +/- 0.0623 | 0.0585 +/- 0.0036 |
| S16 | Task-oriented DI-POD | 9 | 0.2167 +/- 0.0523 | 0.3067 +/- 0.0277 | 0.1024 +/- 0.0623 | 0.0400 +/- 0.0013 |
| S16 | Task-oriented DI-POD + patch term | 9 | 0.2095 +/- 0.0731 | 0.3141 +/- 0.0191 | 0.0952 +/- 0.0489 | 0.0398 +/- 0.0015 |

These robustness results again show why one plate metric is not enough. Under S4, POD has the smallest center distance and the highest neighborhood success, but its Top-3 hit rate is almost zero (`0.0048`), indicating that its DI maps are too diffuse to place the most suspicious region inside the true patch. The task-oriented DI-POD substantially improves Top-3 hit rate under this harsh sensor scarcity while also keeping the center distance far below sparse-recon (`0.2932` versus `0.4062`). Under S16, the task-oriented DI-POD again gives the highest Top-3 hit rate (`0.2167`), but POD retains a slight advantage in center distance and neighborhood success. The patch-augmented variant remains a mild trade-off rather than a decisive improvement.

![Fig. 4. Sensor/noise robustness over S4, S9, S16 and 1%, 3%, 5% noise using the main engineering metrics, with auxiliary Top-1 panels shown for completeness.](../rectangular_plate_matlab/results/plate_final_robustness/paper_noise_sensor_robustness_mean_std.png)

### 4.4 Plate model-mismatch and sensor-anomaly robustness

To keep the main-text plate indicators consistent, the detailed uncertainty screen based on auxiliary DI error, soft localization error, and single-peak patch accuracy is moved to Appendix Tables B2a-B2b. The present section therefore keeps only the interpretation and leaves the full auxiliary values in Appendix Tables B2a-B2b and in the archived plate uncertainty-robustness results directory. Relative to the earlier draft, the former catch-all modal-identification perturbation has been decomposed into five OMA-like scenarios: spatially correlated modal-shape error, adjacent-mode mismatch, one missing identified mode, joint sensor-location bias with gain bias, and a composite chain that combines all of these effects.

Uniform Young's modulus perturbation is nearly indistinguishable from the nominal case. This is not a coding artifact: in a linear undamped eigenproblem, uniformly scaling the stiffness matrix changes eigenfrequencies but leaves mode shapes essentially unchanged after normalization. Since the present SHM workflow uses mode shapes and modal-strain-energy redistribution rather than frequency shifts, uniform `E` perturbation is a weak robustness stressor. The thickness perturbation is also weak in this simplified plate setting because it acts almost globally and does not strongly alter the normalized modal-shape patterns. These two global checks are therefore kept only as sanity checks and are not treated as substantive evidence of deployment robustness.

The nonuniform stiffness-gradient, boundary-mismatch, and sensor-anomaly cases are more informative. In Appendix Table B2a, the x-gradient stress case raises reconstruction error for all ROM methods, but the task-oriented DI-POD keeps auxiliary patch accuracy at `0.1048`, compared with `0.0548` for POD and `0.0714` for sparse-reconstruction DI-POD, while maintaining a soft-location error (`0.2926`) essentially tied with POD (`0.2910`) and well below sparse-reconstruction DI-POD (`0.3693`). The local boundary-mismatch case is similarly favorable to the task-oriented basis: POD soft-location error rises to `0.3507`, whereas the task-oriented DI-POD remains at `0.3008` and preserves the highest auxiliary patch accuracy (`0.1000`). The simpler sensor-dropout and one-sensor gain cases reveal a narrower claim. In both anomaly cases the task-oriented DI-POD still preserves the highest auxiliary patch accuracy (`0.1048` under dropout and `0.1000` under gain bias), but POD retains lower reconstruction error and slightly smaller soft-location error.

The decomposed OMA-like identification cases in Appendix Table B2b make that boundary much clearer than the old generic perturbation label. Under spatially correlated modal-shape error, the task-oriented DI-POD preserves the highest auxiliary patch accuracy (`0.1333` versus `0.0952` for POD and `0.0429` for sparse-reconstruction DI-POD) and keeps soft localization (`0.2611`) much closer to POD (`0.2433`) than to sparse-reconstruction DI-POD (`0.4006`), even though reconstruction errors rise sharply for all ROM methods. The adjacent-mode mismatch case is intentionally mild: a single near-neighbor order swap leaves all three methods close to their nominal behavior, so it is not the dominant failure mode in the present workflow. The missing-mode case is much harsher and more diagnostic. There, the task-oriented DI-POD increases auxiliary patch accuracy to `0.1476`, compared with `0.0333` for POD and `0.0643` for sparse-reconstruction DI-POD, while also reducing soft localization error to `0.2526` from `0.2946` and `0.3831`.

The joint sensor-location-bias and gain-bias case is the more realistic deployment stressor than gain bias alone. In that joint case, the task-oriented DI-POD again keeps the highest patch accuracy (`0.0976` versus `0.0405` for POD and `0.0619` for sparse-reconstruction DI-POD) and also attains the smallest soft localization error (`0.2987`). The final composite OMA-like chain is the strictest stress test. It still leaves the task-oriented DI-POD with the highest patch accuracy (`0.0786` versus `0.0333` for POD and `0.0643` for sparse-reconstruction DI-POD) and the lowest DI error (`1.0944`), but it also exposes the limit of the current claim: POD now retains the smallest soft-location error (`0.2539`), and the task-oriented DI-POD incurs the largest reconstruction error (`4.0211`). The uncertainty evidence therefore supports a robustness trade-off that is strongest for local patch-hit preservation and for several OMA-like identification degradations, not a universal guarantee under arbitrary environmental, sensing, or modal-identification variability.

![Fig. 5. Auxiliary plate model-mismatch, sensor-anomaly, and decomposed OMA-like identification robustness trends.](../rectangular_plate_matlab/results/plate_uncertainty_robustness/plate_uncertainty_robustness_mean_std.png)

### 4.5 Cross-stiffened panel extension benchmark

To strengthen the uniform-plate evidence with a more engineering-like structure, the same sparse-sensor workflow was repeated on the supplementary cross-stiffened panel introduced in Section 3.2. The benchmark keeps the S9 layout, 3% measurement noise, 20 shared-seed repeats, the same checkerboard split logic, and the same validation-based rank-selection protocol, so the only intended difference is the structural geometry encoded through the element-wise thickness map.

Table 4. Cross-stiffened panel extension benchmark under S9 sensors and 3% noise.

| Method | Rank | Top-3 hit | Center distance | Neighborhood success | Recon. error |
| --- | --- | --- | --- | --- | --- |
| POD | 12 | 0.0833 +/- 0.0262 | 0.2640 +/- 0.0261 | 0.1310 +/- 0.0532 | 0.6281 +/- 0.0107 |
| DI-POD sparse-recon | 7 | 0.1190 +/- 0.0608 | 0.3987 +/- 0.0246 | 0.0905 +/- 0.0616 | 0.0407 +/- 0.0011 |
| Task-oriented DI-POD | 11 | 0.1357 +/- 0.0471 | 0.3275 +/- 0.0028 | 0.0952 +/- 0.0000 | 0.3225 +/- 0.0019 |
| Task-oriented DI-POD + patch term | 10 | 0.1643 +/- 0.0422 | 0.3520 +/- 0.0205 | 0.0929 +/- 0.0608 | 0.1576 +/- 0.0053 |
| Sensor-library direct DI | 0 | 0.1976 +/- 0.0968 | 0.2509 +/- 0.0183 | 0.1500 +/- 0.0864 | 0.0108 +/- 0.0003 |

This harder benchmark does not produce a second clean victory table for the proposed ROM, which is precisely why it is informative. Relative to POD, the task-oriented variants still raise the Top-3 hit rate from `0.0833` to `0.1357`-`0.1643`, and both remain clearly better than sparse-reconstruction DI-POD on center distance (`0.3275`/`0.3520` versus `0.3987`). However, POD now retains the smallest center distance among the ROM-family methods (`0.2640`) and also slightly higher neighborhood success than the task-oriented variants. In other words, the candidate-region hit-rate gain transfers more clearly than the full center-distance balance. The direct `Sensor-library direct DI` baseline again remains strongest overall. The value of the cross-stiffened benchmark is therefore not that it creates another uniformly favorable table, but that it shows the task-aware basis still helps on a more structured panel while also revealing where the transfer is incomplete.

### 4.6 Computational cost and online deployment implication

Because a reviewer can reasonably ask why projection ROM is still useful when direct sensor-library baselines are competitive, an additional representative computational benchmark was carried out for the plate main setting. The benchmark uses the same S9 layout and 3% noise as the main plate comparison, the same validation-selected deployed configurations, and one representative unseen weak-damage test case. All timings were measured in MATLAB R2025b on an AMD Ryzen 7 5800H CPU.

Table 5. Representative computational benchmark for the plate main setting.

| Method | Selected size | Offline cost (s) | Online single-case time (ms) | Speed-up vs full-order | State footprint (MB) |
| --- | --- | --- | --- | --- | --- |
| Full-order FE | -- | -- | 136.56 | 1.00 x | 20.927 |
| POD | `r = 12` | 9.90 | 6.52 | 20.94 x | 0.068 |
| Task-oriented DI-POD | `r = 9` | 612.16 | 6.14 | 22.22 x | 0.051 |
| Sensor-library recon + MSE | `k = 1` | 3.54 | 5.96 | 22.90 x | 0.619 |

The benchmark clarifies the role of ROM in this study. Relative to direct full-order FE recomputation, all three reduced/data-driven surrogates cut the representative online diagnosis cost by about one order of magnitude, more precisely by `20.9x` to `22.9x`. Therefore, the claim that ROM can accelerate repeated SHM-oriented evaluation is now supported quantitatively rather than only conceptually.

The same table also shows that the task-oriented DI-POD should not be oversold as the universally cheapest method. Its greedy sparse-task training stage is substantially more expensive offline than POD or the sensor-library reconstruction baseline (`612.16 s` versus `9.90 s` and `3.54 s`). However, once trained, its deployed online cost (`6.14 ms`) is essentially the same order as POD and the direct sensor library while its retained-basis representation is much more compact than the dictionary baseline (`0.051 MB` versus `0.619 MB`). This means the value of the proposed ROM is not that it beats every alternative on every computational axis; it is that it provides a physics-based reduced representation with about `22x` online speed-up over direct FE and a state representation that remains much smaller than a memory-based lookup library.

For deployment interpretation, the footprint column reports the dominant method-specific state representation rather than all shared MATLAB/runtime overhead. This is why the full-order entry is dominated by FE operators, the POD and task-oriented DI-POD entries are dominated by retained basis vectors, and the sensor-library entry is dominated by the stored training dictionary.

### 4.7 Ablation study and patch-weight sensitivity

The full ablation numbers are moved to Appendix Table B3 so that the main text does not reintroduce the auxiliary DI-based plate metric family. The interpretation, however, is unchanged: the sparse-task objective is better supported than the patch term, and the patch extension should remain exploratory.

For the beam, Appendix Table B3 shows that the no-patch and patch-augmented variants are exactly identical on all 50 paired repeats; the exact sign test therefore gives `p = 1.0` and `d_z = 0` for DI error, soft localization, patch proximity, and reconstruction error. This confirms that the beam should not be used as evidence for the patch term.

For the plate, the task-oriented DI-POD without the patch term again has the lowest validation score (`1.5238`) among the sparse-task variants. Appendix Table B3 shows that adding `wSparsePatch = 0.25` does not yield a statistically supported localization gain over the no-patch variant. Auxiliary patch accuracy changes only from `0.1067` to `0.1152` (`Delta = 0.0086`, `p = 0.636`, `d_z = 0.10`), and the auxiliary DI error increase from `1.1630` to `1.1778` remains marginal but not significant at the 0.05 level (`Delta = 0.0147`, `p = 0.0649`, `d_z = 0.36`). In contrast, the auxiliary soft localization error worsens significantly from `0.3025` to `0.3290` (`Delta = 0.0266`, `p = 1.16e-6`, `d_z = 1.10`). Here again, the `p` values describe repeat-consistent directional behavior under the fixed shared-seed Monte Carlo protocol, so the practical interpretation should follow the metric deltas and localization trade-off rather than significance labels alone. The only clearly favorable change is a lower reconstruction error, which is not the primary SHM target of this ablation. The earlier patch-weight scan in Fig. 7 is therefore best interpreted as a sensitivity study, not as evidence that the patch term should become the final method.

![Fig. 7. Plate wSparsePatch sensitivity.](../rectangular_plate_matlab/results/plate_sparse_task_objective/wpatch_sensitivity_auto_rank.png)

### 4.8 Discussion of novelty relative to existing literature

The proposed method is positioned between projection ROM, sparse sensing, and vibration-based SHM, but the recent literature around these three themes has become more differentiated than a generic POD-versus-ML contrast. A first active strand is deployment-oriented SHM benchmarking and data conditioning: Buckley et al. compared feature extraction and feature-selection pipelines on benchmark bridge datasets [17], Pan et al. studied transfer learning for anomaly detection in bridge monitoring data [18], and recent sensor-focused works treat faulty channels, sensor failures, and removable-sensor uncertainty as part of the monitoring problem itself [22-24]. A second strand is digital-twin and surrogate-model acceleration: recent studies use reduced-order, multi-fidelity, or Bayesian-enhanced FE surrogates to generate training data, synchronize physical and virtual states, or improve condition monitoring robustness [19-21,25-27]. A third strand remains the broader classical vibration-based SHM literature, including sparse sensing, model-based damage indicators, and modal strain energy [7,12,15,16].

Relative to those strands, the present contribution is deliberately narrower. It is not a full digital-twin platform, not a sensor-fault detector, and not a new black-box direct classifier. It also does not claim to supersede the strongest direct memory-based SHM baselines. Instead, it addresses a specific unresolved question inside projection-based SHM: how to choose a reduced basis so that sparse-sensor reconstruction preserves damage-indicator and localization information rather than displacement energy alone.

This distinction matters because existing ROM-assisted SHM studies typically use the reduced or surrogate model to reduce the cost of dataset generation, Bayesian inference, or virtual-physical updating [19-21,25,27], whereas the basis itself is still not selected by a localization-oriented sparse-sensor objective. Conversely, recent benchmark, anomaly-detection, and sensor-reliability studies expose the importance of robust features and deployment realism [17,18,22-24] but do not modify the projection subspace. The present method contributes at precisely this interface: it redefines basis selection as a task-aware localization problem within a projection-ROM workflow. The results also make the contribution boundary explicit: task-aware basis design improves the projection-ROM family, but a dense memory-based SHM library can still remain competitive in the plate setting.

### 4.9 Limitations

Several limitations should be stated clearly.

First, the present study is numerical. The FE model, damage locations, and damage severities are controlled. The added uncertainty tests cover uniform material/thickness perturbations, a boundary-adjacent stiffness mismatch, and a sensor-dropout anomaly, but they still do not replace real environmental variability, operational variability, nonlinear damage, sensor calibration drift, or measured experimental data. Experimental validation is required before making practical deployment claims.

Second, the plate patch improvement is not stable under the unified external-baseline reevaluation. The current evidence supports the sparse-task objective more strongly than the patch term, so the patch extension should be presented cautiously.

Third, the direct sensor-library baselines are highly competitive in the plate case, and the `Sensor-library direct DI` benchmark is currently the strongest overall external comparator on the S9 condition. This means the present method does not yet dominate all non-parametric SHM baselines and that future work should compare memory-based, dictionary-based, and projection-based strategies more systematically.

Fourth, the current sparse reconstruction uses a regularized least-squares estimator with fixed sparse sensor layouts. Future work should combine the proposed task-aware basis with optimized sensor placement, Bayesian updating, sensor-fault diagnosis, or uncertainty-aware digital twin inference.

Fifth, the damage cases are single-damage scenarios. Multiple simultaneous damages and nonlinear damage evolution remain open problems.

## 5. Conclusions

This paper proposed a task-oriented DI-POD method for sparse-sensor structural damage localization. The reduced basis is selected by a validation-based objective that penalizes sparse-sensor damage-indicator and localization errors rather than full-field reconstruction error alone.

Across the beam and plate studies, the main evidence is internal to the projection-ROM family. In the beam case, the task-oriented basis reduced DI error and improved the beam patch-proximity metric relative to POD. In the plate case under the S9, 3% noise condition, the task-oriented DI-POD improved Top-3 hit rate, center distance, and neighborhood success relative to POD and DI-POD sparse-recon, while the optional patch term produced no stable additional gain at the deployed rank. The supplementary cross-stiffened panel benchmark provided a harder transfer check: the task-oriented basis still improved Top-3 hit over POD, but the POD center-distance advantage reappeared, which further narrows the transferable claim. The plate computational benchmark also showed the practical ROM benefit: the deployed task-oriented basis reduced single-case online diagnosis time from `136.56 ms` for direct full-order recomputation to `6.14 ms` while using a `0.051 MB` retained-basis representation.

The added stress tests further clarified the robustness boundary of the present workflow. Uniform `E` and `h` perturbations were weak checks for this mode-shape-based setting, whereas nonuniform stiffness mismatch and sensor anomalies were more discriminating. Under these harder cases, the task-oriented basis remained competitive within the ROM family, but the strongest external comparator, `Sensor-library direct DI`, still performed better on the main plate engineering metrics.

Taken together, the evidence supports task-aware basis design as a practical way to improve sparse-sensor localization trade-offs within projection-based ROMs, not as a universal replacement for stronger direct-SHM baselines.

## Appendix A. Reproducibility Sensitivity

To document implementation robustness, an appendix-style sensitivity analysis was carried out for the plate main method using the dedicated script `run_plate_reproducibility_sensitivity.m`. The outputs are stored under `../rectangular_plate_matlab/results/plate_reproducibility_sensitivity/`.

Three groups of hyperparameters were scanned:

1. `q in {2, 4, 6, 8}` for the soft/centroid localization power;
2. `alpha_beta in {1e-9, 1e-8, 1e-7}` for the adaptive Tikhonov coefficient;
3. raw candidate dictionary sizes `24, 36, 60, 84`, obtained by retaining `0, 1, 3, 5` curvature-weighted lambda blocks together with the residual block.

The main observations are as follows. First, the validation-best rank remained `9` for all tested `q` and `alpha_beta` settings, which indicates that the deployed rank was not fragile to these moderate implementation changes. Second, `q = 4` gave the lowest validation score (`1.1560`) among the tested `q` values, while `q = 8` increased patch accuracy (`0.1476`) but at the expense of a higher validation score and slightly worse soft localization. Third, `alpha_beta = 1e-8` gave the best overall balance among the tested regularization scales and also the highest plate patch accuracy (`0.1238`) in this appendix scan. Fourth, candidate dictionary size was more influential than `q` or `alpha_beta`: smaller dictionaries sometimes improved one metric in isolation, but the full `84`-vector dictionary achieved the lowest validation score (`1.1385`) and therefore remained the default setting for the main method.

![Appendix Fig. A1. q sensitivity in the plate main case.](../rectangular_plate_matlab/results/plate_reproducibility_sensitivity/q_sensitivity_patch_accuracy.png)

![Appendix Fig. A2. Tikhonov alpha sensitivity in the plate main case.](../rectangular_plate_matlab/results/plate_reproducibility_sensitivity/beta_sensitivity_patch_accuracy.png)

![Appendix Fig. A3. Candidate dictionary size sensitivity in the plate main case.](../rectangular_plate_matlab/results/plate_reproducibility_sensitivity/dictionary_sensitivity_summary.png)

## Appendix B. Auxiliary Plate Objective-Level Screens

To keep the main-text plate narrative on one consistent engineering metric family, the auxiliary DI-based and external-baseline tables are collected here. These tables retain DI error, soft localization error, and peak-hit patch accuracy because those quantities remain useful for understanding the task objective, the direct sensor-library comparators, and the patch-term ablation.

Table B1. Auxiliary seven-method plate screen under S9 sensors and 3% noise.

| Method | Rank | DI error | Soft loc. error | Patch accuracy | Recon. error |
| --- | --- | --- | --- | --- | --- |
| POD | 12 | 1.1171 +/- 0.0124 | 0.2680 +/- 0.0228 | 0.0476 +/- 0.0373 | 0.6166 +/- 0.0014 |
| Curv-POD | 12 | 1.1208 +/- 0.0135 | 0.2698 +/- 0.0233 | 0.0467 +/- 0.0366 | 0.5795 +/- 0.0015 |
| Sensor-library recon + MSE | 0 | 1.1239 +/- 0.0656 | 0.2727 +/- 0.0351 | 0.1981 +/- 0.0703 | 0.0134 +/- 0.0006 |
| Sensor-library direct DI | 0 | 0.9583 +/- 0.0242 | 0.2542 +/- 0.0275 | 0.1705 +/- 0.0770 | 0.0113 +/- 0.0003 |
| DI-POD sparse-recon | 8 | 1.1125 +/- 0.0164 | 0.4089 +/- 0.0238 | 0.0571 +/- 0.0397 | 0.1063 +/- 0.0067 |
| Task-oriented DI-POD | 9 | 1.1630 +/- 0.0298 | 0.3025 +/- 0.0210 | 0.1067 +/- 0.0642 | 0.0806 +/- 0.0033 |
| Task-oriented DI-POD + patch term | 8 | 1.1778 +/- 0.0297 | 0.3290 +/- 0.0133 | 0.1152 +/- 0.0667 | 0.0499 +/- 0.0016 |

Table B2a. Auxiliary plate uncertainty robustness under S9 sensors and 3% noise for baseline FE/sensor perturbations.

| Uncertainty case | Method | Rank | DI error | Soft loc. error | Patch accuracy | Recon. error |
| --- | --- | --- | --- | --- | --- | --- |
| Nominal | POD | 7 | 1.7715 +/- 0.0816 | 0.3112 | 0.1000 | 0.0392 |
| Nominal | DI-POD sparse-recon | 9 | 1.1662 +/- 0.0249 | 0.3685 | 0.0690 | 0.1227 |
| Nominal | Task-oriented DI-POD | 9 | 1.1625 +/- 0.0267 | 0.3015 | 0.1024 | 0.0815 |
| E +/- 5% | POD | 7 | 1.7715 | 0.3112 | 0.1000 | 0.0392 |
| E +/- 5% | DI-POD sparse-recon | 9 | 1.1662 | 0.3685 | 0.0690 | 0.1227 |
| E +/- 5% | Task-oriented DI-POD | 9 | 1.1625 | 0.3015 | 0.1024 | 0.0815 |
| h +/- 5% | POD | 7 | 1.7715 | 0.3112 | 0.1000 | 0.0393 |
| h +/- 5% | DI-POD sparse-recon | 9 | 1.1662 | 0.3685 | 0.0690 | 0.1227 |
| h +/- 5% | Task-oriented DI-POD | 9 | 1.1625 | 0.3015 | 0.1024 | 0.0815 |
| Nonuniform x-gradient stiffness (+/-20%) | POD | 7 | 1.7355 +/- 0.0667 | 0.2910 | 0.0548 | 0.1241 |
| Nonuniform x-gradient stiffness (+/-20%) | DI-POD sparse-recon | 9 | 1.1851 +/- 0.0214 | 0.3693 | 0.0714 | 0.2407 |
| Nonuniform x-gradient stiffness (+/-20%) | Task-oriented DI-POD | 9 | 1.1988 +/- 0.0263 | 0.2926 | 0.1048 | 0.2199 |
| Boundary stiffness -20% | POD | 7 | 1.8128 +/- 0.0648 | 0.3507 | 0.0786 | 0.0543 |
| Boundary stiffness -20% | DI-POD sparse-recon | 9 | 1.1655 +/- 0.0244 | 0.3680 | 0.0714 | 0.1314 |
| Boundary stiffness -20% | Task-oriented DI-POD | 9 | 1.1825 +/- 0.0256 | 0.3008 | 0.1000 | 0.1016 |
| Drop one S9 sensor | POD | 7 | 1.5769 +/- 0.2198 | 0.2824 | 0.0762 | 0.1903 |
| Drop one S9 sensor | DI-POD sparse-recon | 9 | 1.1660 +/- 0.0524 | 0.3034 | 0.0595 | 0.3292 |
| Drop one S9 sensor | Task-oriented DI-POD | 9 | 1.1012 +/- 0.0690 | 0.3176 | 0.1048 | 0.3841 |
| One S9 sensor gain +20% | POD | 7 | 1.4738 +/- 0.1761 | 0.2816 | 0.0524 | 0.0943 |
| One S9 sensor gain +20% | DI-POD sparse-recon | 9 | 1.2058 +/- 0.0853 | 0.3151 | 0.0500 | 0.2489 |
| One S9 sensor gain +20% | Task-oriented DI-POD | 9 | 1.1454 +/- 0.0739 | 0.3172 | 0.1000 | 0.1825 |

Table B2b. Auxiliary plate uncertainty robustness under S9 sensors and 3% noise for decomposed OMA-like identification perturbations.

| Uncertainty case | Method | Rank | DI error | Soft loc. error | Patch accuracy | Recon. error |
| --- | --- | --- | --- | --- | --- | --- |
| Modal shape ID error (spatially correlated) | POD | 7 | 1.3499 +/- 0.1621 | 0.2433 | 0.0952 | 0.8751 |
| Modal shape ID error (spatially correlated) | DI-POD sparse-recon | 9 | 1.1712 +/- 0.0689 | 0.4006 | 0.0429 | 2.7659 |
| Modal shape ID error (spatially correlated) | Task-oriented DI-POD | 9 | 1.0845 +/- 0.0634 | 0.2611 | 0.1333 | 1.8205 |
| Adjacent-mode mismatch from frequency perturbation | POD | 7 | 1.7716 +/- 0.0809 | 0.3117 | 0.1214 | 0.0392 |
| Adjacent-mode mismatch from frequency perturbation | DI-POD sparse-recon | 9 | 1.1661 +/- 0.0240 | 0.3702 | 0.0714 | 0.1217 |
| Adjacent-mode mismatch from frequency perturbation | Task-oriented DI-POD | 9 | 1.1652 +/- 0.0261 | 0.3004 | 0.1095 | 0.0814 |
| Missing identified mode | POD | 7 | 1.5977 +/- 0.1661 | 0.2946 | 0.0333 | 0.6967 |
| Missing identified mode | DI-POD sparse-recon | 9 | 1.1511 +/- 0.0615 | 0.3831 | 0.0643 | 2.3964 |
| Missing identified mode | Task-oriented DI-POD | 9 | 1.1080 +/- 0.0478 | 0.2526 | 0.1476 | 1.6007 |
| Sensor location bias (+/-5%) + one-sensor gain +20% | POD | 7 | 1.5874 +/- 0.1148 | 0.3275 | 0.0405 | 0.0855 |
| Sensor location bias (+/-5%) + one-sensor gain +20% | DI-POD sparse-recon | 9 | 1.1594 +/- 0.0703 | 0.3547 | 0.0619 | 0.3099 |
| Sensor location bias (+/-5%) + one-sensor gain +20% | Task-oriented DI-POD | 9 | 1.0913 +/- 0.0512 | 0.2987 | 0.0976 | 0.3567 |
| Composite OMA-like identification chain | POD | 7 | 1.3732 +/- 0.1573 | 0.2539 | 0.0333 | 0.9866 |
| Composite OMA-like identification chain | DI-POD sparse-recon | 9 | 1.1684 +/- 0.0533 | 0.3826 | 0.0643 | 3.4926 |
| Composite OMA-like identification chain | Task-oriented DI-POD | 9 | 1.0944 +/- 0.0482 | 0.2849 | 0.0786 | 4.0211 |

Table B3. Auxiliary ablation study with validation-selected ranks.

| Case | Method | Rank | Validation score | DI error | Soft loc. error | Patch metric | Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Beam | POD | 10 | 2.6379 | 1.5324 +/- 0.0069 | 0.1964 +/- 0.0038 | 0.2764 +/- 0.0017 | Baseline beam reference |
| Beam | DI-POD sparse-recon | 7 | 2.3575 | 1.3801 +/- 0.0000 | 0.1958 +/- 0.0000 | 0.2902 +/- 0.0000 | Reconstruction-oriented reference |
| Beam | Task-oriented DI-POD | 7 | 2.3293 | 1.3674 +/- 0.0000 | 0.1958 +/- 0.0000 | 0.3044 +/- 0.0000 | Base sparse-task method |
| Beam | Task-oriented DI-POD + patch term | 7 | 2.3293 | 1.3674 +/- 0.0000 | 0.1958 +/- 0.0000 | 0.3044 +/- 0.0000 | Patch term is inactive in beam evidence |
| Plate | POD | 12 | 2.4094 | 1.1171 +/- 0.0124 | 0.2680 +/- 0.0228 | 0.0476 +/- 0.0373 | Baseline plate reference |
| Plate | DI-POD sparse-recon | 8 | 1.6550 | 1.1125 +/- 0.0164 | 0.4089 +/- 0.0238 | 0.0571 +/- 0.0397 | Reconstruction-oriented reference |
| Plate | Task-oriented DI-POD (`wSparsePatch = 0`) | 9 | 1.5238 | 1.1630 +/- 0.0298 | 0.3025 +/- 0.0210 | 0.1067 +/- 0.0642 | Base sparse-task method |
| Plate | Task-oriented DI-POD + patch term (`wSparsePatch = 0.25`) | 8 | 1.6706 | 1.1778 +/- 0.0297 | 0.3290 +/- 0.0133 | 0.1152 +/- 0.0667 | Plate-specific extension |

## Data and Code Availability

The MATLAB scripts used to generate the beam, rectangular-plate, and cross-stiffened-panel results, together with the derived tables and figures, are publicly available in the DI-POD GitHub repository (github.com/m2278063382-lab/DI-POD).

## Declaration of Competing Interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## References

[1] Benner P, Gugercin S, Willcox KE. A survey of projection-based model reduction methods for parametric dynamical systems. SIAM Review. 2015;57(4):483-531. doi:10.1137/130932715.

[2] Peherstorfer B, Willcox K. Data-driven operator inference for nonintrusive projection-based model reduction. Computer Methods in Applied Mechanics and Engineering. 2016;306:196-215. doi:10.1016/j.cma.2016.03.025.

[3] Peherstorfer B, Willcox K. Dynamic data-driven model reduction: adapting reduced models from incomplete data. Advanced Modeling and Simulation in Engineering Sciences. 2016;3:11. doi:10.1186/s40323-016-0064-x.

[4] Swischuk RC, Mainini L, Peherstorfer B, Willcox KE. Projection-based model reduction: Formulations for physics-based machine learning. Computers and Fluids. 2019;179:704-717. doi:10.1016/j.compfluid.2018.07.021.

[5] Kapteyn MG, Knezevic DJ, Huynh DBP, Tran M, Willcox KE. Data-driven physics-based digital twins via a library of component-based reduced-order models. International Journal for Numerical Methods in Engineering. 2020;123(13):2986-3003. doi:10.1002/nme.6423.

[6] Kapteyn MG, Pretorius JVR, Willcox KE. A probabilistic graphical model foundation for enabling predictive digital twins at scale. Nature Computational Science. 2021;1:337-347. doi:10.1038/s43588-021-00069-0.

[7] Avci O, Abdeljaber O, Kiranyaz S, Hussein M, Gabbouj M, Inman DJ. A review of vibration-based damage detection in civil structures: From traditional methods to machine learning and deep learning applications. Mechanical Systems and Signal Processing. 2021;147:107077. doi:10.1016/j.ymssp.2020.107077.

[8] Bao Y, Chen Z, Wei S, Xu Y, Tang Z, Li H. The state of the art of data science and engineering in structural health monitoring. Engineering. 2019;5(2):234-242. doi:10.1016/j.eng.2018.11.027.

[9] Malekloo A, Ozer E, AlHamaydeh M, Girolami M. Machine learning and structural health monitoring overview with emerging technology and high-dimensional data source highlights. Structural Health Monitoring. 2022;21(4):1906-1955. doi:10.1177/14759217211036880.

[10] Sony S, Laventure S, Sadhu A. A literature review of next-generation smart sensing technology in structural health monitoring. Structural Control and Health Monitoring. 2019;26(3):e2321. doi:10.1002/stc.2321.

[11] Cawley P. Structural health monitoring: Closing the gap between research and industrial deployment. Structural Health Monitoring. 2018;17(5):1225-1244. doi:10.1177/1475921717750047.

[12] Shi ZY, Law SS, Zhang LM. Structural damage localization from modal strain energy change. Journal of Sound and Vibration. 1998;218(5):825-844. doi:10.1006/jsvi.1998.1878.

[13] Farrar CR, Worden K. An introduction to structural health monitoring. Philosophical Transactions of the Royal Society A. 2007;365:303-315. doi:10.1098/rsta.2006.1928.

[14] Worden K, Farrar CR, Manson G, Park G. The fundamental axioms of structural health monitoring. Proceedings of the Royal Society A. 2007;463(2082):1639-1664. doi:10.1098/rspa.2007.1834.

[15] Manohar K, Brunton BW, Kutz JN, Brunton SL. Data-driven sparse sensor placement for reconstruction: Demonstrating the benefits of exploiting known patterns. IEEE Control Systems Magazine. 2018;38(3):63-86. doi:10.1109/MCS.2018.2810460.

[16] Brunton BW, Brunton SL, Proctor JL, Kutz JN. Sparse sensor placement optimization for classification. SIAM Journal on Applied Mathematics. 2016;76(5):2099-2122. doi:10.1137/15M1036713.

[17] Buckley T, Ghosh B, Pakrashi V. A feature extraction and selection benchmark for structural health monitoring. Structural Health Monitoring. 2023;22(3):2082-2127. doi:10.1177/14759217221111141.

[18] Pan Q, Bao Y, Li H. Transfer learning-based data anomaly detection for structural health monitoring. Structural Health Monitoring. 2023;22(5):3077-3091. doi:10.1177/14759217221142174.

[19] Zhou P, Fan Y, Ju B, Kopsaftopoulos F. A digital twin framework for structural health monitoring enhanced by physics-based reduced order modeling and stochastic time series models. In: Vertical Flight Society 79th Annual Forum and Technology Display; 2023. doi:10.4050/F-0079-2023-18099.

[20] Torzoni M, Manzoni A, Mariani S. A multi-fidelity surrogate model for structural health monitoring exploiting model order reduction and artificial neural networks. Mechanical Systems and Signal Processing. 2023;197:110376. doi:10.1016/j.ymssp.2023.110376.

[21] Li S, Brennan F. Digital twin enabled structural integrity management: Critical review and framework development. Proceedings of the Institution of Mechanical Engineers, Part M: Journal of Engineering for the Maritime Environment. 2024;238(4):707-727. doi:10.1177/14750902241227254.

[22] Lydakis E, Koss HH, Brincker R, Amador S. Data-driven sensor fault diagnosis for vibration-based structural health monitoring under ambient excitation. Measurement. 2024;237:115232. doi:10.1016/j.measurement.2024.115232.

[23] Wu W, Cantero-Chinchilla S, Prescott D, Remenyte-Prescott R, Chiachío M. A general approach to assessing SHM reliability considering sensor failures based on information theory. Reliability Engineering and System Safety. 2024;250:110267. doi:10.1016/j.ress.2024.110267.

[24] Fang C, Yang X, Gryllias K, Vandepitte D, Liu X, Zhang L, Chronopoulos D. Using removable sensors in structural health monitoring: A Bayesian methodology for attachment-to-attachment uncertainty quantification. Mechanical Systems and Signal Processing. 2025;224:111973. doi:10.1016/j.ymssp.2024.111973.

[25] Silionis NE, Liangou T, Anyfantis KN. Deep learning-based surrogate models for spatial field solution reconstruction and uncertainty quantification in structural health monitoring applications. Computers and Structures. 2024;301:107462. doi:10.1016/j.compstruc.2024.107462.

[26] Song H, Li H, Yang G, Zhu X, Zhang T. Physics-informed digital twins: enhancing concrete structural assessment based on point cloud data. Structural Control and Health Monitoring. 2025;2025:5605927. doi:10.1155/stc/5605927.

[27] Karyofyllas G, Giagopoulos D, Jia X, Papadimitriou C. A digital twin-driven machine learning framework for structural condition monitoring using multi-datasets. Structural Health Monitoring. Published online March 14, 2025. doi:10.1177/14759217251324110.
