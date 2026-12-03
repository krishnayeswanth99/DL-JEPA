# The `active_matter` dataset

What the data is, how it was generated, and how the baseline code turns it into
training samples. Source tags are explained in [README.md](README.md).

**Primary sources**

- Dataset card: <https://github.com/PolymathicAI/the_well/blob/master/datasets/active_matter/README.md>
- Generating paper: Maddu, Weady & Shelley, *Learning fast, accurate, and stable closures of a
  kinetic theory of an active fluid*, J. Comput. Phys. 504, 112869 (2024), arXiv:2308.06675.
  The card points to its equations (1)–(5).
- Generator code: <https://github.com/SuryanarayanaMK/Learning_closures> (`Kinetic_simulations.py`)

---

## 1. Summary

- A 2D continuum simulation of rod-like **active particles** ("sticks") in a viscous fluid,
  on a periodic 10 × 10 box. **[card]**
- **225 simulations = 45 (α, ζ) settings × 5 random initial conditions.** **[card]**
- Each simulation is **81 frames** (t = 0 … 20, every 0.25) of **256 × 256 × 11 channels**. **[card]**
- **α and ζ are fixed for a whole simulation.** They are the "rules"; only the state evolves. **[gen] [code]**
- The only randomness is the **initial perturbation**, chosen by a seed. **[gen]**
- **No external force.** All motion is driven by the particles pushing on the fluid. **[card] [gen]**

---

## 2. Physical picture

- Each particle is a rigid rod that pushes fluid out from both ends (a **pusher**, a force dipole).
  The net force per rod is zero, so the system as a whole does not drift.
- In the generator, the swimming speed is `V0 = 0`. **[gen]** Rods do not self-propel: they
  change **position** only by being carried by the fluid (plus diffusion).
- Rods change **direction** for three reasons:
  1. They are rotated by fluid velocity gradients (Jeffery-type rotation).
  2. They align with neighbours (steric alignment, strength **ζ**).
  3. Rotational diffusion randomizes them.
- **Feedback loop.** Local alignment creates an active-stress gradient, which drives flow. The
  flow rotates more rods into alignment. This active-nematic instability grows small
  perturbations into **active turbulence**: swirls, aligned bands and moving defects.
- **No inertia.** At this scale the flow is Stokes flow (Reynolds number ≈ 0). The fluid has
  no memory: velocity is recomputed at every instant from the current rod configuration.
- **Reference frame.** The data is a fixed (Eulerian) grid of averages. No individual rods are tracked.

---

## 3. Parameters

| Symbol | Meaning | Values | Source |
|---|---|---|---|
| α | Active dipole strength (how hard rods push the fluid; negative = pusher) | {−1, −2, −3, −4, −5} | **[card]** |
| ζ | Steric alignment strength | {1, 3, 5, 7, 9, 11, 13, 15, 17} | **[card]** |
| β | Concentration-related constant | 0.8 (all runs) | **[card]** |
| d_T, d_R | Translational and rotational diffusion | 0.05, 0.05 | **[gen]** |
| V0 | Swimming speed | 0 | **[gen]** |
| L | Box size | 10 (periodic) | **[card]** |

- α and ζ are **global constants per simulation**: the same for every rod, at every location,
  at every time step.
  - In the generator they are set once at the top of the script and never modified in the time loop. **[gen]**
  - In the data files they are stored as single scalars under `scalars/`, with no time axis.
    The loader reads them with `f['scalars'][key][()]` and drops `L`
    ([data.py:114](../physics_jepa/data.py)). **[code]**
- The 45 settings form a **full grid**, not samples from a distribution.
- The z-scoring used at evaluation time only rescales the labels; they stay discrete.

---

## 4. Equations

These are schematic, transcribed from the generator code. Check against Maddu et al. (2024)
eqs. (1)–(5) before using them in the report.

**State.** The simulation evolves the full orientation distribution ψ(x, θ, t): the number of rods
at position x pointing at angle θ. The rod direction is p = (cos θ, sin θ). **[gen]**

**Moments** (what the dataset stores):

```
c = ∫ ψ dθ              concentration           (1 channel)
D = ∫ p pᵀ ψ dθ          orientation tensor      (2×2 → 4 channels)
S = ∫ p p p p ψ dθ       4th moment              (used internally, not stored)
```

- The first moment ∫ p ψ dθ is not used: rods are head–tail symmetric, so it vanishes.
- D is invariant under p → −p.
  - Its trace is c.
  - Its leading eigenvector is the mean rod direction.
  - Its eigenvalue gap measures nematic order.
- Examples with c = 1: isotropic D = diag(½, ½); fully aligned along x, D = diag(1, 0).

**Particle stress** (`sigma_h` in the generator) **[gen]**:

```
Σ = α (D − c I/2)  +  β S:E  −  2ζβ (D·D − S:D)
    active dipoles     rigid-rod     steric (crowding)
                       constraint
```

The active term is zero for an isotropic state, so a uniform state produces no flow.
α enters **only** here.

**Fluid**: Stokes equations, with no inertia and no external force:

```
−∇²u + ∇p = ∇·Σ,     ∇·u = 0,     E = ½(∇u + ∇uᵀ)
```

u and E are not independent state. They are determined instantaneously by ψ, through c, D and S.

**Rod conservation** (Smoluchowski / Fokker–Planck equation):

```
∂ψ/∂t + ∇ₓ·(ẋ ψ) + ∂θ(θ̇ ψ) = 0
ẋ = u − d_T ∇ₓ log ψ                                   (V0 = 0: no self-propulsion)
θ̇ = (I − p pᵀ)(∇u + 2ζD) p − d_R ∂θ log ψ
```

The generator code forms T = ∇u + 2ζD for the rotation term **[gen]**. ζ therefore enters **twice**:
in the alignment term and in the steric stress.

**Concentration.** Integrating the conservation equation over θ gives

```
∂c/∂t + u·∇c = d_T ∇²c
```

c is only advected by an incompressible flow and diffused. With V0 = 0 it cannot clump, so it
should stay close to its initial value of 1 **[inferred]**. To be checked in the data (see §8).

**Closure.** The equation for D involves S, the equation for S involves the 6th moment, and so on.
The generator avoids this closure problem by evolving ψ directly. The 11 stored channels are a
truncated summary of the true state.

**Numerics.** Pseudo-spectral (FFT) in space on the periodic box; SBDF2 semi-implicit time
stepping (the `sbdf2` function). **[gen]**

---

## 5. Initial conditions and time stepping

- **Card:** "The concentration is set to constant value c(x,t)=1 and the orientation tensor is
  initialized as plane-wave perturbation about the isotropic state." **[card]**
- **Generator (`initialize2_pytorch(seed)`)** **[gen]**:
  - Start from a uniform ψ = 1 (isotropic, evenly spread).
  - Add 8 random modes. Each mode has:
    - integer wavenumbers k1, k2 ∈ [1, 8] in x and y;
    - random phases;
    - amplitude 0.1·(U(0,1) − 0.5), i.e. at most ±5%;
    - angular dependence cos(2θ + φ)^(i+1).
  - Renormalize so the total rod count is fixed.
  - The seed sets all of the above. There are 5 seeds per (α, ζ). **[card]**
  - Even powers of cos(2θ) have a nonzero angular mean, so c may also get small bumps, despite the
    card saying c = 1 **[inferred]**. The perturbation is mainly in orientation.
- **Time stepping:** internal step 3.90625 × 10⁻⁴ **[card]**, saved every 0.25 time units, which is
  about 640 internal steps per frame. Total time 0 → 20. About 20 min per simulation on an A100,
  in double precision. **[card]**
- **Phases of a trajectory:** nearly uniform → growth of the unstable modes → aligned bands and
  flows → statistically steady active turbulence.
- Early frames carry little information about α and ζ. **[inferred]**

**The public script is not exactly the dataset version.** It hard-codes `alpha = -1` and uses
`tf = 200`, `dt = 0.0004`, whereas the card gives t up to 20 and dt = 3.90625e-4. The dataset was
produced with a modified version. **[gen] [card]**

---

## 6. The 11 channels

| Group | Channels | Origin | Notes |
|---|---|---|---|
| concentration c | 1 | Moment of ψ | Expected to stay ≈ 1 **[inferred]** |
| velocity u | 2 | Stokes solve | Derived from the state, not independent |
| orientation D | 4 (2×2) | Moment of ψ | Symmetric, so 3 independent values |
| strain rate E | 4 (2×2) | From u | Symmetric and traceless (incompressible), so 2 independent values |

- **Redundancy:** u and E are functions of the state, so the 11 channels hold roughly 4–5
  independent fields' worth of information. **[inferred]**
- **Where the labels should show up** **[inferred]**:
  - α drives the flow, so it should be visible in u and E.
  - ζ governs alignment, so it should be visible mainly in D.
  - Report α and ζ errors separately.

---

## 7. Files, splits and samples

### On disk
- Layout read by the loader: `$THE_WELL_DATA_DIR/active_matter/data/{train,valid,test}/*.hdf5`
  ([data.py:46-49](../physics_jepa/data.py)). **[code]**
- Each file holds **one (α, ζ) setting** and one or more trajectories. The loader loops over
  trajectories in a file and reads one α, ζ per file ([data.py:103-114](../physics_jepa/data.py)). **[code]**
- Field groups: `t0_fields` (scalars, shape `(N, T, H, W)`), `t1_fields` (vectors, `(..., 2)`),
  `t2_fields` (tensors, `(..., 2, 2)`). Channels are flattened in that order: c, u, D, E
  ([data.py:118-150](../physics_jepa/data.py)). **[code]**
- The class docstring says the shape is `(H, W, C, T)`. That is stale; the code actually uses `(N, T, H, W, ...)`. **[code]**

### Windows (`WellDatasetForJEPA.__getitem__`)
- **Context** = frames [t0, t0+F); **target** = frames [t0+F, t0+2F); valid starts satisfy
  t0 + 2F ≤ 81 ([data.py:91-116](../physics_jepa/data.py)). **[code]**
- **F** = `dataset.num_frames`: 4 in `configs/dataset/active_matter.yaml`, overridden to **16**
  in `configs/train_activematter_small.yaml`. **[code]**
- **Stride** = `dataset.offset`, which is **1** in `configs/dataset/active_matter.yaml` and is
  passed as `stride` by `get_train_dataloader_from_cfg` ([data.py:677](../physics_jepa/data.py)).
  Without it, the stride defaults to F. **[code]**
- With F = 16 and stride 1: 81 − 32 + 1 = **50 windows per trajectory**. **[code]**
- **Resize, not crop:** 256 → 224 by bilinear interpolation of the full frame
  ([data.py:235-237](../physics_jepa/data.py)). **[code]**
- **Noise:** Gaussian noise with `noise_std` (1.0 in the small config) is added to both context
  and target ([data.py:240-244](../physics_jepa/data.py)). The same `noise_std` is also passed
  to the validation loader ([data.py:698](../physics_jepa/data.py)). **[code]**
- **No per-channel normalization** is visible in `__getitem__`. `get_dataset_metadata` builds a
  normalized `WellDataset`, but that is only used for metadata. **[code]**
  - Whether the fields are normalized anywhere else is an open question (see §8).
- Each sample returns `physical_params` (α and ζ). They are not used in pretraining
  (`include_labels: false`). **[code]**

### Counts
- **[brief]**: 8,750 train / 1,200 valid / 1,300 test samples.
- Dividing by 50 windows per trajectory gives **175 / 24 / 26 trajectories, totalling 225**. This
  matches the card's 225 simulations **[inferred]**, which suggests the course config uses F = 16,
  stride 1.
- About 4 training trajectories per (α, ζ) on average. The 8,750 samples are heavily overlapping
  windows of about 175 independent runs. **[inferred]**

---

## 8. Open questions (verify once the data is downloaded)

- [ ] Does c stay ≈ 1 over time? Plot the mean and std of c per frame.
- [ ] What are the per-channel value scales? Is std-1 noise swamping small channels such as velocity?
- [ ] Are the fields normalized anywhere in the training path?
- [ ] Exact split membership: how many trajectories per (α, ζ) are in each split?
- [ ] Get the course's `train_activematter_fall26.yaml` and confirm F, stride and noise.
- [ ] What do `num_frames_per_patch: 2` and the other unused-looking config keys do?
- [ ] Confirm the equations and signs against Maddu et al. (2024) eqs. (1)–(5).

## 9. Implications for the project

- **Labels are per trajectory.** Windows from one run share (α, ζ) and are strongly correlated;
  batch composition matters.
- **There is a 45-cluster structure.** kNN probes reward embeddings that cluster by (α, ζ)
  across different random initial conditions.
- **The random initial condition is the main nuisance variable.** Crop position and time index
  are others. An anti-collapse term that only spreads embeddings out may fill them with these.
- **Early windows are hard.** Break probe error down by t0.
- **Channel redundancy** (u and E are derived from c and D) is worth an encoder-input ablation.
  This would be an encoder change, which the rules allow; the dataset and evaluation stay unchanged.
