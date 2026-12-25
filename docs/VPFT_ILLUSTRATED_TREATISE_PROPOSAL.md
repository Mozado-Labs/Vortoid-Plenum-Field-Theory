# Proposal & Blueprint: The VPFT Illustrated Two-Track Treatise (`VPFT 5.32.0`)

> **Storage & Canonical Source Policy:** This proposal is canonically maintained and version-controlled in GitHub at [`docs/VPFT_ILLUSTRATED_TREATISE_PROPOSAL.md`](VPFT_ILLUSTRATED_TREATISE_PROPOSAL.md) (so it couples `1:1` to the `406`-node Proof DAG, `formal/VPFTCore.lean` `§1–§116`, `src/pft5/`, `figures/`, and `theory/`, and auto-loads into every Antigravity Remote authoring session). A synced read/comment mirror is published in Google Drive under `VPFT_Drive_Data/` (see [`docs/VPFT_REMOTE_COLAB_GDRIVE_HANDOFF.md`](VPFT_REMOTE_COLAB_GDRIVE_HANDOFF.md)). **Always edit the GitHub file first and push updates to the Drive mirror — never let the Drive copy diverge silently.**
>
> **Execution Status: COMPLETED (Commit `a5e6ca4`)** — All **`14/14` standalone chapters** (`Ch. 1`–`14`) and **`15/15` appendices** (`A`–`O`) are written, verified, compiled, and published as [`VPFT_Illustrated_Treatise.pdf`](https://drive.google.com/file/d/1k_clY1Pb9xLX5PCqxFso9u41iwVHajir/view?usp=drivesdk) (**`352` pages**, **`9.2M`**, `MAX_HBOX=9.95598pt`, `VBOX_COUNT=0`, `WARN_COUNT=0`, Drive ID `1k_clY1Pb9xLX5PCqxFso9u41iwVHajir`). Final deliverables: unnumbered **Prologue** (3D liquid-crystal picture, Operational Vacuum Nullity, 61-decade chain, standard-physics dictionary, elimination spine, & upgraded VPFT 5.32.0 10-mystery scorecard) + rewritten Preface + Title Page author credit (`Joshua Adelberg`) + `14/14` chapters (incl. §14.6 Unified Physical Synthesis) + `15/15` appendices (`A`–`O`) + closing Colophon/AI Disclosure, **`93` tracked vector PDF figures** (`figures/treatise/ch*.pdf`, incl. `ch00_fig01` & `ch00_fig02`), **`356/356` active fundamental DAG nodes** (`406` total), **`124` Core Lean 4 `#print axioms` targets** (`60` Tier-1 / `64` Tier-2, `§1–§116`, zero `sorry`), **`226` pytest suites**, **`10` GPU summary manifests** (`7` `F-06`–`F-12` + `3` Wave-C `U-02a`/`U-03a`/`U-07`), **`316` indexed `NG-*` tags**, **`258` bibliography entries** (`0` dups), **`14/14` isolated Hostile Referee #2 `ACCEPT` verdicts** (`0` blocking findings), `0` drift on `export_treatise_artifacts.py --check`, and **`7/7` `--audit-paper ALL`** (`0` errors). The blueprint sections below are retained as the historical architectural record.

---

## 1. Why GitHub Is Canonical (With a Google Drive Review Mirror)

| Criterion | GitHub (`docs/VPFT_ILLUSTRATED_TREATISE_PROPOSAL.md`) | Google Drive (`VPFT_Drive_Data/`) |
| :--- | :--- | :--- |
| **Role** | **Canonical Source of Truth** | **Review, Margin Comments, & Compiled PDF Output** |
| **Repo footprint** | `~28 KB` plain Markdown (`< 0.06%` of `~52.5 MB` repo) | Mirrors the Markdown blueprint + houses compiled `VPFT_Illustrated_Treatise.pdf` in `manuscript_pdfs/` |
| **DAG & CI coupling** | Directly cross-checked against `proof_graph/` (`406` nodes), `VPFTCore.lean`, and `scripts/generate_treatise_figures.py` | Read-only from CI; ideal for reading on any device and collecting editorial feedback |
| **Remote Agent workflow** | Auto-cloned into every Antigravity Remote session without extra Drive downloads | Synced whenever milestones or TOC revisions land |

---

## 2. Executive Vision & Publishing Positioning

### 2.1 Working Title & Scope
- **Full Title:** *Vortoid Plenum Field Theory: From Cellular Vortex Geometry to Quantum Matter, Spacetime, and the Cosmos — An Illustrated Two-Track Treatise*
- **Scope Boundary (Fundamental Laws Only):** Covers the complete fundamental architecture across `61` orders of magnitude (`10^-35 m` to `14 Gpc`) represented by the **`356` active fundamental DAG nodes** (`317` pure bottom-up incl. `51` no-go milestones + `39` governed EFT nodes), plus explicit open frontier disclosures (`F-05`, **ALL `15/15` [`100%`] Track-1 domains closed** [`U-01`, `U-10`, `U-05`, `U-04`, `U-08`, `U-09`, `U-12`, `U-06`, `U-11`, `U-13`, `U-14`, `U-15`, `U-02a`, `U-03a`, & `U-07` (`L8.1.29`, Round 134, `NVIDIA L4`); Wave A `6/6` + Wave B `5/5` + Wave C `3/3` done = `0` Track-1 runs left], `F-13`–`F-15`; with all `7/7` `F-06`–`F-12` closed on Colab GPUs, `M-00`–`M-05`) and `2026–2035` falsification tests (`E-01`–`E-10`). Emergent many-body subfields (real-material condensed matter, multi-electron quantum chemistry beyond `H`/`He`/`Be`/`Ne`/`H_2`, deformed rotational bands / unquenched `V_NNN`, plasmas, biophysics) are deliberately excluded except where establishing the reduction to Maxwell, Dirac, DHF, QED, light/medium/heavy spherical nuclear RHB (`12 < A <= 250`), `C^2` `QHC-CFL` quark-hadron neutron-star cores (`L7.3.22`), quenched Cornell heavy quarkonia & `2`-loop `DGLAP` PDFs (`L3.2.11`), pre-crystallization curved NEC bounce / `256^3` NS–Madelung washout / Weyl–waterfall $f_{\mathrm{NL}}$ (`L8.1.29`), Navier–Stokes, and GR.
- **Canonically Deduplicated Baseline:** Supersedes intermediate round-by-round parameter values and the `50` quarantined `EXPLORATORY` sandbox probes, grounding every numerical table and plot strictly on the frozen parameter spine of `L6.0.4` (`x_eq* = 1.373583`, `E_UV* = 8.8884e18 GeV`, `M_PS* = 1.0306e15 GeV`, `f_EW* = 1,606.77 GeV`, `xi* = 0.02348`, `Lambda_DE* = 2.408 meV`, `S_8*` via `L8.1.24`–`L8.1.29`).

### 2.2 Naming & Dual-Track Publication Strategy
1. **Pedagogical Format, Treatise Framing:** Adopting a textbook-style progression (plain-language intuition, visual geometry, worked physical interpretation, and No-Go contrast boxes) solves VPFT's hardest communication problem—bridging **eight specialized dialects** (operational GPT/Kähler quantum foundations, Voronoi/DEC crystal mechanics, Skyrme hydrodynamics, teleparallel Cartan–Regge gravity, lattice chiral Shamir/SMG fermions, Pati–Salam composite flavor, relativistic nuclear/neutron-star theory, and QUMOND/4-form cosmology). Titling it an **Illustrated Two-Track Treatise** (rather than an introductory "Textbook") preserves full pedagogical clarity while avoiding referee pushback on a theory still undergoing prospective experimental tests.
2. **Coexistence With Short Peer-Reviewed Letters:** Journals (`PRD`, `CQG`, `JHEP`, `CMP`) will not referee a 500-page treatise directly. Because VPFT's Layer-2 architecture ([`proof_graph/publications/publication_slices.yaml`](../proof_graph/publications/publication_slices.yaml)) decouples manuscripts from the Proof DAG, the Treatise becomes the **unified flagship edition**, while `Paper1`, `PaperI_EFT`, `Paper2`, `Paper3`, `PaperIIA_Chiral_UV_4D`, and `PaperIIB_Stars_Cosmo` remain compact (`15–35` page) journal-ready slices drawn from the exact same verified theorems.

### 2.3 Single Unified PDF Architecture (`VPFT_Illustrated_Treatise.pdf`)
Following the Misner–Thorne–Wheeler (*Gravitation*) Track 1 / Track 2 separation—refined into a **single unified, cleanly bookmarked PDF** compiled from `theory/treatise/treatise_master.tex` (~`440–520` pages total, right in the page class of Peskin & Schroeder or Weinberg Vol. 1):

- **Main Body — *Physical Principles, Geometry, and Observational Confrontation* (~250–280 pages, Chapters `1–14`):**
  Written for continuous reading by any graduate physicist or advanced undergraduate. Contains all `14` illustrated chapters, `~96` custom figures, plain-language physical mechanisms, exact canonical equations, Theorem & curated No-Go callout boxes, and cross-scale data scorecards—**without** multi-page algebraic index manipulations interrupting the narrative flow.
- **Back Matter — *Lean Mathematical Proof Appendices & GitHub Verification Ledger* (~190–240 pages, Appendices `A–O`):**
  Organized `1:1` as **Appendices `A`–`N`** mirroring **Chapters `1`–`14`**, plus **Appendix `O`** (`356`-node active DAG concordance, Layer-2 slices, and a 1-page GitHub pointer for excluded internal no-gos and software reproducibility). Every Theorem Box in the main text links directly (`\ref{proof:thm-...}`) inside the same PDF to its analytical proof in Appendices `A`–`N`.
- **GitHub-Linked Verification Only (Zero Code/Convergence Bloat in PDF):**
  Executable Python walkthroughs, raw multi-grid `O(h^p)` convergence tables, SymPy/numerical residual dumps, and raw Lean 4 source listings are intentionally **omitted** from the PDF (`~50–70` pages saved). Instead, each Theorem Box and Appendix proof header carries compact clickable GitHub URLs pointing directly to its `src/pft5/` verifier, `tests/test_XX.py` suite, and `formal/VPFTCore.lean` `§k` theorem.

---

## 3. Pedagogical Architecture, No-Go Filtering, & Style Guide

### 3.1 The Mandatory "7-Beat" Chapter Blueprint
Every chapter in the main body (`16–22` pages each) follows one predictable visual and conceptual rhythm:

1. **Scale Locator & Guiding Question (0.5 page):** Visual log-scale ruler highlighting the active decade (`10^-35 m` to `14 Gpc`), chapter prerequisite links, and a single crisp physical mystery the chapter resolves.
2. **Plain-Language Physical Mechanism (2–4 pages):** Conceptual picture using clear everyday mechanical, optical, or geometric analogies *before* heavy tensor/cochain notation—with explicit **Analogy vs. Exact Law** warning notes wherever intuition ends (for instance, why a 3D classical fluid *cannot* reproduce Bell correlations without the `L0.0.2`–`L0.0.8` prequantized Hilbert/Kähler structure).
3. **Visual & Geometric Architecture (`6–8` figures/chapter):** Every variable in a core theorem must appear labeled in a diagram or physical schematic before its symbolic manipulation.
4. **Canonical Equations & Main Theorem Boxes:** Distinct styled `tcolorbox` environments containing:
   - *(i)* Plain-English takeaway sentence;
   - *(ii)* Exact mathematical statement / governing equation;
   - *(iii)* Epistemic status badge (`[PURE-BU]` vs. `[GOVERNED-EFT: M-xx]`) + compact clickable GitHub links (`Py` / `Test` / `Lean §k`);
   - *(iv)* Internal PDF link (`→ Proof in App. X.Y`).
5. **"Why Simpler & Rival Choices Fail" (Curated `No-Go` Callout Boxes):** Visually distinct amber/red contrast boxes presenting only **Buckets 1 & 2** below (~`35–40` curated theorems total across the book) so the derivation feels forced by nature without drowning readers in development logs.
6. **Observational & Numerical Confrontation (2–3 pages):** Parameter-frozen comparison charts and clean residual summaries against 2024–2026 datasets (`PDG`, `Fermilab g-2`, `NuFIT 6.0`, `NICER`, `LVK O4`, `Cassini`, `Gaia DR3`, `SPARC`, `KiDS-1000`, `X-COP`, `ACT DR6`, `DESI DR2`, `BOSS`).
7. **Synthesis & Honest Epistemic Boundary Box (1 page):** Summary checklist distinguishing closed theorems from multi-node HPC precision refinements (`F-13`–`F-15`), axiomatic boundaries (`F-05`), or shared pure-math theorems (`M-00`–`M-05`).

### 3.2 The Three-Bucket No-Go Editorial Filter (`316` `NG-*` Tags → `~35–40` In-Book Theorems)
Across the development of VPFT, [`docs/vpft_nogo_ledger.md`](vpft_nogo_ledger.md) accumulated **`316` indexed `NG-*` obstruction tags** and **`51` first-class `NOGO_MILESTONE` DAG nodes**. Putting all `316` in the book would bloat the PDF by `~120–160` pages of lab-notebook history; keeping only strict proof prerequisites would leave readers wondering why mainstream rivals fail. The Treatise therefore applies a strict three-bucket filter:

| Bucket | Share of `316` Tags | Role & Editorial Rule | Concrete Examples |
| :--- | :---: | :--- | :--- |
| **Bucket 1 — Proof-Required Uniqueness No-Go's** | **~15–20** | **Include in full** (Main Chapter box + full proof in Appendix `A`–`N`). Required so VPFT's geometry, couplings, and `k = 1` Kähler structure follow deductively rather than looking guessed. | Elastic solid defect (`L0.1.0_NOGO`); SC/FCC/parallel-axis failure → unique BCC disphenoid (`L1.2.0_NOGO`); incomplete 2-skeleton flat bands → complete `T_Vor` (`L5.2.0_NOGO_GP_FLAT`); scalar/Cosserat failure → unique `(1,2,-4)` TEGR (`L4.3.0_NOGO_*`); 3-leg Kähler triad collapse (`L0.0.8a_NOGO`). |
| **Bucket 2 — Flagship Rival & Physical-Boundary No-Go's** | **~15–20** *(compressing multi-tag families like `NG-IV.51`–`89` into single unified theorems)* | **Include in full** ("Why Simpler Alternatives Fail" boxes + concise Appendix proofs). Preempts the exact objections a specialist referee raises immediately. | Classical 3D fluid / Markov Bell impossibility (`L6.2.3`/`L6.2.18` unifying `~30` loophole tags); Simple MOND vs. Cassini/Gaia (`NG-IV.134a`); bare `f(T)` rank-0 strong coupling (`NG-IV.147b`); exact TBM (`-38σ`, `NG-IV.135a`); lossless `|R| = 1` echoes (`NG-IV.135d`); `θ_4F = 0` Schwinger decay (`NG-IV.158a`); total-matter `S_8 = 1.38` (`NG-IV.165a`). |
| **Bucket 3 — Internal Development, Numerical, & Self-Correction No-Go's** | **~200+** | **Exclude from book prose; link to GitHub.** Replaced in **Appendix `O`** by a clean 1-page pointer directly to [`docs/vpft_nogo_ledger.md`](vpft_nogo_ledger.md) on GitHub so every historical guard remains auditable in one click. | Retiring VPFT's own earlier `L_LSS = 10 Mpc` draft (`NG-IV.162a`), vacuous Lean witness mutation blindness (`NG-IV.163a`), dual-sigma Hartree–Fock mismatch (`NG-IV.152a`), uncooled `β = 16` dislocation freezing (`NG-IV.167a`), and individual classical Bell loophole sub-variants. |

### 3.3 Founding Axioms Framing Rule (`5` vs. `3` vs. `1`)
Per the resolution established for Manuscript v2 architecture:
- Present the **5 irreducible operational slots** `{P1, P2, P3a, P3b, P4}` (`L0.0.2`, unpacking the functorial gluing axiom `F_VPFT`) in **Chapter 2** as the **cleanest atomic founding primitives** (zero cellular/dynamical assumptions baked in).
- Present the **3-principle unification** `{P1_BipRP, P2_Binary, P3_NoetherWick}` (`L0.0.7`) and the **single prequantized `k = 1` Kähler dipole on `T_Vor = (2, 14, 24, 12)`** (`L0.0.8`) explicitly as **Downstream Unification & Cellular Realization Theorems**—highlighting the conceptual insight that dynamics + bipartite Voronoi geometry reduce five separate operational axioms to one coherent Kähler–Kelvin structure, without pretending the cellular structure was assumed before `L1`.

### 3.4 Typographic & Verification-Link Conventions
- **Zero Forward Parameter Drift:** Every numeric value cited anywhere in the Treatise must trace automatically (via `\input{generated_canonical_values.tex}`) to `L6.0.4` / `L8.1.24`–`L8.1.26` constants validated by `tests/test_202_canonical_parameter_concordance_and_pre_manuscript_audit.py`.
- **Two-Track Hyperlinks:** Main-text Theorem Boxes jump internally (`\hyperref[proof:thm-...]{Proof in App. X.Y}`) to the proof appendices and externally via small pill links (`GitHub: Py | Test | Lean §k`) to the exact commit-tracked source files in `Latnium-Admin/Vortoid-Plenum-Field-Theory`.

---

## 4. Draft Table of Contents (`VPFT_Illustrated_Treatise.pdf`, ~440–520 pp)

### Front Matter (~10 pp)
- **Preface:** *One Plenum, One Parameter Spine, Zero Free Tuning* (how to read Track 1 main chapters vs. Track 2 proof appendices, plus GitHub verification links).
- **Scale Atlas:** Fold-out map across `10^-35 m` to `14 Gpc`.
- **Master Symbol, Cochain, & Parameter Card:** From `19` raw parameters `→ 5` independent dimensional locks `→ 1` SI unit ruler (`M-00`) + `0` free dimensionless constants (`L6.0.3`–`L6.0.4`).
- **Epistemic Status & Verification Key:** Reading `[PURE-BU]`, `[IMPORT-BU]`, `[GOVERNED-EFT]`, `[NO-GO (B1/B2)]`, and clickable GitHub `Py` / `Test` / `Lean §k` pills.

---

### Part I — Main Narrative: Physical Principles, Geometry, & Observational Confrontation (~250–280 pp)

#### Theme A — Foundations: The Single-Substance Plenum & Operational Quantum Mechanics
- **Chapter 1: A Single-Substance Fluid Plenum Across 61 Orders of Magnitude** *(~16 pp, `~6` figs)*
  - *Physical story:* Why an incompressible (`SDiff(R^3)`), frictionless medium avoids the cosmological-constant catastrophe via Klinkhamer–Volovik free-boundary (`P_ext = 0`) 4-form self-tuning, and why `19` apparent action sectors are simply exterior-form projections (`0..4`-forms) of `5` irreducible fields.
  - *Key DAG anchors:* `L0.0.1`, `L0.2.1`, `L0.2.2_SINGLE_FIELD_CLEBSCH_DEC_PARTITION`, `L0.4.0`, `L0.4.2_STANDING_VORTEX_4FORM_NEC_RECONCILIATION`, `L0.4.3_VACUUM_CAVITATION_SPINODAL_MARGIN_AND_NONLINEAR_LAMBDA_EXPANSION`, `L6.0.3`, `L6.0.4`.
  - *Curated No-Go spotlight (B1/B2):* Elastic solid failure (`L0.1.0_NOGO`) and Weinberg cosmological-constant obstruction (`L0.4.5`).

- **Chapter 2: Operational Quantum Foundations & the Prequantized Kelvin Kähler Dipole** *(~20 pp, `~7` figs)*
  - *Physical story:* Why probability, complex phases, Born's rule, and entanglement require complex `CP^1` state geometry (`K = 2`) rather than real classical fluid flows—and how `{P1, P2, P3a, P3b, P4}` (`L0.0.2`), the `3`-principle Noether–Wick reduction (`L0.0.7`), and a single `k = 1` Kelvin circulation dipole on `T_Vor` (`L0.0.8`) lock into equivalence.
  - *Key DAG anchors:* `L0.0.2`–`L0.0.8`, `IMP.QM.GPT_MASANES_MULLER_WIGNER`, `L6.2.1`–`L6.2.23`, `L6.9.1_OPEN_BORN_BELL` (`F-05`).
  - *Curated No-Go spotlight (B1/B2) & Boundary:* Consolidated classical simplex & local 3D PDE Bell impossibility (`L0.0.5a_NOGO`, `L6.2.3`, `L6.2.18`), 3-leg Kähler triad collapse (`L0.0.8a_NOGO` / `NG-IV.166a/b`), and the explicit `F-05` 4D-RP / `k = 1` quantization boundary.

#### Theme B — Cellular Architecture: Crystal Nucleation, Disphenoids, & Topological Solitons
- **Chapter 3: BCC-Kelvin Spinodal Crystallization & the 4-Facet Voronoi Disphenoid** *(~18 pp, `~8` figs)*
  - *Physical story:* How isotropic turbulence crystallizes by Alexander–McTague resonant-triad selection (`c_3^2/c_4 = 16/45`) into a space-filling `12`-Vortoid BCC Kelvin crystal whose dual triangulation `T_Vor = (2, 14, 24, 12)` (`chi = 0`) and `45°` clash-free bevel ports automatically enforce alternating handedness and grain-seam transparency.
  - *Key DAG anchors:* `L1.1.1`–`L1.1.5`, `L1.1.9a`, `L1.2.1`, `L1.2.2_GV_KRONECKER_SU3_COMMUTANT`, `L1.2.3`–`L1.2.4`, `L0.2.3_SODALITE_SPIN_ICE`, `L7.1.2`.
  - *Curated No-Go spotlight (B1):* SC/FCC/quasicrystal & parallel-axis failure (`L1.2.0_NOGO`) and equal-volume Laguerre DOF exhaustion (`NG-IV.35`).

- **Chapter 4: Constant-Volume Cell Waves, Port Impedance, & Coupled Pitch Equilibrium** *(~16 pp, `~6` figs)*
  - *Physical story:* How fluid exchange through Voronoi disphenoid faces creates isotropic acoustic waves (`c_macro = c_micro`), why `T_1` swaps and pore cavitation select a unique self-consistent FSI + Seeley–DeWitt equilibrium pitch `x_eq* = 1.373583`, and how `44` sub-Planck optical bands freeze out below the UV gap.
  - *Key DAG anchors:* `L2.1.1`–`L2.2.8`, `L1.1.10`–`L1.1.11`.
  - *Curated No-Go spotlight (B1/B2):* Unpinned Beltrami blow-up (`NG-IV.49`) and 51-e-fold forward-`G` exponential sensitivity (`L1.1.10a_NOGO` / `L1.1.11a_NOGO`).

- **Chapter 5: Topological `S^3` Vortex Solitons, Hydrodynamic BPS-Skyrme, & Quenched Cornell Quarkonia / `2`-Loop `DGLAP`** *(~18 pp, `~7` figs)*
  - *Physical story:* How knotted `3`-Clebsch / Hopf vortex filaments behave exactly as Generalized BPS-Skyrme (`E_2 + E_4 + E_6 + V`) topological particles with quantized baryon number, quantized Moffatt helicity `H_B = 4π^2 B`, exact Derrick virial equilibrium, and universal Adam–Wereszczyński `D`-term mechanics; and how quenched `SU(3)_c` on `16^4` $\mathbb{Z}^4$ and native `2D_4*` / `T_Kel x Z_4` yields linear Cornell confinement ($r_0\sqrt{\sigma} = 1.1791$), 4th-order RK4 Breit–Fermi $c\bar{c}/b\bar{b}$ quarkonia splittings (`S`/`P` COG `0.0`), and `2`-loop `MVV/CFP80` `DGLAP` PDF evolution toward UV fixed point $f_g \to 16/31$ (`L3.2.11`, Track-1 `U-03a`).
  - *Key DAG anchors:* `L3.1.1`–`L3.1.9`, `L3.2.0_HYDRO_SKYRME_FUNCTIONAL_EQUIVALENCE`, `L3.2.1`–`L3.2.3`, `L3.2.6`, `L3.2.10`–`L3.2.11` (`U-03a`), `IMP.SOL.ADAM_NOETHER_DTERM`, `L0.3.2_EXT`, `L6.1.5`.
  - *Curated No-Go spotlight (B1):* Scale collapse without sextic `E_6` / core repulsion (`NG-IV.125a`), single-cell pitch locking (`L3.1.2_NOGO_PITCH`), and unsmeared Wilson overlap collapse, pure-Coulomb radial compression, & Bjorken / Abelian `C_A = 0` scaling failures (`L3.2.11a_NOGO` / `NG-IV.185a/b`).

#### Theme C — Emergent Spacetime, Relativistic Gravity, & Compact Objects
- **Chapter 6: Microscopic Clocks, Emergent Boosts, & `(3+1)D` Coframe Gravity (TEGR = GR)** *(~20 pp, `~7` figs)*
  - *Physical story:* How incompressible collar squeezing (`R/r`) slows every internal vortex clock identically (`dtau/dt = sqrt(R/r)`), why pure 3D `SO(3)` fluid frame indifference forces the unique `(1,2,-4)` torsion ray extending to all seven `(3+1)D` TEGR couplings `(p_1..p_7) = (-1,-2,-2,-4,0,+8,+4)`, and why general relativity, GHY-free ADM mass, and exact quadrupole gravitational waves (`c_GW = c`) emerge without postulating a metric.
  - *Key DAG anchors:* `L4.1.0`–`L4.1.4`, `L4.2.1`–`L4.2.2`, `L4.3.1`–`L4.3.2`, `L4.3.4`–`L4.3.5`, `L4.3.7`, `L4.3.12`, `IMP.GR.LOVELOCK_WEITZENBOCK`.
  - *Curated No-Go spotlight (B1/B2):* Pure-scalar, Cosserat, & Stückelberg gravity pathologies (`L4.3.0_NOGO_*`) and frame-dependent single-tetrad slip.

- **Chapter 7: 4D Simplicial Gravity, Sakharov Induced `G`, & `2D_4*` UV Lorentz Isotropy** *(~20 pp, `~7` figs)*
  - *Physical story:* How 4D simplicial Cartan–Regge gravity lives natively on the `48`-simplex `T_Vor × Z_T` prism, how the `2D_4*` 4th-moment hyperoctahedral symmetry eliminates `O(Λ_UV^2)` aether terms (`c_1..c_4 = 0`) and linear/SO(3)-averaged quartic Lorentz violation, how `V = [16, 64, 256]` diffeo-invariant `T^4` MC flows smoothly to `d_s -> 4` (`F-12`), and how Seeley–DeWitt vacuum polarization (`ξ = 0`, `c_ind = 1/6`) induces Newton's constant `G` natively with exact Witten optical supertrace cancellation.
  - *Key DAG anchors:* `L4.3.3`, `L4.3.6`, `L4.3.9a`, `L4.3.13`–`L4.3.20`, `L4.4.1`–`L4.4.18`, `L7.1.1`, `L7.1.3`–`L7.1.6`, `L7.3.19` (`F-12`), `IMP.GR.SAKHAROV_HEAT_KERNEL`, `IMP.GR.YAN_CARTAN_REGGE`.
  - *Curated No-Go spotlight (B1/B2):* Cell-centered FV coframe failure (`L4.3.0_NOGO_CELL_FV_COFRAME`), 3D KMS modular anisotropy (`NG-IV.130a`), continuous-time `Z^3 × R` radiative LIV (`NG-IV.58`), and bare-GHP simplicial collapse (`NG-IV.172a`).

- **Chapter 8: Nonsingular Black-Hole Cores, GW Echoes, Hawking/Unruh Radiation, & Supranuclear / `QHC-CFL` Neutron Stars** *(~18 pp, `~7` figs)*
  - *Physical story:* Why Schwarzschild/Kerr/KNdS stationary congruences pinch off smoothly at the disphenoid inradius `r_in` while Painlevé–Gullstrand free-fall frames remain smooth, how `128^3` wave-zone BSSN/Z4c sextic `B = 2` mergers prevent quartic collapse (`F-12`), how dynamical semiclassical Hawking evaporation (`M >> M_Pl`), Lorentzian Kruskal-strip Unruh–KMS Bose/Fermi spectra, smooth collapse Schwarzian buildup, Hadamard `T_Vor` horizon stress regularity, 4th-order Yoshida `(3+1)D` Regge–Wheeler Page luminosities, Redheffer stretched-horizon greybody transmission (`0.99615–0.99695`), & Vaidya–Page evolution close Track-1 `U-06` (`L7.3.20`), how passive Redheffer stretched-horizon reflection gives quiet `|R| = 0.0117` echoes consistent with LVK O4 `GW250114` (yet visible to 3G `CE+ET`), how 8-partial-wave Pauli DBHF + `B = 4` Half-Skyrmion parity doubling (`u_half = 2.367`) + 5-phase Wigner–Seitz pasta lift `L7.3.12`/`L7.3.15` to causal `2.13–2.15 M_sun` neutron stars matching `PSR J0740+6620`, `PSR J0437-4715`, `GW170817` (`Λ_1.4 <= 358`), and Vela glitch `ΔI_crust/I ~ 3.9%`, and how quenched `SU(3)_c` $16^3 \times N_t$ / $16^4$ $T_c/\sqrt{\sigma}$ & native `2D_4*` / `T_Kel x Z_4` $\mathbb{Z}_3$ center transitions bridge `L7.3.18` into smooth $C^2$ `QHC-CFL` color-flavor-locked cores (`M_max = 2.185 / 2.179 M_sun`, `R_1.418 = 12.14 / 11.96 km`, `Λ_1.4 = 360.9 / 322.5`, Track-1 `U-02a` `L7.3.22`).
  - *Key DAG anchors:* `L4.3.8`, `L4.3.10`–`L4.3.11`, `L7.3.1`–`L7.3.3`, `L7.3.10`, `L7.3.12`, `L7.3.14`–`L7.3.15`, `L7.3.18`–`L7.3.20` (`F-12`, `U-06`), `L7.3.22` (`U-02a`).
  - *Curated No-Go spotlight (B2):* Lossless `|R| = 1` echo & `R_el = 1` Hawking shutdown (`NG-IV.135d`, `NG-IV.179b`), static Boulware Kruskal horizon stress divergence (`NG-IV.179a`), `L_6 = 0` `0.74 M_sun` collapse (`NG-IV.135c`), undamped BSSN/`c_6 = 0` quartic collapse (`NG-IV.172a`), point-RHF overstiffening (`NG-IV.139a`), unprojected `Q=1` pole / rigid `B=1` jamming (`NG-IV.170a`), droplet-only crust overshoot (`NG-IV.170b`), and fixed-$\beta$ $N_t$ cooling inversion / unpaired soft-MIT Seidov Maxwell collapse (`NG-IV.184a/b`).

#### Theme D — Gauge Interactions, Chiral Matter, & Three-Generation Flavor
- **Chapter 9: Zero-Flat-Band DEC Electrodynamics, Kähler–Dirac Fermions, & Non-Perturbative Strong-Field QED** *(~20 pp, `~7` figs)*
  - *Physical story:* Why the incomplete 12-edge graph fails (`L5.2.0_NOGO_GP_FLAT`) whereas complete `T_Vor` + Poincaré-dual `T_Del` (`r_J = 2`) yield massless, zero-birefringence Maxwell electrodynamics; how `52 -> 8 + 44` Bloch reduction creates a relativistic Kähler–Dirac doublet with tree-level `g = 2`, `Sp(2N, R)` squeezed vacua, destructive broadband $C^5$ Hong–Ou–Mandel bunching, standalone `T_Vor` 1-cochain `r_1 = 2` optical zero-birefringence (`Vahlbruch 15 dB`, `LIGO O4`, `IXPE`/`LHAASO`), and `Sp(24, R)` moving-collar dynamical Casimir radiation (`L6.3.5`, `U-09`), core-regular `Z > 137` Coulomb fields, Kamchatnov–Hopf `CREMA` $\mu p/\mu d$ Lamb shifts and `MuSEUM` `Mu`/`Ps` hyperfine splittings, kinetic-balance closed-shell `He`–`Ne` Dirac–Hartree–Fock (`DHF`), supercritical `Z > 173` vacuum-diving resonances (`L6.4.13`, `U-04`), non-perturbative strong-field $B > B_{\mathrm{crit}}$ Schwinger/Sauter/Dunne–Schützhold instantons, assisted pair creation, supercritical overlap Landau zero-mode protection, standalone `T_Vor` Witten magnetic supertrace, and all-orders magnetar `IXPE` birefringence / Adler $X \to O + O$ photon splitting / `SLAC E-144` / `LUXE` / `PVLAS-FE` (`L6.4.14`, `U-12`), and `16^4–32^4` 2-loop twisted-mass Ward-protected QED (`C_2^VP`) + `(12^4..20^4)` TMR HVP (`F-12`) matching `(g-2)_μ` and Uehling shifts.
  - *Key DAG anchors:* `L5.1.1`, `L5.2.1`–`L5.2.8`, `L5.2.10`, `L6.0.0`, `L6.1.0`–`L6.1.4`, `L6.3.1`–`L6.3.5` (`U-09`), `L6.4.3`–`L6.4.14` (`U-04`, `U-12`), `L7.3.19` (`F-12`), `IMP.DEC.MAXWELL`, `IMP.DEC.CATTERALL_BRAUNE_KD`.
  - *Curated No-Go spotlight (B1/B2):* Incomplete-skeleton flat bands (`L5.2.0_NOGO_GP_FLAT`), bare continuum FEEC superluminal birefringence (`L5.2.8`), unimproved Wilson `O(a)` magnetic bias (`NG-IV.172b`), point-Coulomb `Z > 137` radial collapse & legacy `r_p` exclusion (`NG-IV.175a`), naive Hartree self-interaction / no-annihilation `Ps` deficiency (`NG-IV.175b`), classical positive-`P` shot-noise / 50% HOM ceiling & static/RWA DCE nullity (`NG-IV.177a`), non-Symanzik `r_1 = 3` birefringence / explicit Euler symplectic blow-up (`NG-IV.177b`), and weak-field quartic Euler–Heisenberg supercritical overshoot (`20.91x`/`2850.38x`) & zero imaginary Schwinger (`NG-IV.178a`) + Born–Infeld `1:1` zero birefringence (`6.875 sigma` `IXPE` exclusion) & Wilson `O(a B)` LLL mass bias (`NG-IV.178b`).

- **Chapter 10: Chiral Standard-Model Fermions, Symmetric Mass Generation, & Strong-CP Nullity** *(~18 pp, `~6` figs)*
  - *Physical story:* How the `12`-Vortoid bipartite `G_V` graph (`3 + 3bar`) natively encodes Pati–Salam `SU(4)_c × SU(2)_L × SU(2)_R`, how `96`-element double-cover `O_h^D` Shamir `L_s = 12` domain walls achieve single-taste chirality without extra spatial dimensions, how quartic Hodge-pair Symmetric Mass Generation (`SMG`) gaps mirror fermions without breaking gauge invariance (`4^4–8^4` unquenched GPR persistence, `F-12`), and why bipartite/open-chain parity locks `θ_QCD = 0` (`< 4 × 10^-16`).
  - *Key DAG anchors:* `L5.1.2_BIPARTITE_STRONG_CP_ZERO`, `L5.3.2`–`L5.3.10`, `L6.1.6`–`L6.1.7`, `L5.2.26`, `L7.3.19` (`F-12`), `IMP.QFT.OSTERWALDER_SEILER`.
  - *Curated No-Go spotlight (B1):* Bilinear taste obstruction (`L5.3.2`), triple double-cover spin-taste locking (`NG-IV.36`), continuous-time 4D overlap phase obstructions (`L5.3.10`), and weak-Yukawa mirror-gap loss (`NG-IV.172b`).

- **Chapter 11: Composite Higgs (`MCHM5`), 12-Fermion Flavor, Seesaw Neutrinos, & Light Nuclei** *(~20 pp, `~7` figs)*
  - *Physical story:* How dimensional transmutation from `E_UV*` selects the non-SUSY 3-site `MCHM5` composite Higgs scale `f_EW* = 1,606.77 GeV` (`M_T1 ≈ 2.07–2.12 TeV`, `κ_V = 0.988`, `κ_F = 0.964`), how `16^4` quenched 4D `SU(4)_c` `2D_4^*` Wilson-flow & meson spectroscopy (`F-07`) supports the composite Pati–Salam UV spectrum, how custodial $P_{LR}$ `MCHM5`, the exact Composite Higgs Determinant LET, $P_q/P_l$-aligned Kaon/Barr–Zee EDM suppression, global `EWPO` (`S, T, M_W, Γ_Z`), 7-channel LHC Higgs, and RK4 low-$Q^2$ weak-mixing running close Track-1 `U-01` + `U-10` (`L5.2.28`), how Daisy-resummed finite-$T$ `MCHM5` smooth EW crossover ($v_c/T_c = 0.0965 < 1$), exact $(B-L)$ sphaleron co-genesis preservation (`L8.1.22`), and 3D `O(3)` bounce nucleation of the TeV `SU(4)_c` confining transition (`LISA` `SNR = 90.6–2403`, `DECIGO` `SNR = 250–8.06e5`) close Track-1 `U-05` (`L5.2.29`), how single-basis `P_q`/`P_l` beveled couplings drive a 5-segment RG flow matching CKM (`|V_cb|`, `|V_ub|`, `J_CKM`), quark/lepton mass ratios (incl. `m_u(2 GeV) = 2.22 MeV`), and sequential KSRF `TM_1` Normal-Ordering neutrinos (`δ_CP ≈ 290.8°`, `∑ m_ν ≈ 0.060 eV`), how `CF4` solar `MSW` (`pp`/`^7Be`/`pep`/`^8B` upturn), shell-aligned spherical `PREM` Day–Night regeneration (`A_DN = -3.34%`), `KamLAND`/`JUNO`, `DUNE`/`NOvA`/`T2K` CP asymmetry (`A_CP = +0.633`), and `MCHM5`/Pati–Salam vector `NSI` bounds close Track-1 `U-13` (`L5.2.30`), how `1 fm` nonlocal `S_7` RGM/GCM + 6D FM `2\pi`-3NF `^7Be`/`^7Li` clustering, Hankel `S_{34}(0)`, and IRK4 BBN (`F-09`) bridge to zero-parameter `L7.3.18` DBHF+Skyrme spherical DD-RHB medium & heavy nuclei (`12 < A <= 250`), relativistic Dirac magic shells `{2, 8, 20, 28, 50, 82, 126}`, variational $1S_0$ pairing & Ca drip line, and symplectic `1^+` `pn-QRPA` `GTGR`/`r`-process waiting points closing Track-1 `U-11` (`L7.3.21`).
  - *Key DAG anchors:* `L5.2.11`–`L5.2.30` (`F-07`, `U-01`+`U-10`, `U-05`, `U-13`), `L7.3.10`–`L7.3.11`, `L3.2.4`–`L3.2.5`, `L7.3.13`, `L7.3.16`–`L7.3.17` (`F-09`), `L7.3.21` (`U-11`).
  - *Curated No-Go spotlight (B1/B2):* Exact TBM (`-38σ`, `NG-IV.135a`), Type-II 2HDM `tan β > 1` non-unification (`NG-IV.144b`), Hall–Rasin 5-zero `|V_ub|` ceiling (`NG-IV.157a`), single-species `SU(4)_c` Q-Hopfion collapse (`NG-IV.167b`), anarchic partial-compositeness kaon/EDM breach & uncstodial `MCHM4` $Z\to b\bar{b}$ / fourplet negative-$\Delta T$ (`NG-IV.173a/b`), minimal-`MCHM5` EWBG crossover washout / non-Daisy cubic inflation / overcooled composite trapping (`NG-IV.174a/b`), vacuum-only solar `^8B` flat survival / `LMA-Dark` `TM_1` octant conflict & anarchic partial-compositeness `NSI` breach (`NG-IV.181a/b`), parity-blind local knock-on `2S` intruder resonance / unscreened Fock collapse (`NG-IV.169a/b`), and central no-SO magic-shell collapse / unpaired Hartree staggering nullity / uncorrelated `g_0' = 0` GTGR & linear `a_rho = 0` skin blowup (`NG-IV.180a/b`).

#### Theme E — Cosmology, the Dark Sector, & Experimental Falsification
- **Chapter 12: Curved FLRW, Kination-Inflation, DM/Baryon Co-Genesis, & `θ_4F = π` Dark Energy** *(~18 pp, `~7` figs)*
  - *Physical story:* How curved FLRW (`k ∈ {-1, 0, +1}`) arises from explicit good tetrads, how a globally convex relativistic Hoppe–Osmotic–4-form pre-crystallization superfluid executes a singularity-free curved ($k=+1$) NEC bounce followed by `256^3` 3D IMEX-SBDF2 NS–Madelung turbulent washout and `256^3` 3+1D Weyl–waterfall $\delta N$ / Maldacena $f_{\mathrm{NL}} \approx 0.0131$ (`L8.1.29`, Track-1 `U-07`, `NVIDIA L4`), how crystal Bogoliubov preheating cleanly transitions from `w = +1` Kalb–Ramond kination through Starobinsky inflation (`ACT DR6` `n_s = 0.9688`, `r = 0.0028`), how spontaneous `O_h -> T_d^-` parity breaking links Harvey–Turner Q-Hopfion dark matter (`Ω_c h^2 ∈ [0.1125, 0.1229]`) with `η_B > 0`, and how a frustrated `θ_4F = π` Witten–Veneziano 4-form ground state sets `Λ_DE* = 2.408 meV` (`+6.86%` above Planck, zero tuning) consistent with `DESI DR2`.
  - *Key DAG anchors:* `L0.4.4`–`L0.4.8`, `L8.1.2`–`L8.1.3`, `L8.1.5`–`L8.1.6`, `L8.1.11`, `L8.1.16`–`L8.1.17`, `L8.1.22`, `L8.1.26` (`F-08` `256^3` 3+1D Weyl preheating & NS-Madelung coarsening), `L8.1.29` (`U-07` curved NEC bounce, `256^3` NS–Madelung washout, & Weyl–waterfall $f_{\mathrm{NL}}$).
  - *Curated No-Go spotlight (B2):* CPL phantom crossing (`NG-IV.133b`), `θ_4F = 0` Schwinger decay (`NG-IV.158a`), `L_init = 0` DM overclosure (`NG-IV.158b`), and flat/open bounce impossibility, BKL shear crunch, curvaton `f_NL ~ +40`, & unwashed turbulent `f_NL / Omega_k` (`NG-IV.186a/b`).

- **Chapter 13: Covariant Plenum Dielectric Screening From 10 AU to the Cosmic Web** *(~20 pp, `~8` figs)*
  - *Physical story:* How the zero-parameter baryon-sourced Master Dielectric Susceptibility Operator (`L8.1.24`) and covariant Stückelberg reference coframe (`33`-variable Dirac–Bergmann proof: strictly `2` tensor DOFs, `c_GW ≡ c`, `γ_PPN ≡ 1`) unify `6` orders of magnitude: `10 AU` Cassini quadrupole `Q_2`, Gaia wide binaries (`F-11` `L8.1.27` forward 3D Kepler-EFE + `RUWE < 1.4` triple photocentre + `2D` Rice MCMC excluding Simple QUMOND at `9.20\sigma`), `SPARC` rotation curves, `KiDS-1000` `1 Mpc` lensing (`0.995` flatness), `X-COP` clusters, `BOSS` `fσ_8`, the full `256^3` (`16.78M`-particle) triaxial QUMOND `NVIDIA L4` simulation (`F-06` `L8.1.25`) including live Hills mini-halo clearing and `DF44` infall hysteresis, and fundamental-constant constancy ($\dot{\alpha}/\alpha = \dot{\mu}/\mu = \dot{G}/G = 0$ across `PTB`/`NIST`/`Oklo`/`ESPRESSO`/`Planck`/`APOLLO LLR`) + composite `Ti`/`Pt` Laue–Virial `MICROSCOPE` WEP (`0.546\sigma`, Track-1 `U-15` `L8.1.28`).
  - *Key DAG anchors:* `L8.1.4`, `L8.1.10`–`L8.1.15`, `L8.1.18`–`L8.1.21`, `L8.1.23`–`L8.1.28` (`F-06` + `F-08` `kap_hom = 0.9317` KZ grain-wall homogenization & `1536^2` SPARC dressing + `F-11` Gaia DR3/DR4 MCMC + `U-15` constant constancy & `MICROSCOPE` WEP).
  - *Curated No-Go spotlight (B1/B2):* Bare `f(T)` rank-0 strong coupling (`NG-IV.147b`), Simple MOND / local `μ(x)` Oort-saddle failure (`NG-IV.134a`, `NG-IV.140a`), single-tetrad Hubble-slip impossibility (`NG-IV.147a`), total-matter `S_8 = 1.38` overclustering (`NG-IV.165a`), and BSBM runaway dilaton drift / Damour–Donoghue & Brown–Rho `MICROSCOPE` WEP breach (`NG-IV.183a/b`).

- **Chapter 14: Cross-Scale Synthesis, Open Precision/Math Frontiers, & 2026–2035 Falsification** *(~16 pp, `~6` figs)*
  - *Physical story:* Pulling the entire `L0`–`L8` spine onto one page; separating what is **proved unconditionally** (`317` pure-BU nodes, `124` Lean 4 theorems, incl. all `7/7` Tier-2 Colab GPU closures `F-06`–`F-12` and **ALL `15/15` [`100%`] Track-1 domains** — Wave A `6/6` `U-01` + `U-10`, `U-05`, `U-04`, `U-08`, `U-09`, & `U-12`, Wave B `5/5` `U-06`, `U-11`, `U-13`, `U-14`, & `U-15`, and Wave C `3/3` `U-02a`, `U-03a`, & `U-07` [`NVIDIA L4`]; **`0` Track-1 runs left**), what awaits **multi-node HPC `< 1%` precision refinement** (`F-13`–`F-15` incl. Track-2 `U-02b`, `U-03b`), what defines the **irreducible formal/math boundary** (`F-05`, `M-00`–`M-05`), and the **10 concrete experimental kill-switches (`E-01`–`E-10`)** over `2026–2035` (`HL-LHC` `T_1 ~ 2.1 TeV`, `JUNO` Normal Ordering, `DUNE`/`Hyper-K` `δ_CP ≈ 291°`, `Gaia DR4/DR5` `3.39\sigma` unscreened-EFE sensitivity, `Euclid`/`Rubin` `300–1000 kpc` EFE, `XRISM`/`eROSITA`, `LiteBIRD` `r ≈ 0.0028`, `3G CE/ET` echoes).
  - *Key DAG anchors:* `L0.0.6`, `L6.0.1_EFT`, `L3.2.0b_EFT`–`L6.4.0b_EFT` (`M-00`–`M-05`), `L3.2.11` (`U-03a`), `L5.2.28`–`L5.2.30` (`U-01`+`U-10`, `U-05`, `U-13`), `L6.4.13` (`U-04`), `L6.2.24` (`U-08`), `L6.3.5` (`U-09`), `L6.4.14`–`L6.4.15` (`U-12`, `U-14`), `L7.3.19`–`L7.3.22` (`F-12`, `U-06`, `U-11`, `U-02a`), `L8.1.28`–`L8.1.29` (`U-15`, `U-07`), `F-05`, `F-13`–`F-15`, `E-01`–`E-10`.

---

### Part II — Back Matter: Lean Mathematical Proof Appendices & GitHub Verification (~190–240 pp)

Every section in Part II uses compact structured proof headers (`Theorem Ref` · `DAG ID` · `[GitHub: Py | Test | Lean §k]` — keeping all executable scripts, convergence logs, and Lean code on GitHub):

- **Appendices A – N (~175–220 pp total, ~12–16 pp per appendix):** Analytical proofs, exact operator identities, and concise proofs of **Buckets 1 & 2 No-Go theorems** paired `1:1` with Chapters `1`–`14`.
- **Appendix O (~15–20 pp, auto-generated):**
  - Complete `406`-Node Proof DAG & `124`-Theorem Core Lean 4 (`VPFTCore.lean` `§1–§116`) Concordance Index with clickable GitHub links;
  - Active Layer-2 Journal Slices (`publication_slices.yaml`);
  - **1-Page Bucket-3 No-Go & Verification Pointer:** Direct links to [`docs/vpft_nogo_ledger.md`](vpft_nogo_ledger.md) (all `316` `NG-*` tags, incl. retired drafts and numerical/witness guards), `pytest` suites (`test_00..test_225`), and `VPFT_Drive_Data` GPU manifests.

---

## 5. Figure & Visual Engineering Plan (`~96` Figures)

| Visual Category | Target Count | Content & Generation Method |
| :--- | :---: | :--- |
| **Cat. 1 — 3D Geometric & Topological Schematics** | **~36** | `45°` clash-free bevel rings, Voronoi disphenoid `T_Vor` vs. Poincaré-dual sodalite `T_Del`, `R/r` collar clock strain, `S^3` Hopfion knots, `5D` `O_h^D` Shamir opposite-wall domain walls, rotating-grain Laguerre idlers, Kähler `CP^1` dipole on `T_Vor`. Built via parameterized Python 3D renders + crisp vector TikZ overlays, upgrading existing [`figures/vpft/vpft_fig01..12`](../figures/vpft/vpft_fig01_conceptual_overview.png). |
| **Cat. 2 — Architecture, Logic, & No-Go Decision Maps** | **~18** | Scale atlas (`10^-35 m` to `14 Gpc`), `19 -> 5 -> 0` Buckingham-Π reduction flow, `5` vs. `3` vs. `1` axiom dependence diagram, Master Dielectric `6`-regime crossover schematic, `2026–2035` experimental kill-switch decision tree (`E-01`–`E-10`). Built in clean vector TikZ / Graphviz-to-PDF. |
| **Cat. 3 — Data-Driven Confrontation & Convergence Plots** | **~42** | `O(d_K^2)`/`O(dt^4)` log-log convergence slopes, `SU(4)_c` `M_PS -> f_EW*` Riccati RG flow, CKM/PMNS `δ_CP = 290.8°` + `NuFIT 6.0` contours, `R_1.4`–`M_max` vs. `NICER`/`GW170817`, `A=7` BBN rates, `SPARC` RAR, `KiDS-1000` `1 Mpc` lensing, `X-COP` clusters, `ACT DR6` `(n_s, r)`, `F-06` `256^3` `NVIDIA L4` `S_8*` / Hills / `DF44` slices, `F-07` `16^4` quenched `SU(4)_c` Wilson-flow & meson plots, `F-08` `256^3` 3+1D Weyl preheating / `kap_hom = 0.9317` KZ grain-wall / `1536^2` SPARC plots, `F-09` `7`-nucleon $S_7$ RGM/GCM + 6D FM `2\pi$-3NF & Hankel $S_{34}(0)$ / IRK4 BBN plots, `F-10` DBHF/Half-Skyrmion TOV plots, `F-11` Gaia DR3/DR4 wide-binary Bayesian MCMC + `9.20\sigma` Simple-QUMOND exclusion plots, `F-12` `128^3` BSSN/Z4c sextic merger + `V=16..256` diffeo-invariant simplicial `d_s(\sigma)` + `L_s=12`/`8^4` unquenched SMG + `16^4–32^4` 2-loop TM-QED `C_2^VP` & `(12^4..20^4)` CG TMR HVP plots, and `U-07` (`L8.1.29`) curved NEC superfluid bounce / `256^3` NS–Madelung washout / `256^3` Weyl–waterfall $f_{\mathrm{NL}}$ plots. Generated **100% deterministically** from `src/pft5/` verifiers & Drive checkpoints via a new `scripts/generate_treatise_figures.py`. |

**Style Rules:** Palette consistency (slate navy for VPFT curves, muted charcoal for observational `1σ/2σ` bands, amber/crimson strictly for `NG-IV.*` rival failures), colorblind-safe Okabe–Ito accents, `300+` DPI raster / true vector PDF output, zero overlapping labels, self-contained figure captions.

---

## 6. LaTeX Build Architecture & Authoring Roadmap

### 6.1 Modular Directory Layout (`theory/treatise/`)
To protect all existing `Paper1` / `PaperI_EFT` builds and keep daily edits fast, add an isolated modular tree (outside existing `theory/main.tex`):

```text
theory/treatise/
├── treatise_preamble.tex          # Shared packages, colorblind palette, Theorem/NoGo/Boundary boxes & GitHub pill macros
├── generated_canonical_values.tex # Auto-exported from L6.0.4 / L8.1.24-26 via Python (zero manual numbers!)
├── treatise_master.tex            # Single master build -> VPFT_Illustrated_Treatise.pdf (~440-520 pp)
├── chapters/ch01.tex .. ch14.tex  # Part I prose + ~96 figures + theorem statements + B1/B2 No-Go boxes + scorecards
└── appendices/appA.tex .. appO.tex# Part II analytical proofs + B1/B2 No-Go proofs + GitHub links + auto Appendix O
```

- **Layer-2 Integration:** Register `Treatise_Master` in [`proof_graph/publications/publication_slices.yaml`](../proof_graph/publications/publication_slices.yaml) covering all `356` active non-exploratory nodes so `.venv/bin/python src/pft5/proof_dag_engine.py --audit-paper Treatise_Master` verifies that every active theorem appears in at least one chapter/appendix and zero broken LaTeX labels exist.
- **PDF Output Storage:** The compiled single PDF (`VPFT_Illustrated_Treatise.pdf`) exports to `VPFT_Drive_Data/manuscript_pdfs/` rather than inflating Git.

### 6.2 6-Phase Execution Schedule (ALL PHASES **DONE** — Sequential `Ch. 1 → Ch. 14`, Commit `a5e6ca4`)

| Phase | Deliverable | Scope | Status |
| :---: | :--- | :--- | :---: |
| **Phase 0** | **Scaffold & Value/Figure Pipeline** | Built `theory/treatise/treatise_master.tex`, `generated_canonical_values.tex` exporter, GitHub URL pill & TikZ box macros, `Treatise_Master` slice audit, and `scripts/generate_treatise_figures.py`. | **DONE** (`b2ce072`) |
| **Phase 1** | **Theme A + App. A–B (`Ch. 1–2`)** | Plenum kinematics, `19->5->0` spine, `5` vs. `3` vs. `1` axioms, `L0.0.8` Kähler dipole, consolidated classical Bell theorem, `F-05` quantum boundary. | **DONE** (Referee `ACCEPT`) |
| **Phase 2** | **Theme B + App. C–E (`Ch. 3–5`)** | `T_Vor`/`T_Del` crystal geometry (incl. 3D lattice/Vortoid schematics), `x_eq* = 1.373583` waves/FSI, `S^3` BPS-Skyrme solitons. | **DONE** (Referee `ACCEPT`) |
| **Phase 3** | **Theme C + App. F–H (`Ch. 6–8`)** | TEGR = GR, `4D` simplicial & `2D_4*` induced gravity, KNdS cores, Redheffer echoes, `128^3` BSSN/Z4c & `V=16..256` simplicial QG (`F-12`), Skyrmion neutron stars (`F-10`, `U-02a`). | **DONE** (Referee `ACCEPT`) |
| **Phase 4** | **Theme D + App. I–K (`Ch. 9–11`)** | DEC Maxwell, multi-loop TM-QED (`F-12`), `O_h^D` Shamir/SMG (`F-12` `L_s=12`/`8^4` GPR), Strong-CP, `MCHM5` (`U-01`/`U-10`/`U-05`), `F-07` `SU(4)_c`, CKM/PMNS (`U-13`), `A ≤ 7` (`F-09`) & `12 < A ≤ 250` (`U-11`) BBN/nuclear. | **DONE** (Referee `ACCEPT`) |
| **Phase 5** | **Theme E + App. L–O (`Ch. 12–14`)** | Curved FLRW, `F-08` preheating/coarsening, `U-07` bounce/washout/$f_{\mathrm{NL}}$, DM co-genesis, `Λ_DE*`, `L8.1.24`–`L8.1.29`, `F-06`–`F-12` + `U-02a`/`U-03a`/`U-07` synthesis, `E-01`–`E-10`, & standalone auto-generated Appendix `O` (omitting Table O.3 / cross-doc refs). | **DONE** (`24790fb`, `a5e6ca4`) |
| **Phase 6** | **Concordance, Link Audit, & PDF Export** | `7/7` `--audit-paper ALL`, `export_treatise_artifacts.py --check` (`0` drift), `test_44 + test_202` (`19 passed`), `test_18` (`4 passed`), `352 pp` / `9.2M` / `93` vector PDF figures / `0` warnings / `0` vbox (incl. Prologue, §14.6 Synthesis, & Colophon/AI Disclosure), exported to `VPFT_Drive_Data/manuscript_pdfs/` (`1k_clY1Pb9xLX5PCqxFso9u41iwVHajir`). | **DONE** (`a5e6ca4`) |

> **Mandatory Per-Batch Hostile-Referee Gate:** Every subsequent Treatise chapter batch (`Ch. k` + `App. X` + deterministic figures) **must** pass an isolated read-only hostile-referee subagent audit (`.agents/plugins/vpft-workbench/agents/vpft-hostile-referee.md` 7-point checklist + Master Symbol Disambiguation macros in `treatise_preamble.tex` + zero manual numeric literals outside `generated_canonical_values.tex`) against `src/pft5/` and `proof_graph/` with `ACCEPT` (`0` blocking findings) prior to commit.

---

## 7. Locked Editorial Decisions (Executed & Closed at Commit `a5e6ca4`)

### Locked Decisions
1. **Single Unified PDF (`~440–520` pp):** Compile one hyperlinked PDF (`VPFT_Illustrated_Treatise.pdf`) containing Part I (Illustrated Narrative Chapters `1–14`) + Part II (Lean Mathematical Proof Appendices `A–O`).
2. **GitHub-Linked Verification Only:** Omit raw convergence tables, Python walkthrough code blocks, and Lean source dumps from the PDF; link directly to GitHub (`src/pft5/`, `tests/`, `formal/VPFTCore.lean`) via clickable URL pills in Theorem Boxes and Appendix headers.
3. **Three-Bucket No-Go Filter (`~35–40` Flagship No-Go's In-Book):** Include **Bucket 1** (proof-required uniqueness obstructions) and **Bucket 2** (consolidated rival/boundary obstructions) in full; exclude **Bucket 3** (`~200+` internal development/numerical/self-correction tags) from book prose and point to [`docs/vpft_nogo_ledger.md`](vpft_nogo_ledger.md) in Appendix `O`.

### Closed Authoring-Order Decision
- **Executed Order:** Authored strictly sequentially (`Ch. 1 → Ch. 14`, paired `App. A → App. N`, plus standalone auto-generated `App. O` with no Table O.3 or internal cross-document references), adding 3D lattice/Vortoid geometry figures in `Ch. 3–4` and running an isolated Hostile Referee #2 gate before every single commit on `main`. **All `14/14` chapters and `15/15` appendices are complete (`a5e6ca4`).**
